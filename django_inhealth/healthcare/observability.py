"""
Observability configuration for InhealthUSA Django backend.

Provides structured logging, request tracing, and AI treatment plan
audit logging for integration with the HealthOS observability stack.
"""

import hashlib
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Dict, List, Optional

logger = logging.getLogger("inhealth.observability")


# ── Structured Logging ───────────────────────────────────────────────


class HealthcareStructuredLogger:
    """Structured logger for healthcare events with HIPAA audit fields."""

    def __init__(self, name: str = "inhealth"):
        self.logger = logging.getLogger(name)
        self._audit_records: List[Dict] = []
        self._last_hash = "genesis"

    def log_event(
        self,
        event_type: str,
        actor: str,
        details: Dict[str, Any],
        *,
        patient_id: str = None,
        severity: str = "info",
    ):
        """Log a structured healthcare event."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "actor": actor,
            "patient_id": patient_id,
            "severity": severity,
            "details": details,
        }

        # Chain hash for audit integrity
        hash_payload = json.dumps(
            {**record, "previous_hash": self._last_hash},
            sort_keys=True,
            default=str,
        )
        record["hash"] = hashlib.sha256(hash_payload.encode()).hexdigest()
        self._last_hash = record["hash"]
        self._audit_records.append(record)

        log_method = getattr(self.logger, severity, self.logger.info)
        log_method(
            "%s: actor=%s patient=%s %s",
            event_type,
            actor,
            patient_id or "N/A",
            json.dumps(details, default=str)[:200],
        )

        return record

    def log_vital_alert(
        self,
        patient_id: str,
        vital_type: str,
        value: float,
        threshold: float,
        alert_level: str,
    ):
        """Log a vital sign alert event."""
        return self.log_event(
            event_type="VITAL_ALERT",
            actor="vital_alert_system",
            details={
                "vital_type": vital_type,
                "value": value,
                "threshold": threshold,
                "alert_level": alert_level,
            },
            patient_id=patient_id,
            severity="warning" if alert_level != "critical" else "error",
        )

    def log_ai_treatment_plan(
        self,
        patient_id: str,
        provider_id: str,
        plan_summary: str,
        model_used: str = "unknown",
        confidence: float = 0.0,
    ):
        """Log AI treatment plan generation."""
        return self.log_event(
            event_type="AI_TREATMENT_PLAN",
            actor=f"ai_treatment_generator:{model_used}",
            details={
                "provider_id": provider_id,
                "plan_summary": plan_summary[:500],
                "model_used": model_used,
                "confidence": confidence,
            },
            patient_id=patient_id,
        )

    def log_data_access(
        self,
        user_id: str,
        patient_id: str,
        resource_type: str,
        action: str = "read",
    ):
        """Log PHI data access for HIPAA compliance."""
        return self.log_event(
            event_type="DATA_ACCESS",
            actor=user_id,
            details={
                "resource_type": resource_type,
                "action": action,
            },
            patient_id=patient_id,
        )

    def log_iot_data(
        self,
        device_id: str,
        patient_id: str,
        data_type: str,
        record_count: int,
    ):
        """Log IoT data ingestion event."""
        return self.log_event(
            event_type="IOT_DATA_INGESTION",
            actor=f"device:{device_id}",
            details={
                "data_type": data_type,
                "record_count": record_count,
            },
            patient_id=patient_id,
        )

    def get_audit_records(
        self,
        event_type: str = None,
        patient_id: str = None,
        limit: int = 100,
    ) -> List[Dict]:
        records = self._audit_records
        if event_type:
            records = [r for r in records if r["event_type"] == event_type]
        if patient_id:
            records = [r for r in records if r.get("patient_id") == patient_id]
        return records[-limit:]

    def verify_chain_integrity(self) -> Dict[str, Any]:
        """Verify audit chain has not been tampered with."""
        errors = []
        prev_hash = "genesis"
        for i, record in enumerate(self._audit_records):
            expected_payload = json.dumps(
                {**{k: v for k, v in record.items() if k != "hash"}, "previous_hash": prev_hash},
                sort_keys=True,
                default=str,
            )
            expected_hash = hashlib.sha256(expected_payload.encode()).hexdigest()
            if record.get("hash") != expected_hash:
                errors.append({"index": i, "error": "hash_mismatch"})
            prev_hash = record.get("hash", "")

        return {
            "valid": len(errors) == 0,
            "records_checked": len(self._audit_records),
            "errors": errors,
        }


# ── Request Tracing Middleware ───────────────────────────────────────


class RequestTracingMiddleware:
    """
    Django middleware that adds trace IDs and request timing
    for integration with OpenTelemetry/Jaeger.
    """

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        # Generate or extract trace ID
        trace_id = request.META.get(
            "HTTP_X_TRACE_ID",
            str(uuid.uuid4()),
        )
        request.trace_id = trace_id
        start_time = time.monotonic()

        response = self.get_response(request)

        # Add trace headers to response
        duration_ms = int((time.monotonic() - start_time) * 1000)
        response["X-Trace-ID"] = trace_id
        response["X-Response-Time-Ms"] = str(duration_ms)

        # Log request for observability
        if not request.path.startswith("/static"):
            logger.info(
                "request: method=%s path=%s status=%s duration=%dms trace=%s",
                request.method,
                request.path,
                response.status_code,
                duration_ms,
                trace_id[:12],
            )

        return response


# ── Observability Configuration ──────────────────────────────────────

# Environment variable reference for HealthOS integration:
#
# LANGFUSE_PUBLIC_KEY     — Langfuse tracing (agent decision logging)
# LANGFUSE_SECRET_KEY     — Langfuse tracing
# LANGFUSE_HOST           — Langfuse endpoint (default: https://cloud.langfuse.com)
# OTEL_EXPORTER_OTLP_ENDPOINT — OpenTelemetry collector (e.g., http://jaeger:4317)
# OTEL_SERVICE_NAME       — Service name for traces (default: inhealth-usa)
# PROMETHEUS_PUSHGATEWAY  — Prometheus pushgateway for batch metrics
# AUDIT_LOG_PATH          — JSONL audit log path (default: /var/log/inhealth/audit.jsonl)

OBSERVABILITY_CONFIG = {
    "service_name": os.environ.get("OTEL_SERVICE_NAME", "inhealth-usa"),
    "environment": os.environ.get("ENVIRONMENT", "development"),
    "langfuse_enabled": bool(os.environ.get("LANGFUSE_PUBLIC_KEY")),
    "otel_enabled": bool(os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")),
    "audit_log_path": os.environ.get("AUDIT_LOG_PATH", "/var/log/inhealth/audit.jsonl"),
    "middleware": [
        "healthcare.observability.RequestTracingMiddleware",
    ],
}


def get_observability_status() -> Dict[str, Any]:
    """Return current observability configuration status."""
    return {
        "service": OBSERVABILITY_CONFIG["service_name"],
        "environment": OBSERVABILITY_CONFIG["environment"],
        "langfuse": {"enabled": OBSERVABILITY_CONFIG["langfuse_enabled"]},
        "opentelemetry": {"enabled": OBSERVABILITY_CONFIG["otel_enabled"]},
        "audit_log": {"path": OBSERVABILITY_CONFIG["audit_log_path"]},
    }
