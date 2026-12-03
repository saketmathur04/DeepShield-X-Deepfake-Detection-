"""Optional AWS S3 upload archiving and SQS audit queuing.

Activated when DEEPSHIELD_S3_BUCKET or DEEPSHIELD_SQS_QUEUE_URL are set.
Uses the EC2 IAM instance profile (no static credentials required).
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_S3_BUCKET = os.getenv("DEEPSHIELD_S3_BUCKET", "").strip()
_SQS_QUEUE_URL = os.getenv("DEEPSHIELD_SQS_QUEUE_URL", "").strip()
_AWS_REGION = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "ap-south-1")).strip()

try:
    import boto3
    _BOTO3_AVAILABLE = True
except ImportError:
    boto3 = None
    _BOTO3_AVAILABLE = False

_s3_client = None
_sqs_client = None


def aws_status() -> Dict[str, Any]:
    """Return current AWS integration status for health checks."""
    return {
        "boto3_installed": _BOTO3_AVAILABLE,
        "s3_enabled": bool(_BOTO3_AVAILABLE and _S3_BUCKET),
        "sqs_enabled": bool(_BOTO3_AVAILABLE and _SQS_QUEUE_URL),
        "region": _AWS_REGION,
    }


def _get_s3():
    global _s3_client
    if _s3_client is None and _BOTO3_AVAILABLE and _S3_BUCKET:
        _s3_client = boto3.client("s3", region_name=_AWS_REGION)
    return _s3_client


def _get_sqs():
    global _sqs_client
    if _sqs_client is None and _BOTO3_AVAILABLE and _SQS_QUEUE_URL:
        _sqs_client = boto3.client("sqs", region_name=_AWS_REGION)
    return _sqs_client


def archive_and_enqueue(
    media_bytes: bytes,
    filename: str,
    media_kind: str,
    model_id: str,
    verdict: Optional[str] = None,
    fake_probability: Optional[float] = None,
) -> None:
    """Upload media to S3 (with lifecycle expiry prefix) and send an SQS audit message.

    Designed to run in a FastAPI BackgroundTask so inference latency is unaffected.
    """
    s3_key = None
    s3 = _get_s3()
    if s3 is not None:
        try:
            safe_name = os.path.basename(filename or f"upload.{media_kind}")
            s3_key = f"uploads/{uuid.uuid4().hex[:12]}_{safe_name}"
            s3.put_object(Bucket=_S3_BUCKET, Key=s3_key, Body=media_bytes)
            logger.info("Archived upload to s3://%s/%s", _S3_BUCKET, s3_key)
        except Exception as exc:
            logger.warning("S3 archive skipped: %s", exc)

    sqs = _get_sqs()
    if sqs is not None:
        try:
            payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "media_kind": media_kind,
                "model_id": model_id,
                "s3_bucket": _S3_BUCKET or None,
                "s3_key": s3_key,
                "verdict": verdict,
                "fake_probability": fake_probability,
            }
            sqs.send_message(QueueUrl=_SQS_QUEUE_URL, MessageBody=json.dumps(payload))
            logger.info("Enqueued SQS event for %s (%s)", media_kind, model_id)
        except Exception as exc:
            logger.warning("SQS enqueue skipped: %s", exc)
