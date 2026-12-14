"""Structured logging with automatic secret redaction."""

from __future__ import annotations

import logging
import re
import sys

SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(postgresql://[^:]+:)[^@]+(@)", re.IGNORECASE),
    re.compile(r"\b(?:sk|nt_live|nsk_live|nrt_live|nak_live|npg)_[A-Za-z0-9._\-]+\b"),
    re.compile(r"([?&](?:api_key|key|token)=)[^&\s]+", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Mask known token and credential patterns in log messages."""
    redacted = text
    redacted = SECRET_PATTERNS[0].sub(r"\1[REDACTED]", redacted)
    redacted = SECRET_PATTERNS[1].sub(r"\1[REDACTED]\2", redacted)
    redacted = SECRET_PATTERNS[2].sub("[REDACTED]", redacted)
    redacted = SECRET_PATTERNS[3].sub(r"\1[REDACTED]", redacted)
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts secrets from formatted messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            record.args = tuple(
                redact_secrets(arg) if isinstance(arg, str) else arg
                for arg in record.args
            )
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with secret redaction."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    handler.addFilter(SecretRedactingFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
