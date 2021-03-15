"""Acoustic air-gap modem: DSP, Reed-Solomon framing and sealed payloads."""

from __future__ import annotations

import logging
import os

__version__ = "0.4.1"

__all__ = ["__version__", "configure_logging"]


def configure_logging(level: str | None = None) -> int:
    """Send logs to stderr and return the numeric level that was applied."""
    name = (level or os.environ.get("MODEM_LOG_LEVEL", "INFO")).upper()
    numeric = getattr(logging, name, None)
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level {name!r}")
    logging.basicConfig(
        level=numeric,
        stream=__import__("sys").stderr,
        format="%(asctime)s %(levelname)-7s %(name)s %(message)s",
    )
    return numeric
