"""Logging configuration shared by every module."""

from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(log_level: str = "INFO") -> None:
    """Configure the root logger once with a consistent format."""
    logging.basicConfig(level=log_level.upper(), format=LOG_FORMAT, force=True)
    for noisy_logger_name in ("httpx", "urllib3", "filelock", "huggingface_hub"):
        logging.getLogger(noisy_logger_name).setLevel(logging.WARNING)


def get_logger(module_name: str) -> logging.Logger:
    """Return a named logger for a module."""
    return logging.getLogger(module_name)
