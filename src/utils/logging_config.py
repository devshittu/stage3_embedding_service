"""
Logging Configuration for Stage 3 Embedding Service.

Provides structured JSON logging with configurable levels and outputs.
Follows best practices for production logging and monitoring.
"""

import logging
import logging.handlers
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Optional


class JSONFormatter(logging.Formatter):
    """
    Custom JSON formatter for structured logging.

    Outputs logs in JSON format for easy parsing and analysis.
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON.

        Args:
            record: LogRecord to format

        Returns:
            JSON-formatted log string
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields if present
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        return json.dumps(log_data)


class PlainFormatter(logging.Formatter):
    """
    Human-readable plain text formatter.

    Used for console output and development.
    """

    def __init__(self):
        super().__init__(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def setup_logging(
    log_level: str = "INFO",
    log_dir: str = "logs",
    log_file: str = "embedding_service.log",
    json_format: bool = True,
    console_output: bool = True,
) -> logging.Logger:
    """
    Set up logging configuration for the service.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory to store log files
        log_file: Name of the log file
        json_format: Use JSON formatting for file logs
        console_output: Enable console logging

    Returns:
        Configured logger instance
    """
    # Create logs directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Remove existing handlers
    logger.handlers.clear()

    # File handler (JSON format)
    if json_format:
        file_handler = logging.handlers.RotatingFileHandler(
            log_path / log_file,
            maxBytes=50 * 1024 * 1024,  # 50MB
            backupCount=10,
            encoding="utf-8",
        )
        file_handler.setFormatter(JSONFormatter())
        logger.addHandler(file_handler)
    else:
        file_handler = logging.handlers.RotatingFileHandler(
            log_path / log_file,
            maxBytes=50 * 1024 * 1024,  # 50MB
            backupCount=10,
            encoding="utf-8",
        )
        file_handler.setFormatter(PlainFormatter())
        logger.addHandler(file_handler)

    # Console handler (plain format for readability)
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(PlainFormatter())
        logger.addHandler(console_handler)

    logger.info(f"Logging configured: level={log_level}, file={log_path / log_file}")
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.

    Args:
        name: Name of the logger (typically __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class LoggerAdapter(logging.LoggerAdapter):
    """
    Logger adapter that adds extra context to log records.

    Useful for adding request IDs, user IDs, or other contextual information.
    """

    def process(self, msg, kwargs):
        """Add extra fields to log record."""
        if "extra_fields" not in kwargs:
            kwargs["extra_fields"] = {}

        kwargs["extra_fields"].update(self.extra)
        return msg, kwargs
