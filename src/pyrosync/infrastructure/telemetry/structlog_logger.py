"""Structlog telemetry adapter and thread-safe in-memory metrics collector."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict

import structlog

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort

_LEVEL_MAP: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def configure_structlog(log_level: str = "INFO", log_format: str = "console") -> None:
    """Configures structlog JSON or console rendering with UTC ISO timestamps."""
    normalized_level = log_level.upper()
    if normalized_level not in _LEVEL_MAP:
        raise ConfigurationError(f"Unsupported log level: {log_level!r}")

    normalized_format = log_format.lower()
    if normalized_format not in {"console", "json"}:
        raise ConfigurationError(f"Unsupported log format: {log_format!r}")

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if normalized_format == "json"
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(_LEVEL_MAP[normalized_level]),
        logger_factory=structlog.WriteLoggerFactory(),
        cache_logger_on_first_use=False,
    )


class StructlogTelemetryLogger(TelemetryLoggerPort):
    """Structured logger adapter backed by structlog."""

    def __init__(self, component: str = "pyrosync") -> None:
        self._logger = structlog.get_logger(component=component)

    def info(self, event: str, **fields: object) -> None:
        self._logger.info(event, **fields)

    def warning(self, event: str, **fields: object) -> None:
        self._logger.warning(event, **fields)

    def error(self, event: str, **fields: object) -> None:
        self._logger.error(event, **fields)


_MetricKey = tuple[str, tuple[tuple[str, str], ...]]


class InMemoryMetricsCollector(MetricsCollectorPort):
    """Thread-safe in-memory counter and observation collector for pipeline runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: defaultdict[_MetricKey, float] = defaultdict(float)
        self._observations: defaultdict[_MetricKey, list[float]] = defaultdict(list)

    def increment(self, metric: str, value: float = 1.0, **tags: str) -> None:
        key: _MetricKey = (metric, tuple(sorted(tags.items())))
        with self._lock:
            self._counters[key] += value

    def observe(self, metric: str, value: float, **tags: str) -> None:
        key: _MetricKey = (metric, tuple(sorted(tags.items())))
        with self._lock:
            self._observations[key].append(value)

    def get_counter(self, metric: str, **tags: str) -> float:
        key: _MetricKey = (metric, tuple(sorted(tags.items())))
        with self._lock:
            return self._counters.get(key, 0.0)

    def get_observations(self, metric: str, **tags: str) -> list[float]:
        key: _MetricKey = (metric, tuple(sorted(tags.items())))
        with self._lock:
            return list(self._observations.get(key, ()))
