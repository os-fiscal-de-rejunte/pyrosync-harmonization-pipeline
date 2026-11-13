"""Structured telemetry logging and metrics ports."""

from __future__ import annotations

from abc import ABC, abstractmethod


class TelemetryLoggerPort(ABC):
    """Structured logging port."""

    @abstractmethod
    def info(self, event: str, **fields: object) -> None:
        """Logs an informational structured event."""

    @abstractmethod
    def warning(self, event: str, **fields: object) -> None:
        """Logs a warning structured event."""

    @abstractmethod
    def error(self, event: str, **fields: object) -> None:
        """Logs an error structured event."""


class MetricsCollectorPort(ABC):
    """Per-API and per-layer metrics counter/observer port."""

    @abstractmethod
    def increment(self, metric: str, value: float = 1.0, **tags: str) -> None:
        """Increments a named counter metric."""

    @abstractmethod
    def observe(self, metric: str, value: float, **tags: str) -> None:
        """Records a numeric measurement sample."""
