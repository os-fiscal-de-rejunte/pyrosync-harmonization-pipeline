"""Typed domain exceptions for PyroSync."""

from __future__ import annotations


class PyroSyncError(Exception):
    """Base exception for all PyroSync domain and pipeline errors."""


class ConfigurationError(PyroSyncError):
    """Raised when configuration files or runtime settings are invalid."""


class SchemaDriftError(PyroSyncError):
    """Raised when an inbound dataset exhibits missing or incompatible columns."""


class SchemaContractViolationError(PyroSyncError):
    """Raised when a staged Parquet file violates its expected PyArrow schema."""


class DatasetNotInitializedError(PyroSyncError):
    """Raised when scanning an uninitialized dataset without an expected schema."""


class ReconciliationError(PyroSyncError):
    """Raised when SP/NRT temporal or cross-layer reconciliation fails."""


class RateLimitExceededError(PyroSyncError):
    """Raised when upstream API throttling exceeds configured retry budget."""


class AuthenticationError(PyroSyncError):
    """Raised when NASA Earthdata or AppEEARS authentication fails."""


class BlobIntegrityError(PyroSyncError):
    """Raised when a raw blob fails SHA-256 verification."""


class PersistenceError(PyroSyncError):
    """Raised when external database or lakehouse persistence fails."""
