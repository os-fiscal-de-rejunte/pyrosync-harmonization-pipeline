"""Factory registry mapping SourceAPI enums to configured async NASA extractors."""

from __future__ import annotations

from collections.abc import Iterable

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.ports.extractors import DataExtractorPort


class ExtractorFactory:
    """Registry resolving SourceAPI identifiers to concrete DataExtractorPort instances."""

    def __init__(self, extractors: Iterable[DataExtractorPort] = ()) -> None:
        self._registry: dict[SourceAPI, DataExtractorPort] = {}
        for extractor in extractors:
            self.register(extractor)

    def register(self, extractor: DataExtractorPort) -> None:
        """Registers an extractor under its declared source_api."""
        self._registry[extractor.source_api] = extractor

    def create(self, source_api: SourceAPI) -> DataExtractorPort:
        """Returns the registered extractor for source_api or raises ConfigurationError."""
        extractor = self._registry.get(source_api)
        if extractor is None:
            raise ConfigurationError(f"No extractor registered for SourceAPI={source_api.value!r}")
        return extractor

    def supported_apis(self) -> tuple[SourceAPI, ...]:
        """Returns registered SourceAPI values sorted deterministically."""
        return tuple(sorted(self._registry.keys(), key=lambda api: api.value))
