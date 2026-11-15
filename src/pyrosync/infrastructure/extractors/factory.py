"""Factory registry mapping SourceAPI enums to regional and global NASA extractors."""

from __future__ import annotations

from collections.abc import Iterable

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.ports.extractors import DataExtractorPort, GlobalBatchExtractorPort


class ExtractorFactory:
    """Registry resolving SourceAPI identifiers to regional and global batch extractors."""

    def __init__(
        self,
        extractors: Iterable[DataExtractorPort] = (),
        global_extractors: Iterable[GlobalBatchExtractorPort] = (),
        *,
        mod44b_extractor: GlobalBatchExtractorPort | None = None,
        dem_extractor: GlobalBatchExtractorPort | None = None,
    ) -> None:
        self._registry: dict[SourceAPI, DataExtractorPort] = {}
        self._global_registry: dict[SourceAPI, GlobalBatchExtractorPort] = {}
        self._mod44b_extractor = mod44b_extractor
        self._dem_extractor = dem_extractor
        for extractor in extractors:
            self.register(extractor)
        for g_extractor in global_extractors:
            self.register_global(g_extractor)

    def register(self, extractor: DataExtractorPort) -> None:
        """Registers a regional extractor under its declared source_api."""
        self._registry[extractor.source_api] = extractor

    def register_global(self, extractor: GlobalBatchExtractorPort) -> None:
        """Registers a global fanout extractor under its declared source_api."""
        self._global_registry[extractor.source_api] = extractor

    def register_mod44b(self, extractor: GlobalBatchExtractorPort) -> None:
        """Registers the active MOD44B.061 annual tree cover extractor."""
        self._mod44b_extractor = extractor

    def register_dem(self, extractor: GlobalBatchExtractorPort) -> None:
        """Registers the active planetary DEM extractor."""
        self._dem_extractor = extractor

    def create(self, source_api: SourceAPI) -> DataExtractorPort:
        """Returns the registered regional extractor or raises ConfigurationError."""
        extractor = self._registry.get(source_api)
        if extractor is None:
            raise ConfigurationError(f"No extractor registered for SourceAPI={source_api.value!r}")
        return extractor

    def create_global(self, source_api: SourceAPI) -> GlobalBatchExtractorPort:
        """Returns the registered global extractor or raises ConfigurationError."""
        extractor = self._global_registry.get(source_api)
        if extractor is None:
            raise ConfigurationError(
                f"No global extractor registered for SourceAPI={source_api.value!r}"
            )
        return extractor

    def create_global_for_product(
        self,
        source_api: SourceAPI,
        product: str,
    ) -> GlobalBatchExtractorPort:
        """Resolves a global extractor cleanly by (source_api, product)."""
        if source_api == SourceAPI.APPEEARS:
            upper = product.upper()
            if upper == "COPERNICUS_DEM_90M" and self._dem_extractor is not None:
                return self._dem_extractor
            if upper.startswith("MOD44B") and self._mod44b_extractor is not None:
                return self._mod44b_extractor
        return self.create_global(source_api)

    def create_mod44b(self) -> GlobalBatchExtractorPort:
        """Returns the configured annual MOD44B.061 extractor."""
        if self._mod44b_extractor is None:
            raise ConfigurationError("No MOD44B annual extractor configured")
        return self._mod44b_extractor

    def create_dem(self) -> GlobalBatchExtractorPort:
        """Returns the configured global DEM extractor."""
        if self._dem_extractor is None:
            raise ConfigurationError("No global DEM extractor configured")
        return self._dem_extractor

    def supported_apis(self) -> tuple[SourceAPI, ...]:
        """Returns registered regional SourceAPI values sorted deterministically."""
        return tuple(sorted(self._registry.keys(), key=lambda api: api.value))

    def supported_global_apis(self) -> tuple[SourceAPI, ...]:
        """Returns registered global SourceAPI values sorted deterministically."""
        return tuple(sorted(self._global_registry.keys(), key=lambda api: api.value))
