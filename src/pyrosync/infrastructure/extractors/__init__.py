"""Async NASA API extractors and registry factory."""

from pyrosync.infrastructure.extractors.appeears_extractor import AppeearsExtractor
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import CmrGlobalMaskExtractor
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import CmrLpDaacExtractor
from pyrosync.infrastructure.extractors.factory import ExtractorFactory
from pyrosync.infrastructure.extractors.firms_extractor import FirmsExtractor
from pyrosync.infrastructure.extractors.firms_global_extractor import FirmsGlobalExtractor
from pyrosync.infrastructure.extractors.gesdisc_merra2_extractor import GesdiscMerra2Extractor
from pyrosync.infrastructure.extractors.ornl_modis_extractor import (
    OrnlModisExtractor,
    plan_ornl_geodesic_tiles,
)
from pyrosync.infrastructure.extractors.power_extractor import (
    PowerExtractor,
    plan_power_tiles,
    snap_merra2_points,
)
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import PowerS3ZarrExtractor

__all__ = [
    "AppeearsExtractor",
    "CmrGlobalMaskExtractor",
    "CmrLpDaacExtractor",
    "ExtractorFactory",
    "FirmsExtractor",
    "FirmsGlobalExtractor",
    "GesdiscMerra2Extractor",
    "OrnlModisExtractor",
    "PowerExtractor",
    "PowerS3ZarrExtractor",
    "plan_ornl_geodesic_tiles",
    "plan_power_tiles",
    "snap_merra2_points",
]
