"""Pure stateless scientific and geospatial harmonization policies."""

from pyrosync.domain.policies.frp_calibration import (
    DEFAULT_MODIS_EQUIV_MDL_MW,
    above_modis_equiv_mdl_expr,
    calibrated_frp_expr,
    frp_density_expr,
)
from pyrosync.domain.policies.global_sharding import (
    boundary_geo_span_from_h3,
    is_valid_h3_shard,
    preset_covering_shard_ids,
    resolve_shard_id_expr,
    shard_halo_ids,
    shard_owner_expr,
    shard_owner_for_cell,
    shards_from_aoi_presets,
)
from pyrosync.domain.policies.ml_features import (
    compute_causal_vegetation_features,
    compute_causal_weather_features,
    compute_cyclic_solar_expressions,
    compute_sparse_neighbor_fire_features,
)
from pyrosync.domain.policies.observation_mask import (
    DEFAULT_CLEAR_LAND_THRESHOLD,
    DEFAULT_MIN_IPW_CLEAR_FRACTION,
    classify_observation_status_expr,
    detection_opportunity_weight_expr,
    dominant_obs_mask_key_expr,
)
from pyrosync.domain.policies.orbital_drift import (
    classify_diurnal_window,
    compute_local_solar_hour,
    diurnal_window_expr,
    local_solar_hour_expr,
)
from pyrosync.domain.policies.pixel_geometry import (
    MODIS_NADIR_AREA_KM2,
    VIIRS_NADIR_AREA_KM2,
    compute_pixel_area_km2,
    estimate_scan_angle_deg,
    estimate_scan_angle_deg_expr,
    pixel_area_km2_expr,
    viirs_aggregation_zone_expr,
)
from pyrosync.domain.policies.qa_bitmask import (
    modis_qa_is_valid_expr,
    modis_qa_is_water_expr,
    vnp14a1_qa_has_adjacent_cloud_expr,
    vnp14a1_qa_has_adjacent_water_expr,
    vnp14a1_qa_has_glint_expr,
    vnp14a1_qa_is_valid_land_expr,
    vnp14a1_qa_is_water_expr,
    vnp14img_qa_has_bowtie_expr,
    vnp14img_qa_has_glint_expr,
    vnp14img_qa_is_nominal_expr,
)
from pyrosync.domain.policies.sp_leakage_guard import (
    assign_sample_weight_expr,
    build_train_eligibility_expr,
    calibrate_prior_logit,
)
from pyrosync.domain.policies.sp_nrt_reconciliation import (
    compute_sp_cutoff_date,
    is_sp_finalized_expr,
    reconcile_sp_and_nrt_lazy,
)
from pyrosync.domain.policies.spatial_poly import geojson_or_bbox_to_h3_poly, shard_to_h3_poly

__all__ = [
    "DEFAULT_CLEAR_LAND_THRESHOLD",
    "DEFAULT_MIN_IPW_CLEAR_FRACTION",
    "DEFAULT_MODIS_EQUIV_MDL_MW",
    "MODIS_NADIR_AREA_KM2",
    "VIIRS_NADIR_AREA_KM2",
    "above_modis_equiv_mdl_expr",
    "assign_sample_weight_expr",
    "boundary_geo_span_from_h3",
    "build_train_eligibility_expr",
    "calibrate_prior_logit",
    "calibrated_frp_expr",
    "classify_diurnal_window",
    "classify_observation_status_expr",
    "compute_causal_vegetation_features",
    "compute_causal_weather_features",
    "compute_cyclic_solar_expressions",
    "compute_local_solar_hour",
    "compute_pixel_area_km2",
    "compute_sp_cutoff_date",
    "compute_sparse_neighbor_fire_features",
    "detection_opportunity_weight_expr",
    "diurnal_window_expr",
    "dominant_obs_mask_key_expr",
    "estimate_scan_angle_deg",
    "estimate_scan_angle_deg_expr",
    "frp_density_expr",
    "geojson_or_bbox_to_h3_poly",
    "is_sp_finalized_expr",
    "is_valid_h3_shard",
    "local_solar_hour_expr",
    "modis_qa_is_valid_expr",
    "modis_qa_is_water_expr",
    "pixel_area_km2_expr",
    "preset_covering_shard_ids",
    "reconcile_sp_and_nrt_lazy",
    "resolve_shard_id_expr",
    "shard_halo_ids",
    "shard_owner_expr",
    "shard_owner_for_cell",
    "shard_to_h3_poly",
    "shards_from_aoi_presets",
    "viirs_aggregation_zone_expr",
    "vnp14a1_qa_has_adjacent_cloud_expr",
    "vnp14a1_qa_has_adjacent_water_expr",
    "vnp14a1_qa_has_glint_expr",
    "vnp14a1_qa_is_valid_land_expr",
    "vnp14a1_qa_is_water_expr",
    "vnp14img_qa_has_bowtie_expr",
    "vnp14img_qa_has_glint_expr",
    "vnp14img_qa_is_nominal_expr",
]
