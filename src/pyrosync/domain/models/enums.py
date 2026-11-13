"""Canonical domain enumerations."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class SourceAPI(StrEnum):
    FIRMS = "FIRMS"
    POWER = "POWER"
    ORNL_MODIS = "ORNL_MODIS"
    CMR_LPDAAC = "CMR_LPDAAC"
    APPEEARS = "APPEEARS"


class ProcessingTier(StrEnum):
    SP = "SP"
    NRT = "NRT"
    STATIC = "STATIC"
    REANALYSIS = "REANALYSIS"


class SensorFamily(StrEnum):
    MODIS = "MODIS"
    VIIRS = "VIIRS"


class DiurnalWindow(StrEnum):
    LATE_NIGHT = "LATE_NIGHT"
    MORNING_DAY = "MORNING_DAY"
    AFTERNOON_DAY = "AFTERNOON_DAY"
    EVENING_NIGHT = "EVENING_NIGHT"


class ObservationStatus(StrEnum):
    OBSERVED_FIRE = "OBSERVED_FIRE"
    OBSERVED_NO_FIRE = "OBSERVED_NO_FIRE"
    UNOBSERVED_CLOUD = "UNOBSERVED_CLOUD"
    UNOBSERVED_BOWTIE_GLINT = "UNOBSERVED_BOWTIE_GLINT"
    UNOBSERVED_NO_PASS = "UNOBSERVED_NO_PASS"
    NON_BURNABLE_WATER = "NON_BURNABLE_WATER"


class FireMaskCode(IntEnum):
    NO_PASS = -1
    NOT_PROCESSED = 0
    BOWTIE_DELETION = 1
    SUN_GLINT = 2
    WATER = 3
    CLOUD = 4
    CLEAR_LAND = 5
    UNKNOWN = 6
    FIRE_LOW = 7
    FIRE_NOMINAL = 8
    FIRE_HIGH = 9


class WorkUnitStatus(StrEnum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
