"""Google Health ingestion contracts, verified against the provider catalog.

Source: https://developers.google.com/health/data-types (2026-11-05).
Keep unsupported types explicit so coverage cannot silently claim completeness.
"""

from dataclasses import dataclass

SCOPE_PREFIX = "https://www.googleapis.com/auth/googlehealth."
_ACT = "activity_and_fitness.readonly"
_MET = "health_metrics_and_measurements.readonly"
_NUT = "nutrition.readonly"


@dataclass(frozen=True)
class HealthStream:
    """One provider representation and its required read permission."""

    key: str
    scope: str
    method: str = "list"
    version: str = "v4"


HEALTH_STREAMS = (
    HealthStream("active-energy-burned", _ACT),
    HealthStream("active-minutes", _ACT),
    HealthStream("active-zone-minutes", _ACT),
    HealthStream("activity-level", _ACT),
    HealthStream("altitude", _ACT),
    HealthStream("blood-glucose", _MET),
    HealthStream("body-fat", _MET),
    HealthStream("calories-in-heart-rate-zone", _ACT, "rollUp"),
    HealthStream("core-body-temperature", _MET),
    HealthStream("daily-heart-rate-variability", _MET),
    HealthStream("daily-heart-rate-zones", _MET),
    HealthStream("daily-oxygen-saturation", _MET),
    HealthStream("daily-respiratory-rate", _MET),
    HealthStream("daily-resting-heart-rate", _MET),
    HealthStream("daily-sleep-temperature-derivations", _MET),
    HealthStream("daily-vo2-max", _ACT),
    HealthStream("distance", _ACT),
    HealthStream("electrocardiogram", "ecg.readonly"),
    HealthStream("exercise", _ACT),
    HealthStream("floors", _ACT, "reconcile"),
    HealthStream("food", _NUT),
    HealthStream("food-measurement-unit", _NUT),
    HealthStream("heart-rate", _MET),
    HealthStream("heart-rate-variability", _MET),
    HealthStream("height", _MET),
    HealthStream("hydration-log", _NUT),
    HealthStream("irregular-rhythm-notification", "irn.readonly"),
    HealthStream("nutrition-log", _NUT),
    HealthStream("oxygen-saturation", _MET),
    HealthStream("respiratory-rate-sleep-summary", _MET),
    HealthStream("run-vo2-max", _ACT),
    HealthStream("sedentary-period", _ACT),
    HealthStream("skin-temperature-sensors", _MET, "list", "v4beta"),
    HealthStream("sleep", "sleep.readonly"),
    HealthStream("steps", _ACT),
    HealthStream("swim-lengths-data", _ACT),
    HealthStream("time-in-heart-rate-zone", _ACT),
    HealthStream("total-calories", _ACT, "rollUp"),
    HealthStream("vo2-max", _ACT),
    HealthStream("weight", _MET),
    HealthStream("profile", "profile.readonly", "resource"),
    HealthStream("settings", "settings.readonly", "resource"),
    HealthStream("irnProfile", "irn.readonly", "resource"),
    HealthStream("pairedDevices", "settings.readonly", "devices"),
)

UNREADABLE_DATA_TYPES = ("menstrual-period", "moods", "ovulation-test", "symptoms")
