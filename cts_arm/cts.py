"""CTS context shared by upstream routing, audit, and finalization.

The builder/validator in validation_profiles.py uses the clinical task scope.
This adapter implements the archived ON/OFF empirical-payload intervention.
"""
import copy
from .validation_profiles import validate_profiles

IDENTITY_FIELDS = {"q_type", "visual_condition", "model_id", "family", "input_condition",
                   "base_model_id", "other_model_id", "same_family"}


def mask_profile(profile):
    """Retain identities/schema/order; null every other empirical leaf."""
    if isinstance(profile, dict):
        return {k: copy.deepcopy(v) if k in IDENTITY_FIELDS else mask_profile(v)
                for k, v in profile.items()}
    if isinstance(profile, list):
        return [mask_profile(v) for v in profile]
    return None


def profile_context(profiles, task, visual_condition, enabled=True):
    """Call before EACH routing/review phase, not only at the final answer."""
    validate_profiles(profiles)
    rows = [r for r in profiles["strata"]
            if (r["q_type"], r["visual_condition"]) == (task, visual_condition)]
    if len(rows) != 1:
        raise ValueError("One exact task/condition validation profile is required")
    return copy.deepcopy(rows[0]) if enabled else mask_profile(rows[0])
