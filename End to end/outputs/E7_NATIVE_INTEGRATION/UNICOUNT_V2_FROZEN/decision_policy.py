"""UNICOUNT V2 adaptive structural decision policy."""

import math

POLICY_VERSION = "UNICOUNT_V2_STRUCTURAL_FROZEN_V1"


def decide(
    baseline,
    loc_count,
    native_count=None,
    dual_yes=None,
    thu_clip=None,
    joint_accepted=None
):
    """
    GT-free point estimator.

    Native evidence may be omitted only when
    Loc has already corrected the baseline.
    Certification is handled separately.
    """

    for value in (baseline, loc_count):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid integer count")

    # Route 1: preserve original Loc corrections.

    if loc_count != baseline:
        return {
            "count": loc_count,
            "route": "LOC_CORRECTION"
        }

    # Remaining routes require native evidence.

    if type(native_count) is not int or native_count < 0:
        raise ValueError("Native count required")

    if type(dual_yes) is not int or dual_yes < 0:
        raise ValueError("Invalid native evidence")

    if thu_clip is None:
        raise ValueError("Thu presence count required")

    if not math.isfinite(thu_clip) or thu_clip < 0:
        raise ValueError("Invalid Thu count")

    if type(joint_accepted) is not bool:
        raise ValueError("Original Joint gate required")

    # Route 2: guarded presence veto.

    if (
        baseline > 0
        and thu_clip == 0
        and dual_yes == 0
        and native_count <= baseline
    ):
        return {
            "count": 0,
            "route": "THU_PRESENCE_VETO"
        }

    # Route 3: preserve native corrections.

    if native_count != baseline:
        return {
            "count": native_count,
            "route": "NATIVE_CORRECTION"
        }

    # Route 4: original Joint structural gate.

    proposed = math.floor(thu_clip + 0.5)

    if (
        joint_accepted
        and thu_clip > 0
        and 1 <= proposed < baseline
    ):
        return {
            "count": proposed,
            "route": "THU_JOINT_STRUCTURAL"
        }

    # Route 5: retain baseline.

    return {
        "count": baseline,
        "route": "KEEP_BASELINE"
    }
