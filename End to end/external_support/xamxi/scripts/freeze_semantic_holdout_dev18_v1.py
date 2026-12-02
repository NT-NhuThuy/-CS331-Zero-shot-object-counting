#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json


ROOT = Path.cwd()

OUT = (
    ROOT
    / "Experiment/research/"
      "JOINT_SEMANTIC_COUNTING_V1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN FSC147 PSEUDO-DEV18 SEMANTIC HOLDOUT
#
# Principle:
# - block direct semantic equivalents / near-equivalents
# - do NOT block merely related categories
# - do NOT use fuzzy matching as GT
#
# This list is fixed BEFORE semantic model training.
# ============================================================

holdout = {

    "alcohol bottles": {
        "blocked_lvis_ids": [
            83,     # beer_bottle
            1188,   # wine_bottle
        ],
        "reason":
            "Direct subclasses of alcohol bottles.",
    },

    "buns": {
        "blocked_lvis_ids": [
            169,    # bun
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "caps": {
        "blocked_lvis_ids": [
            203,    # cap_(headwear)
            204,    # bottle_cap
        ],
        "reason":
            "FSC label is ambiguous; block both exact cap senses.",
    },

    "cement bags": {
        "blocked_lvis_ids": [],
        "reason":
            "No direct LVIS cement-bag equivalent found.",
    },

    "chewing gum pieces": {
        "blocked_lvis_ids": [
            159,    # bubble_gum
        ],
        "reason":
            "Near-direct chewing-gum semantic equivalent.",
    },

    "coffee beans": {
        "blocked_lvis_ids": [],
        "reason":
            "No direct coffee-bean category found; coffee_table/"
            "coffee_maker and other beans are not equivalent.",
    },

    "crayons": {
        "blocked_lvis_ids": [
            325,    # crayon
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "cupcake tray": {
        "blocked_lvis_ids": [
            347,    # cupcake
            1117,   # tray
        ],
        "reason":
            "Composite FSC query; conservatively block both components.",
    },

    "jade stones": {
        "blocked_lvis_ids": [
            491,    # gemstone
            597,    # jewel
        ],
        "reason":
            "Closest direct semantic equivalents to jade stones.",
    },

    "jeans": {
        "blocked_lvis_ids": [
            592,    # jean
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "kidney beans": {
        "blocked_lvis_ids": [],
        "reason":
            "No kidney-bean or generic bean category found; "
            "green_bean/jelly_bean are distinct classes.",
    },

    "lighters": {
        "blocked_lvis_ids": [
            584,    # igniter / lighter synonym
        ],
        "reason":
            "Direct synonym-equivalent category.",
    },

    "peppers": {
        "blocked_lvis_ids": [
            789,    # pepper
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "polka dot tiles": {
        "blocked_lvis_ids": [],
        "reason":
            "No semantic equivalent; projectile match was lexical noise.",
    },

    "stairs": {
        "blocked_lvis_ids": [],
        "reason":
            "stepladder and step_stool are related but not stairs.",
    },

    "straws": {
        "blocked_lvis_ids": [
            1024,   # straw_(for_drinking)
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "tomatoes": {
        "blocked_lvis_ids": [
            1099,   # tomato
        ],
        "reason":
            "Direct singular equivalent.",
    },

    "windows": {
        "blocked_lvis_ids": [],
        "reason":
            "window_box is not a window.",
    },
}


expected_dev18 = {
    "alcohol bottles",
    "buns",
    "caps",
    "cement bags",
    "chewing gum pieces",
    "coffee beans",
    "crayons",
    "cupcake tray",
    "jade stones",
    "jeans",
    "kidney beans",
    "lighters",
    "peppers",
    "polka dot tiles",
    "stairs",
    "straws",
    "tomatoes",
    "windows",
}


if set(holdout) != expected_dev18:
    raise RuntimeError(
        "DEV18 inventory mismatch."
    )


blocked_ids = sorted({
    int(cid)
    for info in holdout.values()
    for cid in info["blocked_lvis_ids"]
})


manifest = {
    "name":
        "semantic_holdout_fsc_dev18_v1",

    "purpose":
        "Prevent direct LVIS semantic supervision leakage "
        "into FSC147 pseudo-unseen DEV18.",

    "policy":
        "Block direct/near-direct semantic equivalents only; "
        "related but non-equivalent categories remain allowed.",

    "num_fsc_dev_classes":
        18,

    "num_blocked_lvis_categories":
        len(blocked_ids),

    "blocked_lvis_category_ids":
        blocked_ids,

    "fsc_dev_mapping":
        holdout,

    "original_fsc_val_used_for_selection":
        False,

    "fsc_test_accessed":
        False,

    "frozen_before_semantic_training":
        True,
}


out = (
    OUT
    / "semantic_holdout_fsc_dev18_v1.json"
)

out.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    )
    +
    "\n"
)


sha = hashlib.sha256(
    out.read_bytes()
).hexdigest()


sha_path = (
    OUT
    / "semantic_holdout_fsc_dev18_v1.sha256"
)

sha_path.write_text(
    f"{sha}  {out.name}\n"
)


print("=" * 100)
print("FROZEN SEMANTIC HOLDOUT")
print("=" * 100)

print(
    "FSC DEV classes:",
    len(holdout),
)

print(
    "Blocked LVIS categories:",
    len(blocked_ids),
)

print(
    "Blocked IDs:",
    blocked_ids,
)

print(
    "SHA256:",
    sha,
)

print()
print(
    "Manifest:",
    out,
)

print(
    "SHA file:",
    sha_path,
)

print()
print(
    "DO NOT modify this mapping "
    "based on semantic model results."
)
