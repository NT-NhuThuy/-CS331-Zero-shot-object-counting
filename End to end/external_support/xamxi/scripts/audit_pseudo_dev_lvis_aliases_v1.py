#!/usr/bin/env python3

from pathlib import Path
import json
import re

import pandas as pd


ROOT = Path.cwd()

LVIS = (
    ROOT
    / "data/lvis_v1/annotations/lvis_v1_val.json"
)

OUT = (
    ROOT
    / "Experiment/research/JOINT_SEMANTIC_COUNTING_V1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def norm(x):

    x = str(x).lower()

    x = x.replace(
        "_",
        " ",
    )

    x = re.sub(
        r"\([^)]*\)",
        " ",
        x,
    )

    x = re.sub(
        r"[^a-z0-9\s]",
        " ",
        x,
    )

    x = re.sub(
        r"\s+",
        " ",
        x,
    )

    return x.strip()


# ============================================================
# Search terms are for AUDIT ONLY.
# Nothing here automatically becomes GT or a mapping.
# ============================================================

SEARCH = {
    "alcohol bottles": [
        "alcohol",
        "bottle",
        "wine",
        "beer",
        "liquor",
    ],

    "caps": [
        "cap",
        "hat",
    ],

    "cement bags": [
        "cement",
        "bag",
        "sack",
    ],

    "chewing gum pieces": [
        "gum",
        "chewing",
    ],

    "coffee beans": [
        "coffee",
        "bean",
    ],

    "cupcake tray": [
        "cupcake",
        "tray",
    ],

    "jade stones": [
        "jade",
        "gem",
        "gemstone",
        "jewel",
        "stone",
    ],

    "kidney beans": [
        "kidney",
        "bean",
    ],

    "polka dot tiles": [
        "polka",
        "dot",
        "tile",
    ],

    "stairs": [
        "stair",
        "staircase",
        "stairway",
        "step",
    ],

    "windows": [
        "window",
    ],
}


with open(
    LVIS,
    "r",
) as f:

    d = json.load(f)


categories = d[
    "categories"
]


rows = []


for query, terms in SEARCH.items():

    print()
    print("=" * 110)
    print(query.upper())
    print("=" * 110)

    found = []

    for c in categories:

        cid = int(
            c["id"]
        )

        name = str(
            c["name"]
        )

        synonyms = [
            str(x)
            for x in c.get(
                "synonyms",
                [],
            )
        ]

        aliases = (
            [name]
            +
            synonyms
        )

        aliases_norm = [
            norm(x)
            for x in aliases
        ]

        matched_terms = []

        matched_aliases = []

        for term in terms:

            tn = norm(
                term
            )

            for raw, an in zip(
                aliases,
                aliases_norm,
            ):

                if tn in an:

                    matched_terms.append(
                        term
                    )

                    matched_aliases.append(
                        raw
                    )

        if matched_terms:

            found.append(
                (
                    cid,
                    name,
                    sorted(
                        set(
                            matched_terms
                        )
                    ),
                    sorted(
                        set(
                            matched_aliases
                        )
                    ),
                    synonyms,
                )
            )

    found.sort(
        key=lambda x: x[0]
    )

    for (
        cid,
        name,
        terms_hit,
        aliases_hit,
        synonyms,
    ) in found:

        print(
            f"{cid:4d} | "
            f"{name:<35s} | "
            f"terms={terms_hit} | "
            f"aliases={aliases_hit}"
        )

        rows.append(
            {
                "fsc_query":
                    query,

                "lvis_category_id":
                    cid,

                "lvis_category_name":
                    name,

                "matched_terms":
                    " | ".join(
                        terms_hit
                    ),

                "matched_aliases":
                    " | ".join(
                        aliases_hit
                    ),

                "all_synonyms":
                    " | ".join(
                        synonyms
                    ),
            }
        )


out = pd.DataFrame(
    rows
)

path = (
    OUT
    /
    "pseudo_dev_lvis_alias_audit_v1.csv"
)

out.to_csv(
    path,
    index=False,
)

print()
print("=" * 110)
print("SAVED")
print("=" * 110)

print(path)

print()
print(
    "NOTE: audit only. "
    "No category was automatically accepted."
)

print(
    "FSC147 TEST was NOT accessed."
)
