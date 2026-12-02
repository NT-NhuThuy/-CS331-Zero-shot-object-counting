#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import json
import re

import pandas as pd


ROOT = Path.cwd()

LVIS_JSON = (
    ROOT
    / "data/lvis_v1/annotations/lvis_v1_val.json"
)

FSC_TRAIN = (
    ROOT
    / "generated/fsc147_instance_set_supervision/"
      "train/relation_graph_images.csv"
)

FSC_VAL = (
    ROOT
    / "generated/fsc147_instance_set_supervision/"
      "val/relation_graph_images.csv"
)

PSEUDO = (
    ROOT
    / "generated/v5_pseudo_unseen_split_v1/"
      "query_assignment.csv"
)

OUT = (
    ROOT
    / "Experiment/research/"
      "JOINT_SEMANTIC_COUNTING_V1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def norm(x):
    x = str(x).lower().strip()

    x = x.replace(
        "_",
        " ",
    )

    x = x.replace(
        "-",
        " ",
    )

    x = re.sub(
        r"[^\w\s]",
        " ",
        x,
    )

    x = re.sub(
        r"\s+",
        " ",
        x,
    )

    return x.strip()


def norm_without_parenthetical(x):
    x = re.sub(
        r"\([^)]*\)",
        "",
        str(x),
    )

    return norm(x)


# ============================================================
# LVIS CATEGORY DICTIONARY
#
# Use VAL json only because train and val share the same
# category vocabulary. Avoid parsing the 1.1 GB train JSON.
# ============================================================

print("=" * 100)
print("LOAD LVIS CATEGORIES")
print("=" * 100)

with open(
    LVIS_JSON,
    "r",
) as f:

    d = json.load(f)

categories = d[
    "categories"
]

print(
    "LVIS categories:",
    len(categories),
)

alias_to_ids = defaultdict(
    set
)

cat_by_id = {}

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

    cat_by_id[cid] = {
        "name": name,
        "synonyms": synonyms,
    }

    aliases = set()

    aliases.add(
        norm(name)
    )

    aliases.add(
        norm_without_parenthetical(
            name
        )
    )

    for s in synonyms:

        aliases.add(
            norm(s)
        )

        aliases.add(
            norm_without_parenthetical(
                s
            )
        )

    aliases.discard("")

    for a in aliases:

        alias_to_ids[
            a
        ].add(
            cid
        )


# ============================================================
# FSC QUERIES
# ============================================================

train_df = pd.read_csv(
    FSC_TRAIN
)

val_df = pd.read_csv(
    FSC_VAL
)

if "query" not in train_df.columns:
    raise RuntimeError(
        "TRAIN metadata missing query."
    )

if "query" not in val_df.columns:
    raise RuntimeError(
        "VAL metadata missing query."
    )

train_queries = sorted(
    train_df[
        "query"
    ]
    .dropna()
    .astype(str)
    .unique()
)

val_queries = sorted(
    val_df[
        "query"
    ]
    .dropna()
    .astype(str)
    .unique()
)

print()
print("=" * 100)
print("FSC147 QUERY INVENTORY")
print("=" * 100)

print(
    "TRAIN queries:",
    len(train_queries),
)

print(
    "original VAL queries:",
    len(val_queries),
)

print(
    "TRAIN/VAL overlap:",
    len(
        set(train_queries)
        &
        set(val_queries)
    ),
)


# ============================================================
# PSEUDO SPLIT
# ============================================================

pseudo = pd.read_csv(
    PSEUDO
)

print()
print("=" * 100)
print("PSEUDO SPLIT SCHEMA")
print("=" * 100)

print(
    pseudo.columns.tolist()
)

query_col = None

for c in [
    "query",
    "class_name",
    "category_name",
    "category",
]:

    if c in pseudo.columns:
        query_col = c
        break

if query_col is None:
    raise RuntimeError(
        "Could not identify query column "
        f"in {pseudo.columns.tolist()}"
    )


assignment_col = None

for c in [
    "assignment",
    "partition",
    "subset",
    "split",
    "role",
]:

    if c in pseudo.columns:
        assignment_col = c
        break

if assignment_col is None:
    raise RuntimeError(
        "Could not identify assignment column "
        f"in {pseudo.columns.tolist()}"
    )


pseudo_role = {}

for _, row in pseudo.iterrows():

    q = str(
        row[
            query_col
        ]
    )

    role = str(
        row[
            assignment_col
        ]
    )

    pseudo_role[
        q
    ] = role


print(
    "assignment column:",
    assignment_col,
)

print(
    pseudo[
        assignment_col
    ].value_counts(
        dropna=False
    ).to_string()
)


# ============================================================
# HIGH-PRECISION MATCHING
#
# V1 intentionally uses exact LVIS names/synonyms only.
# No fuzzy matching yet.
# ============================================================

rows = []

all_fsc = []

for q in train_queries:

    all_fsc.append(
        (
            q,
            "FSC_TRAIN",
        )
    )

for q in val_queries:

    all_fsc.append(
        (
            q,
            "FSC_ORIGINAL_VAL",
        )
    )


for query, source in all_fsc:

    qn = norm(
        query
    )

    ids = sorted(
        alias_to_ids.get(
            qn,
            set(),
        )
    )

    if len(ids) == 1:

        cid = ids[0]

        status = (
            "MATCH"
        )

        match_type = (
            "exact_name_or_synonym"
        )

        lvis_name = (
            cat_by_id[
                cid
            ][
                "name"
            ]
        )

        synonyms = " | ".join(
            cat_by_id[
                cid
            ][
                "synonyms"
            ]
        )

    elif len(ids) > 1:

        cid = None

        status = (
            "AMBIGUOUS"
        )

        match_type = (
            "multiple_exact_aliases"
        )

        lvis_name = " | ".join(
            cat_by_id[
                x
            ][
                "name"
            ]
            for x in ids
        )

        synonyms = ""

    else:

        cid = None

        status = (
            "UNRESOLVED"
        )

        match_type = (
            "none"
        )

        lvis_name = ""

        synonyms = ""

    rows.append(
        {
            "fsc_query":
                query,

            "fsc_normalized":
                qn,

            "fsc_source":
                source,

            "pseudo_role":
                pseudo_role.get(
                    query,
                    ""
                ),

            "status":
                status,

            "match_type":
                match_type,

            "lvis_category_id":
                cid,

            "lvis_category_name":
                lvis_name,

            "lvis_synonyms":
                synonyms,
        }
    )


out = pd.DataFrame(
    rows
)

csv_path = (
    OUT
    /
    "fsc147_lvis_mapping_v1.csv"
)

out.to_csv(
    csv_path,
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 100)
print("FSC147 ↔ LVIS HIGH-PRECISION MAPPING V1")
print("=" * 100)

for source in [
    "FSC_TRAIN",
    "FSC_ORIGINAL_VAL",
]:

    x = out[
        out[
            "fsc_source"
        ]
        ==
        source
    ]

    print()
    print(source)

    print(
        x[
            "status"
        ]
        .value_counts()
        .to_string()
    )


print()
print("=" * 100)
print("PSEUDO DEV MATCHES")
print("=" * 100)

dev_mask = (
    out[
        "pseudo_role"
    ]
    .astype(str)
    .str.upper()
    .str.contains(
        "DEV"
    )
)

dev = out[
    dev_mask
]

print(
    "pseudo DEV rows:",
    len(dev),
)

if len(dev):

    print(
        dev[
            [
                "fsc_query",
                "status",
                "lvis_category_id",
                "lvis_category_name",
            ]
        ]
        .to_string(
            index=False
        )
    )


print()
print("=" * 100)
print("UNRESOLVED / AMBIGUOUS")
print("=" * 100)

unresolved = out[
    out[
        "status"
    ]
    !=
    "MATCH"
]

print(
    unresolved[
        [
            "fsc_query",
            "fsc_source",
            "pseudo_role",
            "status",
            "lvis_category_name",
        ]
    ]
    .to_string(
        index=False
    )
)

print()
print(
    "Saved:",
    csv_path,
)

print()
print(
    "IMPORTANT: FSC147 TEST was NOT read."
)
