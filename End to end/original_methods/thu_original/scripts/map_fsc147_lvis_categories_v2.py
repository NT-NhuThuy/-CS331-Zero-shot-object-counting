#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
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


# ============================================================
# TEXT NORMALIZATION
# ============================================================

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
        r"\([^)]*\)",
        "",
        x,
    )

    x = re.sub(
        r"[^\w\s&]",
        " ",
        x,
    )

    x = re.sub(
        r"\s+",
        " ",
        x,
    )

    return x.strip()


IRREGULAR = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "geese": "goose",
    "mice": "mouse",
    "teeth": "tooth",
    "feet": "foot",
    "fishes": "fish",
    "buffaloes": "buffalo",
    "tomatoes": "tomato",
    "potatoes": "potato",
}


def singular_word(w):

    w = str(w)

    if w in IRREGULAR:
        return IRREGULAR[w]

    if len(w) <= 3:
        return w

    if (
        w.endswith("ies")
        and
        len(w) > 4
    ):
        return (
            w[:-3]
            +
            "y"
        )

    for suffix in [
        "ches",
        "shes",
        "xes",
        "zes",
        "sses",
    ]:

        if w.endswith(
            suffix
        ):

            return w[:-2]

    if (
        w.endswith("s")
        and
        not w.endswith("ss")
        and
        not w.endswith("us")
        and
        not w.endswith("is")
    ):
        return w[:-1]

    return w


def singular_phrase(x):

    x = norm(x)

    return " ".join(
        singular_word(w)
        for w in x.split()
    )


def variants(x):

    out = {
        norm(x),
        singular_phrase(x),
    }

    out.discard("")

    return out


# ============================================================
# LOAD LVIS VOCABULARY
# ============================================================

print("=" * 110)
print("LOAD LVIS VOCABULARY")
print("=" * 110)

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

cat_by_id = {}

alias_to_ids = defaultdict(
    set
)

cat_aliases = {}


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

    aliases = set()

    for text in (
        [name]
        +
        synonyms
    ):

        aliases.update(
            variants(text)
        )

    aliases.discard("")

    cat_by_id[cid] = {
        "name":
            name,

        "synonyms":
            synonyms,
    }

    cat_aliases[cid] = (
        aliases
    )

    for a in aliases:

        alias_to_ids[
            a
        ].add(
            cid
        )


# ============================================================
# LOAD FSC QUERY INVENTORY
# ============================================================

train_df = pd.read_csv(
    FSC_TRAIN
)

val_df = pd.read_csv(
    FSC_VAL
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


pseudo = pd.read_csv(
    PSEUDO
)

pseudo_role = dict(
    zip(
        pseudo["query"].astype(str),
        pseudo["role"].astype(str),
    )
)


# ============================================================
# LEXICAL CANDIDATE SCORE
#
# IMPORTANT:
# This score is ONLY for review.
# It NEVER automatically creates a semantic mapping.
# ============================================================

def candidate_score(
    query,
    alias,
):

    q = singular_phrase(
        query
    )

    a = singular_phrase(
        alias
    )

    q_tokens = set(
        q.split()
    )

    a_tokens = set(
        a.split()
    )

    if (
        not q_tokens
        or
        not a_tokens
    ):
        return 0.0

    inter = len(
        q_tokens
        &
        a_tokens
    )

    union = len(
        q_tokens
        |
        a_tokens
    )

    jaccard = (
        inter
        /
        union
    )

    seq = SequenceMatcher(
        None,
        q,
        a,
    ).ratio()

    containment_bonus = 0.0

    if (
        q_tokens.issubset(
            a_tokens
        )
        or
        a_tokens.issubset(
            q_tokens
        )
    ):
        containment_bonus = (
            0.08
        )

    score = (
        0.60
        *
        seq
        +
        0.40
        *
        jaccard
        +
        containment_bonus
    )

    return min(
        float(score),
        1.0,
    )


def top_candidates(
    query,
    topk=5,
):

    scored = []

    for cid, aliases in (
        cat_aliases.items()
    ):

        best_score = -1.0
        best_alias = ""

        for alias in aliases:

            s = candidate_score(
                query,
                alias,
            )

            if s > best_score:

                best_score = s
                best_alias = alias

        scored.append(
            (
                best_score,
                cid,
                best_alias,
            )
        )

    scored.sort(
        reverse=True
    )

    return scored[
        :topk
    ]


# ============================================================
# SAFE AUTO-MAPPING
#
# Accepted automatically ONLY if normalized/singular exact
# alias resolves to exactly one LVIS category.
# ============================================================

summary_rows = []
candidate_rows = []


def process_query(
    query,
    source,
):

    q_variants = variants(
        query
    )

    matched_ids = set()

    matched_forms = []

    for qv in q_variants:

        ids = alias_to_ids.get(
            qv,
            set(),
        )

        for cid in ids:

            matched_ids.add(
                cid
            )

            matched_forms.append(
                (
                    qv,
                    cid,
                )
            )

    if len(
        matched_ids
    ) == 1:

        cid = next(
            iter(
                matched_ids
            )
        )

        raw_norm = norm(
            query
        )

        if raw_norm in (
            cat_aliases[
                cid
            ]
        ):

            status = (
                "EXACT_SAFE"
            )

        else:

            status = (
                "SINGULAR_SAFE"
            )

        summary_rows.append(
            {
                "fsc_query":
                    query,

                "fsc_source":
                    source,

                "pseudo_role":
                    pseudo_role.get(
                        query,
                        "",
                    ),

                "status":
                    status,

                "lvis_category_id":
                    cid,

                "lvis_category_name":
                    cat_by_id[
                        cid
                    ][
                        "name"
                    ],

                "lvis_synonyms":
                    " | ".join(
                        cat_by_id[
                            cid
                        ][
                            "synonyms"
                        ]
                    ),
            }
        )

        return

    if len(
        matched_ids
    ) > 1:

        status = (
            "AMBIGUOUS_EXACT"
        )

    else:

        status = (
            "REVIEW"
        )

    summary_rows.append(
        {
            "fsc_query":
                query,

            "fsc_source":
                source,

            "pseudo_role":
                pseudo_role.get(
                    query,
                    "",
                ),

            "status":
                status,

            "lvis_category_id":
                "",

            "lvis_category_name":
                "",

            "lvis_synonyms":
                "",
        }
    )

    # Fuzzy candidates are review only.
    for rank, (
        score,
        cid,
        alias,
    ) in enumerate(
        top_candidates(
            query,
            topk=5,
        ),
        start=1,
    ):

        candidate_rows.append(
            {
                "fsc_query":
                    query,

                "fsc_source":
                    source,

                "pseudo_role":
                    pseudo_role.get(
                        query,
                        "",
                    ),

                "rank":
                    rank,

                "score":
                    score,

                "matched_alias":
                    alias,

                "lvis_category_id":
                    cid,

                "lvis_category_name":
                    cat_by_id[
                        cid
                    ][
                        "name"
                    ],

                "lvis_synonyms":
                    " | ".join(
                        cat_by_id[
                            cid
                        ][
                            "synonyms"
                        ]
                    ),
            }
        )


for q in train_queries:

    process_query(
        q,
        "FSC_TRAIN",
    )


for q in val_queries:

    process_query(
        q,
        "FSC_ORIGINAL_VAL",
    )


summary = pd.DataFrame(
    summary_rows
)

candidates = pd.DataFrame(
    candidate_rows
)


summary_path = (
    OUT
    /
    "fsc147_lvis_mapping_v2.csv"
)

candidate_path = (
    OUT
    /
    "fsc147_lvis_candidates_v2.csv"
)


summary.to_csv(
    summary_path,
    index=False,
)

candidates.to_csv(
    candidate_path,
    index=False,
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 110)
print("V2 SAFE MAPPING SUMMARY")
print("=" * 110)

for source in [
    "FSC_TRAIN",
    "FSC_ORIGINAL_VAL",
]:

    x = summary[
        summary[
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
print("=" * 110)
print("PSEUDO DEV — SAFE MATCHES")
print("=" * 110)

dev = summary[
    summary[
        "pseudo_role"
    ]
    ==
    "DEV_UNSEEN"
]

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
print("=" * 110)
print("PSEUDO DEV — REVIEW CANDIDATES")
print("=" * 110)

dev_queries = set(
    dev[
        dev[
            "status"
        ]
        .isin(
            [
                "REVIEW",
                "AMBIGUOUS_EXACT",
            ]
        )
    ][
        "fsc_query"
    ]
)


dev_candidates = candidates[
    candidates[
        "fsc_query"
    ]
    .isin(
        dev_queries
    )
]


if len(
    dev_candidates
):

    print(
        dev_candidates[
            [
                "fsc_query",
                "rank",
                "score",
                "matched_alias",
                "lvis_category_id",
                "lvis_category_name",
            ]
        ]
        .to_string(
            index=False
        )
    )

else:

    print(
        "No unresolved DEV queries."
    )


print()
print("=" * 110)
print("FILES")
print("=" * 110)

print(
    summary_path
)

print(
    candidate_path
)

print()
print(
    "No fuzzy candidate was automatically accepted."
)

print(
    "Original FSC TEST was NOT accessed."
)
