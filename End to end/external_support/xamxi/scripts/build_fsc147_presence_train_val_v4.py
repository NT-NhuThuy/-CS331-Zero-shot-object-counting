#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip


ROOT = Path(".").resolve()

SRC = (
    ROOT /
    "generated/fsc147_instance_reasoning"
)

OUT = (
    ROOT /
    "generated/fsc147_presence_v4"
)

SEED = 20261014


AMBIGUOUS = {
    frozenset(("bird", "seagull")),
    frozenset(("bird", "flamingo")),
    frozenset(("oyster", "oyster shell")),
    frozenset(("donut", "donut holder")),
    frozenset(("flower", "flower pot")),
}


def norm(x):
    return " ".join(
        str(x)
        .strip()
        .lower()
        .split()
    )


def clean_pair(a, b):

    a = norm(a)
    b = norm(b)

    if a == b:
        return False

    if a in b or b in a:
        return False

    if frozenset((a, b)) in AMBIGUOUS:
        return False

    return True


def build_text_space(
    classes,
    device,
):

    model_name = "ViT-B-32"

    model, _, _ = (
        open_clip
        .create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            model_name
        )
    )

    prompts = [
        f"a photo of {x}"
        for x in classes
    ]

    with torch.no_grad():

        tokens = tokenizer(
            prompts
        ).to(device)

        feat = model.encode_text(
            tokens
        )

        feat = (
            feat
            /
            feat.norm(
                dim=-1,
                keepdim=True,
            )
        )

        sim = (
            feat
            @
            feat.T
        )

    return (
        sim.cpu().numpy()
    )


def build_split(
    split,
    device,
):

    src = (
        SRC /
        f"{split}.csv"
    )

    df = pd.read_csv(src)

    required = {
        "file_name",
        "query",
        "gt_count",
        "num_exemplars",
        "image_path",
    }

    missing = (
        required -
        set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"{split}: missing "
            f"{sorted(missing)}"
        )

    if df["file_name"].duplicated().any():
        raise RuntimeError(
            f"{split}: duplicate image"
        )

    df["query_norm"] = (
        df["query"]
        .map(norm)
    )

    classes = sorted(
        df[
            "query_norm"
        ]
        .unique()
        .tolist()
    )

    print()
    print("=" * 100)
    print(split.upper())
    print("=" * 100)

    print(
        "Images :",
        len(df),
    )

    print(
        "Classes:",
        len(classes),
    )

    sim = build_text_space(
        classes,
        device,
    )

    class_to_idx = {
        x: i
        for i, x
        in enumerate(classes)
    }

    mapping = {}

    # ========================================================
    # CLASS-LEVEL NEGATIVE MAP
    # ========================================================

    for source in classes:

        i = (
            class_to_idx[
                source
            ]
        )

        candidates = []

        for j, query in enumerate(
            classes
        ):

            if not clean_pair(
                source,
                query,
            ):
                continue

            candidates.append({
                "query":
                    query,

                "similarity":
                    float(
                        sim[i, j]
                    ),
            })

        if len(candidates) < 2:
            raise RuntimeError(
                f"{source}: "
                "not enough negatives"
            )

        # Most semantically similar clean class.
        hard = sorted(
            candidates,
            key=lambda x:
                (
                    -x[
                        "similarity"
                    ],
                    x["query"],
                ),
        )[0]

        # Most semantically distant clean class.
        easy = sorted(
            candidates,
            key=lambda x:
                (
                    x[
                        "similarity"
                    ],
                    x["query"],
                ),
        )[0]

        if (
            hard["query"]
            ==
            easy["query"]
        ):
            raise RuntimeError(
                f"{source}: "
                "hard/easy collision"
            )

        mapping[
            source
        ] = {
            "hard":
                hard,
            "easy":
                easy,
        }

    # ========================================================
    # BUILD IMAGE–QUERY PAIRS
    # ========================================================

    rows = []

    pair_id = 0

    for source_index, row in (
        df.reset_index(
            drop=True
        ).iterrows()
    ):

        file_name = str(
            row["file_name"]
        )

        source = str(
            row[
                "query_norm"
            ]
        )

        # ----------------------------------------------------
        # POSITIVE
        # ----------------------------------------------------

        rows.append({
            "pair_id":
                (
                    f"{split.upper()}_POS_"
                    f"{pair_id:06d}"
                ),

            "split":
                split,

            "source_index":
                int(
                    source_index
                ),

            "file_name":
                file_name,

            "image_path":
                str(
                    row[
                        "image_path"
                    ]
                ),

            "source_class":
                source,

            "query":
                source,

            "pair_type":
                "POSITIVE",

            "presence_label":
                1,

            "count_target":
                int(
                    row[
                        "gt_count"
                    ]
                ),

            "verification_status":
                "FSC147_VERIFIED_PRESENT",

            "semantic_similarity":
                1.0,

            "native_num_exemplars":
                int(
                    row[
                        "num_exemplars"
                    ]
                ),
        })

        pair_id += 1

        # ----------------------------------------------------
        # HARD / EASY PROXY NEGATIVES
        # ----------------------------------------------------

        for kind in [
            "hard",
            "easy",
        ]:

            item = (
                mapping[
                    source
                ][
                    kind
                ]
            )

            rows.append({
                "pair_id":
                    (
                        f"{split.upper()}_"
                        f"{kind.upper()}_"
                        f"{pair_id:06d}"
                    ),

                "split":
                    split,

                "source_index":
                    int(
                        source_index
                    ),

                "file_name":
                    file_name,

                "image_path":
                    str(
                        row[
                            "image_path"
                        ]
                    ),

                "source_class":
                    source,

                "query":
                    item[
                        "query"
                    ],

                "pair_type":
                    (
                        f"PROXY_{kind.upper()}_ABSENT"
                    ),

                "presence_label":
                    0,

                "count_target":
                    0,

                "verification_status":
                    "PROXY_ABSENT_UNVERIFIED",

                "semantic_similarity":
                    float(
                        item[
                            "similarity"
                        ]
                    ),

                # Metadata only.
                # Presence verifier must not
                # use this as a feature.
                "native_num_exemplars":
                    0,
            })

            pair_id += 1

    out = pd.DataFrame(
        rows
    )

    # ========================================================
    # CONTRACT
    # ========================================================

    expected = (
        len(df) * 3
    )

    assert (
        len(out)
        ==
        expected
    )

    assert (
        out.groupby(
            "file_name"
        )
        .size()
        .eq(3)
        .all()
    )

    assert (
        (
            out[
                "pair_type"
            ]
            ==
            "POSITIVE"
        ).sum()
        ==
        len(df)
    )

    assert (
        (
            out[
                "presence_label"
            ]
            ==
            0
        ).sum()
        ==
        len(df) * 2
    )

    pos = out[
        out[
            "presence_label"
        ]
        ==
        1
    ]

    neg = out[
        out[
            "presence_label"
        ]
        ==
        0
    ]

    assert (
        pos[
            "count_target"
        ]
        >
        0
    ).all()

    assert (
        neg[
            "count_target"
        ]
        ==
        0
    ).all()

    assert not (
        neg[
            "source_class"
        ]
        ==
        neg[
            "query"
        ]
    ).any()

    # ========================================================
    # SAVE
    # ========================================================

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pair_path = (
        OUT /
        f"{split}_pairs.csv"
    )

    map_path = (
        OUT /
        f"{split}_negative_map.json"
    )

    summary_path = (
        OUT /
        f"{split}_summary.json"
    )

    out.to_csv(
        pair_path,
        index=False,
    )

    map_path.write_text(
        json.dumps(
            mapping,
            indent=2,
        )
    )

    summary = {
        "split":
            split,

        "images":
            int(
                len(df)
            ),

        "classes":
            int(
                len(classes)
            ),

        "pairs":
            int(
                len(out)
            ),

        "positive":
            int(
                (
                    out[
                        "pair_type"
                    ]
                    ==
                    "POSITIVE"
                ).sum()
            ),

        "proxy_hard_absent":
            int(
                (
                    out[
                        "pair_type"
                    ]
                    ==
                    "PROXY_HARD_ABSENT"
                ).sum()
            ),

        "proxy_easy_absent":
            int(
                (
                    out[
                        "pair_type"
                    ]
                    ==
                    "PROXY_EASY_ABSENT"
                ).sum()
            ),

        "negative_label_status":
            "PROXY_ABSENT_UNVERIFIED",

        "official_test_used":
            False,
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    return (
        set(classes),
        out,
    )


def main():

    np.random.seed(
        SEED
    )

    torch.manual_seed(
        SEED
    )

    device = (
        "cuda"
        if
        torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device,
    )

    train_classes, train = (
        build_split(
            "train",
            device,
        )
    )

    val_classes, val = (
        build_split(
            "val",
            device,
        )
    )

    overlap = (
        train_classes
        &
        val_classes
    )

    print()
    print("=" * 100)
    print("CLASS-DISJOINT AUDIT")
    print("=" * 100)

    print(
        "TRAIN classes:",
        len(
            train_classes
        ),
    )

    print(
        "VAL classes  :",
        len(
            val_classes
        ),
    )

    print(
        "Overlap      :",
        len(overlap),
    )

    if overlap:
        raise RuntimeError(
            "TRAIN/VAL class leakage: "
            f"{sorted(overlap)}"
        )

    print(
        "CLASS-DISJOINT: PASS"
    )

    global_summary = {
        "dataset":
            "FSC147-Presence-v4-development",

        "train_pairs":
            int(
                len(train)
            ),

        "val_pairs":
            int(
                len(val)
            ),

        "train_val_class_overlap":
            0,

        "test_used":
            False,

        "important_note":
            (
                "Negative TRAIN/VAL labels "
                "are proxy absence labels, "
                "not human-verified absence."
            ),
    }

    (
        OUT /
        "development_summary.json"
    ).write_text(
        json.dumps(
            global_summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
