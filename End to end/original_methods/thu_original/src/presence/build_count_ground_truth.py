import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PAIR_CSV = Path(
    "generated/presence/val_pairs_v5_countgd_errors.csv"
)

FSC_ANNOTATION = Path(
    "data/fscd147/FSC147_384_V2/annotations/"
    "annotation_FSC147_384.json"
)

OUTPUT_CSV = Path(
    "generated/presence/pecv_count_ground_truth.csv"
)

OUTPUT_JSON = Path(
    "generated/presence/pecv_count_ground_truth.json"
)


# ============================================================
# LOAD FSC147
# ============================================================

def load_fsc_annotations():

    print("=" * 60)
    print("LOADING FSC147 ANNOTATIONS")
    print("=" * 60)

    with open(FSC_ANNOTATION, "r") as f:
        fsc = json.load(f)

    print("FSC images:", len(fsc))

    return fsc


# ============================================================
# COUNT GT
# ============================================================

def get_image_count(fsc, file_name):

    if file_name not in fsc:
        raise KeyError(
            f"Image not found in FSC147 annotation: {file_name}"
        )

    entry = fsc[file_name]

    if "points" not in entry:
        raise KeyError(
            f"'points' missing for {file_name}"
        )

    points = entry["points"]

    if not isinstance(points, list):
        raise TypeError(
            f"points is not a list for {file_name}"
        )

    return len(points)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("BUILD PECV COUNT GROUND TRUTH")
    print("=" * 60)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not PAIR_CSV.exists():
        raise FileNotFoundError(
            f"Missing pair CSV: {PAIR_CSV}"
        )

    if not FSC_ANNOTATION.exists():
        raise FileNotFoundError(
            f"Missing FSC annotation: {FSC_ANNOTATION}"
        )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = pd.read_csv(PAIR_CSV)

    print("Pair CSV rows:", len(df))
    print("Columns:", list(df.columns))

    required_columns = [
        "file_name",
        "scene_class",
        "target",
        "gt_presence",
        "pair_type",
    ]

    for col in required_columns:
        if col not in df.columns:
            raise KeyError(
                f"Missing required column: {col}"
            )

    fsc = load_fsc_annotations()

    # --------------------------------------------------------
    # Only the two PECV pair types
    # --------------------------------------------------------

    allowed_types = {
        "positive_countgd_error",
        "countgd_error_hard_negative",
    }

    df = df[
        df["pair_type"].isin(allowed_types)
    ].copy()

    print(
        "PECV rows after filtering:",
        len(df)
    )

    # --------------------------------------------------------
    # Check expected 77 / 77
    # --------------------------------------------------------

    positive_df = df[
        df["pair_type"]
        == "positive_countgd_error"
    ]

    negative_df = df[
        df["pair_type"]
        == "countgd_error_hard_negative"
    ]

    print(
        "Positive rows:",
        len(positive_df)
    )

    print(
        "Negative rows:",
        len(negative_df)
    )

    if len(positive_df) != 77:
        raise AssertionError(
            f"Expected 77 positive rows, "
            f"got {len(positive_df)}"
        )

    if len(negative_df) != 77:
        raise AssertionError(
            f"Expected 77 negative rows, "
            f"got {len(negative_df)}"
        )

    if len(df) != 154:
        raise AssertionError(
            f"Expected 154 rows, got {len(df)}"
        )

    # --------------------------------------------------------
    # Build ground truth
    # --------------------------------------------------------

    output_rows = []

    for idx, row in df.reset_index(drop=True).iterrows():

        file_name = str(row["file_name"])
        scene_class = str(row["scene_class"])
        query = str(row["target"])
        pair_type = str(row["pair_type"])

        # ----------------------------------------------------
        # Positive
        # ----------------------------------------------------

        if pair_type == "positive_countgd_error":

            # Positive query MUST correspond to the
            # actual counted object class.
            if query != scene_class:

                raise AssertionError(
                    "\nPositive query mismatch!\n"
                    f"file       : {file_name}\n"
                    f"scene_class: {scene_class}\n"
                    f"query      : {query}\n"
                    f"pair_type  : {pair_type}\n"
                )

            gt_presence = 1

            # FSC147 points represent the true instances
            # of the counted object in the image.
            gt_count = get_image_count(
                fsc,
                file_name
            )

        # ----------------------------------------------------
        # Negative
        # ----------------------------------------------------

        elif pair_type == "countgd_error_hard_negative":

            gt_presence = 0

            # Query object is absent by construction.
            gt_count = 0

        else:

            raise RuntimeError(
                f"Unexpected pair type: {pair_type}"
            )

        output_rows.append(
            {
                "sample_id": idx + 1,
                "file_name": file_name,
                "scene_class": scene_class,
                "query": query,
                "pair_type": pair_type,
                "gt_presence": gt_presence,
                "gt_count": gt_count,
            }
        )

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    out_df = pd.DataFrame(output_rows)

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("GROUND TRUTH VALIDATION")
    print("=" * 60)

    print(
        "Total samples:",
        len(out_df)
    )

    print(
        "Positive:",
        int((out_df["gt_presence"] == 1).sum())
    )

    print(
        "Negative:",
        int((out_df["gt_presence"] == 0).sum())
    )

    if len(out_df) != 154:
        raise AssertionError(
            f"Expected 154 samples, "
            f"got {len(out_df)}"
        )

    if (
        (out_df["gt_presence"] == 1).sum()
        != 77
    ):
        raise AssertionError(
            "Positive count != 77"
        )

    if (
        (out_df["gt_presence"] == 0).sum()
        != 77
    ):
        raise AssertionError(
            "Negative count != 77"
        )

    # Positive counts must be > 0
    positive_counts = out_df[
        out_df["gt_presence"] == 1
    ]["gt_count"]

    if (positive_counts <= 0).any():

        bad = out_df[
            (out_df["gt_presence"] == 1)
            & (out_df["gt_count"] <= 0)
        ]

        print(bad)

        raise AssertionError(
            "Positive sample has gt_count <= 0"
        )

    # Negative counts MUST be 0
    negative_counts = out_df[
        out_df["gt_presence"] == 0
    ]["gt_count"]

    if (negative_counts != 0).any():

        raise AssertionError(
            "Negative samples must have gt_count = 0"
        )

    # --------------------------------------------------------
    # Print first positive
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("FIRST POSITIVE")
    print("=" * 60)

    first_positive = out_df[
        out_df["gt_presence"] == 1
    ].iloc[0]

    print(
        first_positive.to_dict()
    )

    # --------------------------------------------------------
    # Specifically inspect 5664.jpg
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("CHECK 5664.jpg")
    print("=" * 60)

    rows_5664 = out_df[
        out_df["file_name"] == "5664.jpg"
    ]

    print(
        rows_5664.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    out_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    records = out_df.to_dict(
        orient="records"
    )

    with open(
        OUTPUT_JSON,
        "w"
    ) as f:

        json.dump(
            records,
            f,
            indent=2
        )

    print()
    print("=" * 60)
    print("SAVED")
    print("=" * 60)

    print(
        "CSV :",
        OUTPUT_CSV
    )

    print(
        "JSON:",
        OUTPUT_JSON
    )

    print()
    print("GT count statistics:")
    print(
        out_df[
            out_df["gt_presence"] == 1
        ]["gt_count"].describe()
    )


if __name__ == "__main__":
    main()
