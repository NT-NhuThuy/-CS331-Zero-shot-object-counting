import json
import os
import pandas as pd
import numpy as np


META = "generated/presence/pecv_count_ground_truth.csv"

OFFICIAL = (
    "outputs/pecv_countgd_baseline/"
    "official_no_crop/detections.json"
)

CUSTOM = (
    "outputs/pecv_countgd_baseline/"
    "exemplar_77_results.csv"
)

OUT = (
    "outputs/pecv_countgd_baseline/"
    "official_vs_pecv_77.csv"
)


def norm_file(x):
    """
    Normalize filename.

    Example:
        5664.jpg
        ./images/5664.jpg
        /some/path/5664.jpg
    -> 5664.jpg
    """
    return os.path.basename(str(x).strip())


print("=" * 80)
print("OFFICIAL COUNTGD++ vs PECV - SAME 77 POSITIVE IMAGES")
print("=" * 80)


# ============================================================
# 1. LOAD PECV GT
# ============================================================

df = pd.read_csv(META)

pos = df[
    df["gt_presence"] == 1
].copy()

pos["file_key"] = pos["file_name"].map(norm_file)

print()
print("PECV positive samples :", len(pos))
print("Unique images         :", pos["file_key"].nunique())


# ============================================================
# 2. LOAD OFFICIAL DETECTIONS
# ============================================================

with open(OFFICIAL, "r") as f:
    official = json.load(f)

images = official["images"]
annotations = official["annotations"]

print()
print("Official images        :", len(images))
print("Official detections    :", len(annotations))


# ============================================================
# 3. INSPECT OFFICIAL IMAGE FORMAT
# ============================================================

print()
print("=" * 80)
print("OFFICIAL IMAGE FILENAME FORMAT")
print("=" * 80)

for x in images[:5]:
    print(
        "image_id =",
        x.get("id"),
        "| file_name =",
        repr(x.get("file_name"))
    )


# image_id -> normalized filename
image_id_to_file = {}

for x in images:

    image_id = int(x["id"])

    file_name = norm_file(
        x["file_name"]
    )

    image_id_to_file[image_id] = file_name


# ============================================================
# 4. COUNT OFFICIAL DETECTIONS PER IMAGE
# ============================================================

official_counts = {}

for ann in annotations:

    image_id = int(
        ann["image_id"]
    )

    file_name = image_id_to_file.get(
        image_id
    )

    if file_name is None:
        continue

    official_counts[file_name] = (
        official_counts.get(
            file_name,
            0
        ) + 1
    )


# ============================================================
# 5. CHECK INTERSECTION
# ============================================================

pecv_files = set(
    pos["file_key"]
)

official_files = set(
    image_id_to_file.values()
)

intersection = (
    pecv_files &
    official_files
)

missing_official = (
    pecv_files -
    official_files
)

print()
print("=" * 80)
print("FILENAME MATCH CHECK")
print("=" * 80)

print(
    "PECV filenames       :",
    len(pecv_files)
)

print(
    "Official filenames   :",
    len(official_files)
)

print(
    "Matched filenames    :",
    len(intersection)
)

print(
    "Missing from official:",
    len(missing_official)
)


if missing_official:

    print()
    print("First missing PECV filenames:")

    for x in sorted(
        missing_official
    )[:20]:

        print(
            " ",
            repr(x)
        )


# ============================================================
# 6. BUILD COMPARISON
# ============================================================

rows = []

for _, row in pos.iterrows():

    file_name = str(
        row["file_name"]
    )

    file_key = norm_file(
        file_name
    )

    if file_key not in official_files:
        continue

    gt_count = int(
        row["gt_count"]
    )

    official_count = official_counts.get(
        file_key,
        0
    )

    rows.append({

        "file_name":
            file_name,

        "query":
            str(row["query"]),

        "gt_count":
            gt_count,

        "official_count":
            official_count,

        "official_error":
            official_count - gt_count,

        "official_abs_error":
            abs(
                official_count -
                gt_count
            ),
    })


result = pd.DataFrame(rows)


# ============================================================
# 7. STOP EARLY IF NOTHING MATCHED
# ============================================================

if result.empty:

    print()
    print("=" * 80)
    print("ERROR: NO MATCHED IMAGES")
    print("=" * 80)

    print()
    print("PECV example filenames:")

    for x in list(
        pos["file_key"]
    )[:10]:

        print(
            " ",
            repr(x)
        )

    print()
    print("Official example filenames:")

    for x in list(
        official_files
    )[:10]:

        print(
            " ",
            repr(x)
        )

    print()
    print(
        "Khong tiep tuc merge."
    )

    raise SystemExit(1)


print()
print(
    "Matched rows:",
    len(result)
)


# ============================================================
# 8. LOAD CUSTOM PECV RESULT
# ============================================================

if os.path.isfile(CUSTOM):

    custom = pd.read_csv(
        CUSTOM
    )

    print()
    print("=" * 80)
    print("CUSTOM PECV RESULT")
    print("=" * 80)

    print(
        "Columns:",
        list(custom.columns)
    )

    # Normalize filename.
    if "file_name" in custom.columns:

        custom["file_key"] = (
            custom["file_name"]
            .map(norm_file)
        )

    else:

        print(
            "WARNING: custom result "
            "does not contain file_name"
        )

        custom = None


    if custom is not None:

        # Find prediction column.
        pred_col = None

        for c in [
            "pred_count",
            "positive_text_exemplar_count",
            "positive_exemplar_only_count",
            "text_only_count",
        ]:

            if c in custom.columns:

                pred_col = c
                break


        if pred_col is not None:

            custom_small = custom[
                [
                    "file_key",
                    pred_col
                ]
            ].copy()

            custom_small = (
                custom_small
                .drop_duplicates(
                    "file_key"
                )
                .rename(
                    columns={
                        pred_col:
                            "custom_count"
                    }
                )
            )

            result = result.merge(
                custom_small,
                on="file_key",
                how="left"
            )

            result[
                "custom_error"
            ] = (
                result["custom_count"]
                -
                result["gt_count"]
            )

            result[
                "custom_abs_error"
            ] = (
                result["custom_error"]
                .abs()
            )

            print(
                "Custom prediction column:",
                pred_col
            )

            print(
                "Custom matched:",
                result["custom_count"]
                .notna()
                .sum()
            )

        else:

            print(
                "WARNING: no prediction column found."
            )


# ============================================================
# 9. METRICS
# ============================================================

def metrics(
    gt,
    pred
):

    gt = np.asarray(
        gt,
        dtype=float
    )

    pred = np.asarray(
        pred,
        dtype=float
    )

    valid = (
        ~np.isnan(gt) &
        ~np.isnan(pred)
    )

    gt = gt[valid]
    pred = pred[valid]

    err = pred - gt

    return {

        "N":
            len(err),

        "MAE":
            np.mean(
                np.abs(err)
            ),

        "RMSE":
            np.sqrt(
                np.mean(
                    err ** 2
                )
            ),

        "Exact":
            np.mean(
                err == 0
            ),

        "Within1":
            np.mean(
                np.abs(err) <= 1
            ),

        "Over":
            np.mean(
                err > 0
            ),

        "Under":
            np.mean(
                err < 0
            ),
    }


# ============================================================
# 10. OFFICIAL METRICS
# ============================================================

official_m = metrics(
    result["gt_count"],
    result["official_count"]
)

print()
print("=" * 80)
print("OFFICIAL COUNTGD++ ON SAME PECV 77 POSITIVE IMAGES")
print("=" * 80)

print(
    f"Samples             : {official_m['N']}"
)

print(
    f"MAE                 : {official_m['MAE']:.4f}"
)

print(
    f"RMSE                : {official_m['RMSE']:.4f}"
)

print(
    f"Exact accuracy      : {official_m['Exact']:.4f}"
)

print(
    f"Within-1 accuracy   : {official_m['Within1']:.4f}"
)

print(
    f"Over-count rate     : {official_m['Over']:.4f}"
)

print(
    f"Under-count rate    : {official_m['Under']:.4f}"
)


# ============================================================
# 11. CUSTOM METRICS
# ============================================================

if "custom_count" in result.columns:

    custom_m = metrics(
        result["gt_count"],
        result["custom_count"]
    )

    print()
    print("=" * 80)
    print("CUSTOM PECV + 3 FSC147 EXEMPLARS")
    print("=" * 80)

    print(
        f"Samples             : {custom_m['N']}"
    )

    print(
        f"MAE                 : {custom_m['MAE']:.4f}"
    )

    print(
        f"RMSE                : {custom_m['RMSE']:.4f}"
    )

    print(
        f"Exact accuracy      : {custom_m['Exact']:.4f}"
    )

    print(
        f"Within-1 accuracy   : {custom_m['Within1']:.4f}"
    )


# ============================================================
# 12. TOP OFFICIAL ERRORS
# ============================================================

print()
print("=" * 80)
print("TOP 20 OFFICIAL COUNTING ERRORS")
print("=" * 80)

cols = [
    "file_name",
    "query",
    "gt_count",
    "official_count",
    "official_error",
    "official_abs_error",
]

if "custom_count" in result.columns:

    cols += [
        "custom_count",
        "custom_error",
        "custom_abs_error",
    ]

print(
    result
    .sort_values(
        "official_abs_error",
        ascending=False
    )[cols]
    .head(20)
    .to_string(
        index=False
    )
)


# ============================================================
# 13. IMPORTANT CASES
# ============================================================

print()
print("=" * 80)
print("IMPORTANT CASES")
print("=" * 80)

for fn in [
    "5664.jpg",
    "4738.jpg",
    "6858.jpg",
    "6939.jpg",
    "736.jpg",
    "830.jpg",
]:

    x = result[
        result["file_name"].map(
            norm_file
        ) == fn
    ]

    if len(x):

        print()
        print(
            x.to_string(
                index=False
            )
        )


# ============================================================
# 14. SAVE
# ============================================================

result.to_csv(
    OUT,
    index=False
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)

print(
    "Compared images :",
    len(result)
)

print(
    "Saved           :",
    OUT
)
