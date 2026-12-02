#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

import argparse
import hashlib
import json
import os
import time
import urllib.request

import pandas as pd


ROOT = Path.cwd()

PAIR_ROOT = (
    ROOT
    / "generated/joint_semantic_counting_v1"
)

IMAGE_ROOT = (
    ROOT
    / "data/lvis_v1/images/semantic_v1"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            x = f.read(
                1024 * 1024
            )

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def valid_jpeg(path):

    path = Path(path)

    if not path.exists():
        return False

    if path.stat().st_size < 1024:
        return False

    try:

        with open(
            path,
            "rb",
        ) as f:

            head = f.read(2)

            f.seek(
                -2,
                os.SEEK_END,
            )

            tail = f.read(2)

        return (
            head
            ==
            b"\xff\xd8"
            and
            tail
            ==
            b"\xff\xd9"
        )

    except Exception:
        return False


def normalize_url(url):

    # IMPORTANT:
    # Keep the URL exactly as provided by LVIS.
    #
    # On this server HTTPS access to
    # images.cocodataset.org produces a certificate
    # hostname mismatch, while LVIS commonly stores
    # the official COCO URL using http://.
    #
    # Do NOT silently upgrade HTTP -> HTTPS.
    return str(
        url
    ).strip()


def download_one(
    row,
    out_dir,
    retries,
    timeout,
):

    image_id = int(
        row["image_id"]
    )

    file_name = str(
        row["file_name"]
    )

    url = normalize_url(
        row["coco_url"]
    )

    dest = (
        out_dir
        /
        file_name
    )

    part = Path(
        str(dest)
        +
        ".part"
    )

    if valid_jpeg(
        dest
    ):

        return {
            "image_id":
                image_id,

            "file_name":
                file_name,

            "status":
                "skipped_valid",

            "error":
                "",
        }

    if dest.exists():
        dest.unlink()

    if part.exists():
        part.unlink()

    last_error = ""

    for attempt in range(
        1,
        retries + 1,
    ):

        try:

            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent":
                        "Mozilla/5.0 "
                        "JointSemanticCounting/1.0"
                },
            )

            with urllib.request.urlopen(
                req,
                timeout=timeout,
            ) as response:

                with open(
                    part,
                    "wb",
                ) as f:

                    while True:

                        chunk = response.read(
                            1024 * 1024
                        )

                        if not chunk:
                            break

                        f.write(
                            chunk
                        )

            if not valid_jpeg(
                part
            ):

                raise RuntimeError(
                    "Downloaded file failed "
                    "JPEG integrity check."
                )

            os.replace(
                part,
                dest,
            )

            return {
                "image_id":
                    image_id,

                "file_name":
                    file_name,

                "status":
                    "downloaded",

                "error":
                    "",
            }

        except Exception as e:

            last_error = repr(
                e
            )

            if part.exists():
                part.unlink()

            if attempt < retries:

                time.sleep(
                    min(
                        2 ** attempt,
                        10,
                    )
                )

    return {
        "image_id":
            image_id,

        "file_name":
            file_name,

        "status":
            "failed",

        "error":
            last_error,
    }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--split",
        required=True,
        choices=[
            "train",
            "val",
        ],
    )

    ap.add_argument(
        "--workers",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--retries",
        type=int,
        default=4,
    )

    ap.add_argument(
        "--timeout",
        type=int,
        default=30,
    )

    ap.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = ap.parse_args()

    csv_path = (
        PAIR_ROOT
        /
        f"lvis_{args.split}_selected_images_v1.csv"
    )

    df = pd.read_csv(
        csv_path
    )

    if args.limit is not None:

        df = (
            df.head(
                args.limit
            )
            .copy()
        )

    if (
        df["image_id"].nunique()
        !=
        len(df)
    ):

        raise RuntimeError(
            "Duplicate image_id."
        )

    out_dir = (
        IMAGE_ROOT
        /
        args.split
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "JOINT SEMANTIC IMAGE DOWNLOADER V1"
    )
    print("=" * 100)

    print(
        "Split:",
        args.split,
    )

    print(
        "Images:",
        len(df),
    )

    print(
        "Workers:",
        args.workers,
    )

    print(
        "Output:",
        out_dir,
    )

    rows = (
        df.to_dict(
            orient="records"
        )
    )

    results = []

    with ThreadPoolExecutor(
        max_workers=
            args.workers
    ) as ex:

        futures = {
            ex.submit(
                download_one,
                row,
                out_dir,
                args.retries,
                args.timeout,
            ):
            row
            for row in rows
        }

        for i, future in enumerate(
            as_completed(
                futures
            ),
            start=1,
        ):

            r = future.result()

            results.append(
                r
            )

            if (
                i % 250 == 0
                or
                i == len(rows)
            ):

                counts = (
                    pd.DataFrame(
                        results
                    )[
                        "status"
                    ]
                    .value_counts()
                    .to_dict()
                )

                print(
                    f"[{i}/{len(rows)}] "
                    f"{counts}"
                )

    result_df = pd.DataFrame(
        results
    )

    failed = result_df[
        result_df[
            "status"
        ]
        ==
        "failed"
    ]

    report_dir = (
        ROOT
        / "outputs/"
          "joint_semantic_counting_v1/"
          "downloads"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        "_smoke"
        if args.limit is not None
        else ""
    )

    result_path = (
        report_dir
        /
        f"{args.split}"
        f"_download_report_v1"
        f"{suffix}.csv"
    )

    result_df.to_csv(
        result_path,
        index=False,
    )

    manifest = {
        "split":
            args.split,

        "requested_images":
            len(df),

        "downloaded":
            int(
                (
                    result_df[
                        "status"
                    ]
                    ==
                    "downloaded"
                ).sum()
            ),

        "skipped_valid":
            int(
                (
                    result_df[
                        "status"
                    ]
                    ==
                    "skipped_valid"
                ).sum()
            ),

        "failed":
            len(failed),

        "source_csv":
            str(
                csv_path
            ),

        "source_csv_sha256":
            sha256_file(
                csv_path
            ),

        "output_directory":
            str(
                out_dir
            ),
    }

    manifest_path = (
        report_dir
        /
        f"{args.split}"
        f"_download_manifest_v1"
        f"{suffix}.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        +
        "\n"
    )

    print()
    print("=" * 100)
    print("DOWNLOAD SUMMARY")
    print("=" * 100)

    for k, v in (
        manifest.items()
    ):

        print(
            f"{k}: {v}"
        )

    if len(failed):

        print()
        print("FAILED EXAMPLES:")

        print(
            failed.head(
                20
            ).to_string(
                index=False
            )
        )

        print()
        print(
            "Re-running the same command "
            "will skip valid files and retry failures."
        )

    else:

        print()
        print(
            "ALL REQUESTED IMAGES VALID."
        )


if __name__ == "__main__":
    main()
