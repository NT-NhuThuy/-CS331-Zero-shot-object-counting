#!/usr/bin/env python3
import argparse
from pathlib import Path
import math
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

def parse_ids(text):
    if not text:
        return None
    out = set()
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        if not x.endswith(".jpg"):
            x += ".jpg"
        out.add(x)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="per_detection_localization.csv from the fixed audit")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--out", default="outputs/pecv_countgd_baseline/localization_77/unmatched_review")
    ap.add_argument("--ids", default="6939,736,4738,7223,6926,7314,4168,914")
    ap.add_argument("--padding", type=float, default=0.50,
                    help="Context padding relative to bbox width/height")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--thumb_w", type=int, default=260)
    ap.add_argument("--thumb_h", type=int, default=210)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    selected = parse_ids(args.ids)

    required = {"file_name", "status", "score", "x0", "y0", "x1", "y1"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    sub = df[df["status"].eq("UNMATCHED")].copy()
    if selected is not None:
        sub = sub[sub["file_name"].astype(str).isin(selected)].copy()

    out_root = Path(args.out)
    crop_root = out_root / "crops"
    sheet_root = out_root / "sheets"
    crop_root.mkdir(parents=True, exist_ok=True)
    sheet_root.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()
    cards = []

    for _, r in sub.sort_values(["file_name", "score"], ascending=[True, False]).iterrows():
        fn = str(r["file_name"])
        img_path = Path(args.image_root) / fn
        if not img_path.exists():
            print("Missing image:", img_path)
            continue

        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = map(float, [r.x0, r.y0, r.x1, r.y1])

        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        px = bw * args.padding
        py = bh * args.padding

        cx0 = max(0, int(math.floor(x0 - px)))
        cy0 = max(0, int(math.floor(y0 - py)))
        cx1 = min(W, int(math.ceil(x1 + px)))
        cy1 = min(H, int(math.ceil(y1 + py)))

        crop = im.crop((cx0, cy0, cx1, cy1))
        draw = ImageDraw.Draw(crop)
        bx0, by0 = x0 - cx0, y0 - cy0
        bx1, by1 = x1 - cx0, y1 - cy0
        draw.rectangle((bx0, by0, bx1, by1), outline="red", width=3)

        query = str(r.get("query", ""))
        pred_index = int(r.get("pred_index", -1))
        score = float(r["score"])
        title = f"{fn} | {query} | idx={pred_index} | score={score:.3f}"

        # Build fixed-size review card.
        crop.thumbnail((args.thumb_w, args.thumb_h - 28))
        card = Image.new("RGB", (args.thumb_w, args.thumb_h), "white")
        card.paste(crop, ((args.thumb_w - crop.width)//2, 28))
        d = ImageDraw.Draw(card)
        d.text((4, 4), title[:58], fill="black", font=font)

        safe_fn = Path(fn).stem
        crop_path = crop_root / f"{safe_fn}__idx{pred_index}__{score:.3f}.png"
        card.save(crop_path)
        cards.append((fn, card))

    if not cards:
        print("No UNMATCHED crops found.")
        return

    # Make one or more contact sheets.
    cols = max(1, args.cols)
    per_sheet = cols * 5
    for sheet_idx in range(0, len(cards), per_sheet):
        batch = cards[sheet_idx:sheet_idx + per_sheet]
        rows = math.ceil(len(batch) / cols)
        sheet = Image.new("RGB", (cols * args.thumb_w, rows * args.thumb_h), "white")
        for j, (_, card) in enumerate(batch):
            x = (j % cols) * args.thumb_w
            y = (j // cols) * args.thumb_h
            sheet.paste(card, (x, y))
        out_path = sheet_root / f"unmatched_review_{sheet_idx//per_sheet:02d}.jpg"
        sheet.save(out_path, quality=92)

    print(f"UNMATCHED candidates exported: {len(cards)}")
    print("Crops :", crop_root)
    print("Sheets:", sheet_root)

if __name__ == "__main__":
    main()
