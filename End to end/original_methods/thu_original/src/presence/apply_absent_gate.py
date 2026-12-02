import argparse
import json
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.scores)

    with open(args.config) as f:
        cfg = json.load(f)

    tau_absent = float(cfg["tau_absent"])

    df["gate_decision"] = df["presence_score"].apply(
        lambda s: "ABSENT" if float(s) < tau_absent else "PASS"
    )

    print("=" * 72)
    print("ABSENT GATE SUMMARY")
    print("=" * 72)
    print("tau_absent:", tau_absent)
    print(df["gate_decision"].value_counts(dropna=False).to_string())

    if "gt_presence" in df.columns:
        print()
        print(pd.crosstab(df["gt_presence"], df["gate_decision"], margins=True))

    df.to_csv(args.out, index=False)
    print()
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
