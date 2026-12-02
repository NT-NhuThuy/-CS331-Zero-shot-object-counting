import json
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--json", required=True)
parser.add_argument("--query", required=True)
parser.add_argument("--limit", type=int, default=10)
args = parser.parse_args()


with open(args.json) as f:
    data = json.load(f)


q = args.query.lower()

found = 0

for img in data.get("images", []):
    text = str(img).lower()

    if q in text:
        print(img)
        found += 1

        if found >= args.limit:
            break

print("found:", found)
