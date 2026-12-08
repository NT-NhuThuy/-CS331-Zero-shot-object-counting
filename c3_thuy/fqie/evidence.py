"""FQIE V1 fixed evidence budget and original MUCCA prompts."""
from . import policy as core
from .runtime import image_ref
BUDGET = 2
PAIR_BUDGET = 4
def strict_yes(z):
    if z['tokens']>=z['limit']:return 'UNKNOWN'
    s=z['raw'];s=s.split('</think>')[-1].strip().lower()
    return s.upper() if s in ('yes','no') else 'UNKNOWN'


def plan_candidates(cs):
    selection = core.select(cs, BUDGET, PAIR_BUDGET)

    native = [
        c["id"] for c in cs
        if c["role"] == "baseline"
    ]

    rescue = [
        c["id"] for c in cs
        if c["role"] == "rescue"
    ]

    selected = set(selection["selected"])

    unary = sorted(
        set(native) | (selected & set(rescue))
    )

    pairs = selection["pairs"]

    encode = sorted(
        set(unary) | {
            k for pair in pairs for k in pair
        }
    )

    return {
        "native": native,
        "rescue": rescue,
        "unary": unary,
        "pairs": pairs,
        "encode": encode
    }



def verify(model, image_path, query, p, tokens):
    core.require(set(tokens)==set(p["encode"]), "ENCODE_COVERAGE_CHANGED")
    ref = image_ref(image_path)
    category = query

    unary = {}
    pair_records = {}
    cache = {}

    calls_before = model.calls

    def generate(prompt, n):
        k = (prompt, n)

        if k not in cache:
            cache[k] = model.gen(ref, prompt, n)

        return cache[k]

    for cid in p["unary"]:
        t = tokens[cid]

        a = generate(
            f"Does region {t} depict an instance of "
            f"'{category}'? Answer only yes, no, or uncertain.",
            8
        )

        b = generate(
            f"Does region {t} depict exactly one complete, "
            f"countable instance of '{category}', rather than "
            "only a part, texture, background, or multiple "
            "objects? Answer only yes, no, or uncertain.",
            8
        )

        state = core.dual(
            strict_yes(a),
            strict_yes(b)
        )

        unary[cid] = {
            "state": state,
            "semantic": a,
            "whole": b
        }

    for a, b in p["pairs"]:
        prompt = (
            f"For category {category!r}, do regions "
            f"{tokens[a]} and {tokens[b]} represent the "
            "same specific physical instance? "
            "Assess identity, not just same category."
        )

        val = model.judge(
            ref,
            prompt,
            ("SAME", "DIFFERENT", "UNRESOLVED"),
            {
                "SAME": "the same physical object",
                "DIFFERENT":
                    "two distinct physical objects "
                    "of the requested category",
                "UNRESOLVED":
                    "insufficient evidence or one region "
                    "not a target"
            }
        )

        k = "\x1f".join(sorted((a, b)))
        pair_records[k] = val

    data = {
        "unary": unary,
        "pairs": pair_records,
        "calls": model.calls - calls_before
    }


    return data
