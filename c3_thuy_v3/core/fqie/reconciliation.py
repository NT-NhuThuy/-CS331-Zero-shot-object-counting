"""FQIE V1 complete-link; only the public return schema differs from F3."""
from itertools import combinations
STATES = {"TARGET", "NON_TARGET", "UNRESOLVED"}
RELATIONS = {"SAME", "DIFFERENT", "UNRESOLVED"}
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def key(a, b):
    return tuple(sorted((a, b)))

def priority(c):
    return (
        c["role"] != "baseline",
        -float(c["confidence"]),
        c["id"]
    )

def infer(candidates, unary, relations):
    cs = {c["id"]: c for c in candidates}

    require(
        len(cs) == len(candidates),
        "DUPLICATE_CANDIDATE_ID"
    )

    require(
        set(unary) <= set(cs),
        "UNKNOWN_UNARY_ENDPOINT"
    )

    require(
        set(unary.values()) <= STATES,
        "INVALID_UNARY_STATE"
    )

    require(
        set(relations.values()) <= RELATIONS,
        "INVALID_PAIR_STATE"
    )

    for a, b in relations:
        require(
            a != b and a in cs and b in cs,
            "INVALID_PAIR_ENDPOINT"
        )

    native = [
        c for c in candidates
        if c["role"] == "baseline"
    ]

    rescue = [
        c for c in candidates
        if c["role"] == "rescue"
    ]

    require(
        len(native) + len(rescue) == len(candidates),
        "UNKNOWN_CANDIDATE_ROLE"
    )

    # Native UNKNOWN is preserved.
    retained = [
        c for c in native
        if unary.get(c["id"]) != "NON_TARGET"
    ]

    # Rescue requires explicit positive evidence.
    recovered = [
        c for c in rescue
        if unary.get(c["id"]) == "TARGET"
    ]

    admitted = retained + recovered

    # Complete-link: no transitive SAME propagation.
    groups = []

    for c in sorted(admitted, key=priority):
        cid = c["id"]

        compatible = [
            group
            for group in groups
            if all(
                relations.get(key(cid, x["id"]))
                == "SAME"
                for x in group
            )
        ]

        if len(compatible) == 1:
            compatible[0].append(c)
        else:
            # No forced choice between ambiguous groups.
            groups.append([c])

    final = [
        min(group, key=priority)
        for group in groups
    ]

    # Never merge without explicit SAME evidence.
    for group in groups:
        for a, b in combinations(group, 2):
            require(
                relations.get(key(a["id"], b["id"]))
                == "SAME",
                "UNSUPPORTED_MERGE"
            )

    trace = {
        "rejected_native": [
            c["id"] for c in native
            if unary.get(c["id"]) == "NON_TARGET"
        ],
        "unresolved_native": [
            c["id"] for c in native
            if unary.get(c["id"], "UNRESOLVED")
            == "UNRESOLVED"
        ],
        "admitted_rescue": [
            c["id"] for c in recovered
        ],
        "withheld_rescue": [
            c["id"] for c in rescue
            if unary.get(c["id"]) != "TARGET"
        ],
        "identity_groups": [
            [c["id"] for c in group]
            for group in groups
        ],
        "representatives": [
            c["id"] for c in final
        ]
    }

    return {
        "instances": final,
        "count": len(final),
        "trace": trace
    }

def decode_pairs(judge, planned):
    expected = {key(a, b) for a, b in planned}

    require(
        len(expected) == len(planned),
        "DUPLICATE_PLANNED_PAIR"
    )

    observed = judge["pairs"]

    require(
        isinstance(observed, dict),
        "INVALID_PAIR_CONTAINER"
    )

    result = {}

    for encoded, record in observed.items():
        parts = encoded.split("\x1f")

        require(
            len(parts) == 2,
            "INVALID_PAIR_KEY " + repr(encoded)
        )

        a, b = parts
        k = key(a, b)

        require(a != b, "SELF_PAIR")
        require(k in expected, "UNPLANNED_PAIR")
        require(k not in result, "DUPLICATE_PAIR")

        state = record["state"]

        require(
            state in RELATIONS,
            "INVALID_PAIR_STATE"
        )

        result[k] = state

    require(
        set(result) == expected,
        "PAIR_COVERAGE_MISMATCH"
    )

    return result
