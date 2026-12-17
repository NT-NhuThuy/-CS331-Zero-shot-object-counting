"""FQIE RC2 candidate.

Asymmetric multi-view evidence for grounded counting.

No annotation, dataset-specific rule, learned threshold,
or dependency on intermediate research predictions.
"""

from support import reconcile, graph


def require(condition, message):
    if not condition:
        raise ValueError(message)


def infer(native, rescue, full, tiles):

    require(isinstance(full, dict), "Missing full view")
    require(isinstance(tiles, dict), "Missing tile view")

    native = list(native)
    rescue = list(rescue)

    native_by = {c["id"]: c for c in native}
    rescue_by = {c["id"]: c for c in rescue}

    require(len(native_by) == len(native), "Duplicate native")
    require(len(rescue_by) == len(rescue), "Duplicate rescue")

    require(
        not set(native_by) & set(rescue_by),
        "Overlapping candidate roles"
    )

    require(
        all(c["role"] == "baseline" for c in native),
        "Invalid native role"
    )

    require(
        all(c["role"] == "rescue" for c in rescue),
        "Invalid rescue role"
    )

    require(
        all(i.startswith(("first:", "tile:"))
            for i in rescue_by),
        "Unknown rescue provenance"
    )

    # Native suppression
    native_result = reconcile(
        native,
        [[c["id"]] for c in native],
        full,
        tiles
    )

    selected_native = native_result["instances"]

    # Recovery from complementary evidence
    rescue_ids = set(rescue_by)

    supported = set()

    for witnesses, source in (
        (full, "tile:"),
        (tiles, "first:")
    ):

        pool = {
            i: c["box"]
            for i, c in rescue_by.items()
            if i.startswith(source)
        }

        if not pool:
            continue

        independent = {
            i: b for i, b in witnesses.items()
            if i not in rescue_ids
        }

        adjacency = graph(pool, independent)

        supported.update(
            i
            for neighbors in adjacency.values()
            for i in neighbors
        )

    selected_rescue = [
        rescue_by[i]
        for i in sorted(rescue_ids - supported)
    ]

    instances = selected_native + selected_rescue

    require(
        len({c["id"] for c in instances}) == len(instances),
        "Duplicate final instance"
    )

    return {
        "count": len(instances),
        "instances": instances,
        "diagnostics": {
            "native_input": len(native),
            "native_output": len(selected_native),
            "native_removed": len(native)-len(selected_native),
            "rescue_input": len(rescue),
            "rescue_output": len(selected_rescue),
            "cross_supported": len(supported),
            "native_support": native_result["support"]
        }
    }
