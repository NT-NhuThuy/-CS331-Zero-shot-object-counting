import os
import sys
import inspect
import hashlib
import importlib.util

from pathlib import Path

EXPECTED = (
    "c564cb36613457e84ed6649f6803719362715"
    "b25062b84ea2320ef21e88a071f"
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def bind_original_adapter(variant, context):

    root = Path(os.environ["ROOT"]).resolve()
    e7 = Path(os.environ["E7"]).resolve()

    r34 = (
        root / "outputs"
        / "R34_T08_20261125_005457_3339481"
    )

    source = r34 / "source/thu_t08_original.py"

    assert sha(source) == EXPECTED

    paths = sorted(
        (root / "outputs").glob(
            "R4A_ACTIVE*/active_adapter.py"
        )
    )

    configured = os.environ.get("R4A")

    if configured:

        preferred = (
            Path(configured) / "active_adapter.py"
        )

        if preferred.is_file():
            paths = [preferred]

    assert len(paths) == 1, (
        "Ambiguous historical R4A adapters",
        [str(p) for p in paths]
    )

    path = paths[0]

    print("R4A ADAPTER:", path)
    print("R4A ADAPTER SHA256:", sha(path))

    diagnostic = e7 / "r4a_adapter_source.txt"

    diagnostic.write_text(path.read_text())

    print("ORIGINAL T08 SIGNATURE:",
          inspect.signature(variant.plan_next_action))

    # Use the original compatibility module.
    # Keep its temporary outputs separate from R4A.
    scratch = e7 / "r4a_compat_runtime"
    scratch.mkdir(exist_ok=True)

    previous_work = os.environ.get("WORK")
    previous_r34 = os.environ.get("R34")

    os.environ["WORK"] = str(scratch)
    os.environ["R34"] = str(r34)

    spec = importlib.util.spec_from_file_location(
        "e7_historical_active_adapter",
        path
    )

    adapter = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = adapter

    sys.path.insert(0, str(path.parent))

    try:

        spec.loader.exec_module(adapter)

    finally:

        sys.path.pop(0)

        if previous_work is None:
            os.environ.pop("WORK", None)
        else:
            os.environ["WORK"] = previous_work

        if previous_r34 is None:
            os.environ.pop("R34", None)
        else:
            os.environ["R34"] = previous_r34

    original = adapter.original

    assert sha(original.__file__) == EXPECTED

    print("HISTORICAL ORIGINAL SOURCE HASH PASS")

    # Locate the historical T11-compatible wrapper.
    required = {
        "observed_events": [],
        "history": [],
        "recovery_views": [],
        "max_actions": 4,
        "max_pair_actions": 1
    }

    candidates = []

    for name, fn in vars(adapter).items():

        if not inspect.isfunction(fn):
            continue

        if fn.__module__ != adapter.__name__:
            continue

        try:

            inspect.signature(fn).bind(
                {}, **required
            )

        except TypeError:

            continue

        print(
            "COMPATIBLE CALLABLE:",
            name,
            inspect.signature(fn)
        )

        if fn not in candidates:
            candidates.append(fn)

    if len(candidates) != 1:

        print("\n=== ORIGINAL R4A ADAPTER SOURCE ===")
        print(path.read_text())

        raise RuntimeError(
            "Unable to uniquely identify "
            "historical compatibility wrapper"
        )

    wrapper = candidates[0]

    import ast
    import textwrap
    import json
    from copy import deepcopy

    adapter_source = Path(path).read_bytes()

    assert hashlib.sha256(
        adapter_source
    ).hexdigest() == (
        "c4db4ebe0d9e23e8a6ee333bc30dae517"
        "1a8b0fcd6cbe1299719eecfdf3864d9"
    )

    frozen_policy = wrapper.__globals__["policy"]

    frozen_snapshot = deepcopy(frozen_policy)

    print("=== ORIGINAL POLICY CONFIG ===")

    print(json.dumps(frozen_policy, indent=2))

    wrapper_source = textwrap.dedent(
        inspect.getsource(wrapper)
    )

    tree = ast.parse(wrapper_source)

    budget_keys = {}

    def policy_path(node):

        keys = []

        while isinstance(node, ast.Subscript):

            if not isinstance(node.slice, ast.Constant):
                return None

            keys.insert(0, node.slice.value)
            node = node.value

        if (
            isinstance(node, ast.Name)
            and node.id == "policy"
            and keys
        ):
            return tuple(keys)

        return None

    for node in ast.walk(tree):

        if not isinstance(node, ast.Compare):
            continue

        if len(node.ops) != 1:
            continue

        if not isinstance(node.ops[0], ast.Eq):
            continue

        left = node.left
        right = node.comparators[0]

        for arg, key in (
            (left, right),
            (right, left)
        ):

            if not isinstance(arg, ast.Name):
                continue

            if arg.id not in {
                "max_actions",
                "max_pair_actions"
            }:
                continue

            mapped = policy_path(key)

            if mapped is None:
                continue

            if arg.id in budget_keys:
                assert budget_keys[arg.id] == mapped

            budget_keys[arg.id] = mapped

    assert budget_keys.get("max_actions") == (
        "max_steps",
    )

    print("DISCOVERED BUDGET KEYS:", budget_keys)

    print("=== HISTORICAL WRAPPER ===")
    print(wrapper_source)

    def make_e7_policy(max_actions, max_pair_actions):

        current = deepcopy(frozen_policy)

        requested = {
            "max_actions": max_actions,
            "max_pair_actions": max_pair_actions
        }

        for arg, keys in budget_keys.items():

            target = current

            for key in keys[:-1]:
                target = target[key]

            last = keys[-1]

            assert last in target
            assert type(target[last]) is int

            previous = target[last]

            target[last] = requested[arg]

            print(
                "E7 BUDGET:",
                ".".join(map(str, keys)),
                previous,
                "->",
                target[last]
            )

        assert frozen_policy == frozen_snapshot

        return current


    print("SELECTED R4A WRAPPER:", wrapper.__name__)

    original_fn = original.plan_next_action

    assert (
        inspect.signature(original_fn)
        == inspect.signature(variant.plan_next_action)
    )

    def plan_compatible(
        manifest,
        *,
        observed_events,
        history,
        recovery_views,
        max_actions,
        max_pair_actions
    ):

        before = len(context["ranking_audit"])

        # Redirect only the original policy callable
        # while invoking the historical adapter.
        original.plan_next_action = (
            variant.plan_next_action
        )

        e7_policy = make_e7_policy(
            max_actions,
            max_pair_actions
        )

        # Original R4A uses a shared Qwen budget.
        # The wrapper argument is a compatibility ceiling,
        # not the operational E7 pairwise quota.

        e7_policy["max_recovery_views"] = min(
            e7_policy["max_recovery_views"],
            1
        )

        e7_policy["max_qwen_calls"] = min(
            e7_policy["max_qwen_calls"],
            max_actions
        )

        # E7 diagnostic variant:
        # inherit the original Loc V7.5 trigger.
        # Never modify the frozen historical policy.

        assert frozen_policy[
            "recover_when_candidate_count_le"
        ] == 1

        e7_policy[
            "recover_when_candidate_count_le"
        ] = 3

        print(
            "E7 RECOVERY TRIGGER:",
            e7_policy[
                "recover_when_candidate_count_le"
            ],
            flush=True
        )

        compatibility_pair_ceiling = max(
            max_pair_actions,
            e7_policy["max_qwen_calls"]
        )

        context["pair_budget_remaining"] = (
            max_pair_actions
            - sum(
                h["type"] == "PAIR_IDENTITY"
                for h in history
            )
        )

        assert context["pair_budget_remaining"] >= 0

        context["current_manifest"] = manifest

        # Available views are executable now.
        available_views = list(recovery_views)

        # Previously executed views must remain
        # registered for original T08 history validation.
        historical_views = [
            h["view_id"]
            for h in history
            if h["type"] == "RECOVER_VIEW"
        ]

        assert len(historical_views) == len(
            set(historical_views)
        )

        registered_views = list(dict.fromkeys(
            available_views + historical_views
        ))

        context["available_recovery_views"] = [
            v for v in available_views
            if v not in historical_views
        ]

        print(
            "E7 RECOVERY VIEW REGISTRY:",
            {
                "registered": len(registered_views),
                "available": len(
                    context["available_recovery_views"]
                ),
                "historical": historical_views
            },
            flush=True
        )

        wrapper.__globals__["policy"] = e7_policy

        print(
            "E7 BUDGET CONTRACT:",
            {
                "max_steps": max_actions,
                "max_qwen_calls":
                    e7_policy["max_qwen_calls"],
                "compatibility_pair_ceiling":
                    compatibility_pair_ceiling,
                "actual_pair_limit":
                    max_pair_actions,
                "pair_budget_remaining":
                    context["pair_budget_remaining"],
                "max_recovery_views":
                    e7_policy["max_recovery_views"]
            },
            flush=True
        )

        try:

            result = wrapper(
                manifest,
                observed_events=observed_events,
                history=history,
                recovery_views=registered_views,
                max_actions=max_actions,
                max_pair_actions=compatibility_pair_ceiling
            )

        finally:

            original.plan_next_action = original_fn

            wrapper.__globals__["policy"] = frozen_policy

            assert frozen_policy == frozen_snapshot

        assert isinstance(result, dict)

        assert "status" in result
        assert "reason" in result

        if result["status"] != "STOP":

            assert len(
                context["ranking_audit"]
            ) > before, (
                "Historical adapter did not "
                "invoke E7 ranking variant"
            )

            assert result["action"]["type"] in {
                "REGION_SEMANTIC",
                "REGION_WHOLE",
                "PAIR_IDENTITY",
                "RECOVER_VIEW"
            }

        if result["status"] != "STOP":

            assert len(history) < max_actions

            action = result["action"]

            from countlab.integrations.t10_replay_executor import (
                action_key
            )

            assert action_key(action) not in {
                action_key(h) for h in history
            }

            if action["type"] == "PAIR_IDENTITY":

                used_pairs = sum(
                    h["type"] == "PAIR_IDENTITY"
                    for h in history
                )

                assert used_pairs < max_pair_actions

            if action["type"] == "RECOVER_VIEW":

                assert action["view_id"] in recovery_views

        print(
            "T11 -> R4A -> E7 T08 INTERFACE PASS",
            flush=True
        )

        return result

    return plan_compatible
