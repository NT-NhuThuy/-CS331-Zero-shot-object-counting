"""CPU reference for the proposed two-view support problem. No labels or GPU.

A view is a dict from witness IDs to iterables of candidate IDs.
Call solve(scores, left, right, protected). Output is a subset of the same IDs.
IDs are local to ONE request. The caller must check image, query and provenance.
"""
from collections import deque
from math import isfinite
import numpy as np
from scipy.optimize import linear_sum_assignment


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _view(view, universe):
    out = {}
    for w, values in view.items():
        _require(isinstance(w, str) and bool(w), "invalid witness ID")
        _require(not isinstance(values, str), "expected iterable of candidate IDs")
        xs = list(values)
        _require(len(set(xs)) == len(xs) and set(xs) <= universe, "bad adjacency")
        out[w] = tuple(sorted(xs))
    return out


def basis(view, available):
    """Return a maximum witness -> candidate matching via augmenting paths."""
    used, match = {}, {}
    for root in sorted(view):
        queue = deque([root])
        prev = {}
        while queue:
            w = queue.popleft()
            done = False
            for x in view[w]:
                if x not in available or x in prev:
                    continue
                prev[x] = w
                if x in used:
                    queue.append(used[x])
                    continue
                while x is not None:
                    parent = prev[x]
                    used[x] = parent
                    old = match.get(parent)
                    match[parent] = x
                    x = old
                done = True
                break
            if done:
                break
    return match


def solve(scores, left, right, protected=()):
    """Minimize kept count, then sum of 0-based confidence ranks of kept IDs.

    Two independent one-to-one matchings can share a kept candidate. The same
    candidate cannot explain two witnesses in one view. Protected is explicit.
    A true no-evidence policy belongs to the outer adapter, not this solver.
    """
    ids = sorted(scores)
    n = len(ids)
    _require(all(isinstance(k, str) and k and isfinite(float(scores[k]))
                 and 0 <= float(scores[k]) <= 1 for k in ids), "invalid scores")
    universe = set(ids)
    protected = set(protected)
    _require(protected <= universe, "unknown protected ID")
    a, b = _view(left, universe), _view(right, universe)
    wa, wb = sorted(basis(a, universe)), sorted(basis(b, universe))
    p, q = len(wa), len(wb)
    idx = {x: i for i, x in enumerate(ids)}
    order = sorted(ids, key=lambda x: (-float(scores[x]), x))
    rank = {x: i for i, x in enumerate(order)}
    # Rows [C, matched A, q dummies], columns [C, matched B, p dummies].
    # Negative diagonal reward for unused editable candidates. Only an unused
    # candidate can claim its own diagonal cell. Kept protected IDs cost zero.
    K = 1 + n * (n - 1) // 2
    _require((K + n) * max(n, 1) < 2**52, "reference size bound")
    cost = np.full((n+p+q, n+p+q), np.inf)
    for i, x in enumerate(ids):
        cost[i, i] = 0 if x in protected else -(K + rank[x])
    for j, w in enumerate(wa):
        for x in a[w]:
            cost[n+j, idx[x]] = 0
    for j, w in enumerate(wb):
        for x in b[w]:
            cost[idx[x], n+j] = 0
    cost[:n, n+q:] = 0
    cost[n+p:, :n] = 0
    cost[n+p:, n+q:] = 0
    rows, cols = linear_sum_assignment(cost)
    _require(len(rows) == n+p+q and np.isfinite(cost[rows, cols]).all(), "bad assignment")
    dest = dict(zip(rows.tolist(), cols.tolist()))
    src = dict(zip(cols.tolist(), rows.tolist()))
    m1 = {w: ids[dest[n+j]] for j, w in enumerate(wa)}
    m2 = {w: ids[src[n+j]] for j, w in enumerate(wb)}
    kept = protected | set(m1.values()) | set(m2.values())
    for m, view, size in ((m1, a, p), (m2, b, q)):
        _require(len(m) == len(set(m.values())) == size, "matching not injective")
        _require(all(x in view[w] for w, x in m.items()), "unsupported edge")
        _require(len(basis(view, kept)) == size, "rank loss")
    _require(all(dest[idx[x]] == idx[x] for x in universe-kept), "unwitnessed deletion")
    return dict(keep=sorted(kept), drop=sorted(universe-kept),
                protected=sorted(protected), ranks=[p, q], assignment=[m1, m2],
                kept_rank_sum=sum(rank[x] for x in kept))


def _box(x):
    xy = tuple(map(float, x))
    _require(len(xy) == 4 and all(map(isfinite, xy)) and xy[2] > xy[0]
             and xy[3] > xy[1], "invalid original-coordinate box")
    return xy


def graph(boxes, witnesses):
    """Candidate boxes and witness boxes must already be in original xyxy."""
    xs = {i: _box(box) for i, box in boxes.items()}
    view = {}
    for w, box in witnesses.items():
        x, y, r, b = _box(box)
        u, v = (x+r)/2, (y+b)/2
        view[w] = [i for i, (x0, y0, x1, y1) in xs.items()
                   if x0 <= u <= x1 and y0 <= v <= y1]
    return view


def reconcile(reps, groups, full, tiles):
    """Proposal, not the RC1 API. Pass already validated view dictionaries.

    Caller supplies complete, score- and text-passing first-pass and owned tile
    witnesses. None means missing evidence, {} means a valid empty view.
    Frozen groups and rescue representatives are never rewritten as merges.
    """
    _require(isinstance(full, dict) and isinstance(tiles, dict), "missing view")
    by = {x["id"]: x for x in reps}
    flat = [x for g in groups for x in g]
    _require(len(by) == len(reps) == len(groups), "bad counts")
    _require(len(flat) == len(set(flat)), "overlapping groups")
    _require(all(len(set(g) & set(by)) == 1 for g in groups), "bad group representative")
    _require(all(x["role"] in {"baseline", "rescue"} for x in reps), "bad role")
    native = {i: c for i, c in by.items() if c["role"] == "baseline"}
    boxes = {i: c["box"] for i, c in native.items()}
    a, b = graph(boxes, full), graph(boxes, tiles)
    seen = {x for view in (a, b) for ns in view.values() for x in ns}
    no_support = set(native)-seen
    multi = {x for g in groups if len(g) > 1 for x in g if x in native}
    tr = solve({i: c["confidence"] for i, c in native.items()}, a, b, multi | no_support)
    tr.update(multi=sorted(multi), zero_degree_both=sorted(no_support))
    removed = set(tr["drop"])
    out = [c for c in reps if c["id"] not in removed]
    newgroups = [list(g) for g in groups if not removed.intersection(g)]
    _require(len(out) == len(newgroups), "inconsistent output")
    return {"instances": out, "groups": newgroups, "count": len(out), "support": tr}
