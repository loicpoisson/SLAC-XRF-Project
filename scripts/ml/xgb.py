"""
Gradient-boosted trees (XGBoost) as a simpler learned planner - the baseline
the RateGNN has to beat.

Same examples, same target, same leave-one-sample-out folds as the GNN
(`fold_examples_shared`), so the two differ only in the model:
  - each fine pixel gets hand-made features: the node features of its 4
    surrounding 100 um nodes, interpolated bilinearly, plus their mean over
    1 and 2 rings of neighbours (the context the GNN gets by message passing),
    the min / max of the target over the 4 nodes, its position in the cell;
  - Poisson objective with the bilinear baseline as offset
    (base_margin = log(scale * base)), so the trees learn a multiplicative
    correction to the interpolation, as the GNN does.
Needs `xgboost` (torch env only).
"""

import json

import numpy as np

from .data import N_FEATURES, val_split

FLOOR = 0.05            # x mean(base): keeps log(base) finite on empty pixels


def _ring_mean(v, ex):
    """Mean of node values v (N, F) over the 8 neighbours of each node."""
    acc = np.zeros_like(v)
    np.add.at(acc, ex["dst"], v[ex["src"]])
    deg = np.bincount(ex["dst"], minlength=len(v)).astype(np.float32)
    return acc / np.maximum(deg, 1.0)[:, None]


def node_table(ex):
    """(N, F') per-node inputs: own features, 1-ring and 2-ring means."""
    x = ex["x"]
    core = x[:, :N_FEATURES]
    r1 = _ring_mean(core, ex)
    r2 = _ring_mean(r1, ex)
    return np.concatenate([x, r1, r2], axis=1).astype(np.float32)


def pixel_features(ex, idx, table=None):
    """(len(idx), D) features of the fine pixels `idx`."""
    table = node_table(ex) if table is None else table
    nbr, rel = ex["nbr"][idx], ex["qrel"][idx]                     # (q,4), (q,4,2)
    w = np.clip(1 - np.abs(rel[..., 0]), 0, 1) * np.clip(1 - np.abs(rel[..., 1]), 0, 1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    interp = np.einsum("qj,qjf->qf", w, table[nbr])
    tgt = ex["x"][:, N_FEATURES - 3:N_FEATURES][nbr]               # target abs, @250, contrast
    pos = rel[:, 0, :]                                             # offset to lower-left node
    base = ex["base"][idx]
    return np.concatenate([interp, tgt.min(1), tgt.max(1), pos,
                           np.log1p(np.maximum(base, 0))[:, None],
                           np.full((len(idx), 1), ex["rho"])], axis=1).astype(np.float32)


def _offset(ex, idx, scale):
    b = ex["base"][idx]
    return np.log(scale * (np.maximum(b, 0) + FLOOR * float(ex["base"].mean())))


def build(examples, max_rows=120000, seed=0, block=None):
    """Train / validation matrices from all examples (spatial-block split)."""
    rng = np.random.default_rng(seed)
    parts = {"tr": [], "va": []}
    for ex in examples:
        table = node_table(ex)
        for key, sel in zip(("tr", "va"), val_split(ex) if block is None else val_split(ex, block)):
            idx = np.flatnonzero(sel)
            n = max_rows if key == "tr" else max_rows // 4
            if len(idx) > n:
                idx = np.sort(rng.choice(idx, n, replace=False))
            parts[key].append((pixel_features(ex, idx, table), ex["y"][idx],
                               _offset(ex, idx, float(ex["scale"])),
                               np.full(len(idx), float(ex.get("w", 1.0)), np.float32)))
    return {k: [np.concatenate(c) for c in zip(*v)] for k, v in parts.items()}


def train(examples, seed=0, rounds=3000, nthread=8, log=print, block=None, **params):
    """Fit; early stopping on the held-out spatial blocks. Returns (booster, hist)."""
    import xgboost as xgb
    m = build(examples, seed=seed, block=block)
    dtr = xgb.DMatrix(m["tr"][0], label=m["tr"][1], base_margin=m["tr"][2], weight=m["tr"][3])
    dva = xgb.DMatrix(m["va"][0], label=m["va"][1], base_margin=m["va"][2], weight=m["va"][3])
    p = dict(objective="count:poisson", eval_metric="poisson-nloglik", eta=0.05,
             max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
             tree_method="hist", nthread=nthread, seed=seed)
    p.update(params)
    ev = {}
    booster = xgb.train(p, dtr, num_boost_round=rounds, evals=[(dva, "va")],
                        early_stopping_rounds=100, evals_result=ev,
                        verbose_eval=200 if log is print else False)
    hist = {"rows_train": len(m["tr"][1]), "rows_val": len(m["va"][1]),
            "best_iteration": int(booster.best_iteration),
            "best_val_nll": float(booster.best_score), "params": p}
    log(f"  {hist['rows_train']} train / {hist['rows_val']} val pixels, "
        f"best round {hist['best_iteration']}, val NLL {hist['best_val_nll']:.5f}")
    return booster, hist


def predict(booster, ex, chunk=300000):
    """Fine counts on the coarse count scale (like ml.train.predict)."""
    import xgboost as xgb
    table = node_table(ex)
    n = len(ex["base"])
    out = np.empty(n, np.float32)
    rng = (0, booster.best_iteration + 1)
    for s in range(0, n, chunk):
        idx = np.arange(s, min(n, s + chunk))
        d = xgb.DMatrix(pixel_features(ex, idx, table), base_margin=_offset(ex, idx, 1.0))
        out[idx] = booster.predict(d, iteration_range=rng)
    return out.reshape(ex["shape"])


def save(booster, path, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))


def load(path):
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(str(path))
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    b.best_iteration = int(meta["history"]["best_iteration"])
    return b, meta


def rate_xgb(case, ex, booster):
    """XGBoost's fine rate map [counts/ms], same scaling as plan.rate_learned."""
    return predict(booster, ex) * case.loo_scale(100) / case.dwell["c100"]
