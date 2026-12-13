"""Freeze two additive logits using the old period only. No source rows exported."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import run_v3_recheck as old
else:
    import run_v3_recheck as old


def coefficients(model):
    scale, clf = model
    w = clf.coef_.reshape(-1) / scale.scale_
    return float(np.asarray(clf.intercept_).item() - scale.mean_ @ w), w


def freeze(directory):
    ref, records, quotes = old.snapshot(directory)
    x, y, ratio, _, t, _, dates = old.build_panel(records, quotes)
    if (x.shape != (264, 27) or dates[max(t)] != "2026-11-11"
            or dates[max(t)+19] != "2026-12-08"):
        raise ValueError("training split drift")
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x, ratio)
    residual = ratio - ridge.predict(x)
    base = old.fit(x, y)
    augmented = old.fit(np.column_stack([x, residual]), y)
    r0, rw = coefficients(ridge)
    a, b = coefficients(base)
    c, d = coefficients(augmented)
    # Flatten c + d_X X + d_R (h/n - r0 - rw X) to coefficients on X and h/n.
    p0 = np.r_[a, b, 0.]
    p1 = np.r_[c-d[-1]*r0, d[:-1]-d[-1]*rw, d[-1]]
    design = np.column_stack([np.ones(len(y)), x, ratio])
    for beta, model, design0 in ((p0, base, x), (p1, augmented, np.column_stack([x, residual]))):
        np.testing.assert_allclose(design @ beta, model.decision_function(design0), atol=1e-11)
    return {"experiment": "cn4-shadow-v3.0", "main_h2_eligible": False,
            "training_hashes": ref["input_sha256"], "training_n": len(y),
            "training_dates": len(set(t)), "last_training_open": dates[max(t)],
            "last_training_label": dates[max(t)+19], "training_event_rate": float(y.mean()),
            "columns": ["intercept"] + ref["features"] + [s+"^2" for s in ref["features"]]
            + ["sector="+s for s in old.SECTORS[1:]] + ["spam_share", "composite", "high_share"],
            "strong": p0.tolist(), "plus_residual": p1.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.inputs), indent=2, allow_nan=False))
