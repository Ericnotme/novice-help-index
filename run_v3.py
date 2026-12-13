"""Evaluate the registered experiment. Private ledgers stay outside version control."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy
import sklearn

from v3_formal import load_formal
from v3_model import run
from v3_proxy import load_proxy, CONF, ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(mode, inputs, out):
    if mode not in ("formal", "newbie", "titles"):
        raise ValueError("Unknown data track")
    inputs, out = inputs.resolve(), out.resolve()
    if inputs == out or inputs in out.parents or out in inputs.parents:
        raise ValueError("Keep source and result directories separate")
    if out == ROOT or (ROOT in out.parents and out.relative_to(ROOT).parts[0] not in {"private", "build", "run"}):
        raise ValueError("Use an ignored output directory")
    out.mkdir(exist_ok=False, parents=True)
    formal = mode == "formal"
    if formal:
        rows, audit = load_formal(inputs, out / "v2")
    else:
        rows, audit = load_proxy(inputs, mode)
    result = dict(mode=mode, protocol=CONF["version"], audit=audit,
                  protocol_sha256=digest(ROOT / "config/protocol-v3.json"),
                  software={"python": platform.python_version(), "numpy": numpy.__version__,
                            "scikit_learn": sklearn.__version__})
    if not rows:
        result.update(status=audit["status"] if formal else "no_proxy_data",
                      primary_delta_brier=None, matured_predictions=0)
    else:
        summary, preds = run(rows, CONF, formal)
        result.update(summary)
        if preds:
            path = out / "predictions.csv"
            with path.open("x", newline="") as fp:
                writer = csv.DictWriter(fp, list(preds[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(preds)
            result["prediction_sha256"] = digest(path)
            if not formal:
                # This compact ledger has no post metadata, raw quotes or live signals.
                risk = out / "mature-risk.csv"
                fields = ["date", "asset", "h", "fold", "rise", "no_high", "divergence",
                          "y", "p_base", "p_level", "p_growth", "p_divergence"]
                with risk.open("x", newline="") as fp:
                    writer = csv.DictWriter(fp, fields, extrasaction="ignore", lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(r for r in preds if r["y"] is not None)
                result["mature_risk_sha256"] = digest(risk)
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                  allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("formal", "newbie", "titles"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    s = execute(a.mode, a.inputs, a.out)
    print(s["status"], "primary delta Brier:", s["primary_delta_brier"])
    for h, result in s.get("horizons", {}).items():
        d = result["comparisons"]["divergence"]
        print(h, result["status"], "mature:", result["mature_n"], "D:", result["active_n"],
              "delta:", d["delta_brier"], "inference:", d["reason"] or d["p_holm"])
