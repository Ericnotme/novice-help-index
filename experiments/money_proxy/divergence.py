"""Secondary transport check. Run as python -m experiments.money_proxy.divergence."""
import argparse
import copy
import json
from datetime import datetime, time, timezone
from pathlib import Path

from . import run as money
from .operations import OPERATIONS
from v3_model import run, avg
from v3_proxy import CONF, ROOT


def attach(days, x, y, authors, sessions, prices, cfg):
    """Use the original 28-day panel, not reposted questions or edited text."""
    index = {d: i for i, d in enumerate(sessions)}
    op, close = prices.T[:2]
    rows = []
    for j, d in enumerate(days):
        i = index[d]
        ratio = float(x[j, len(money.CONTROLS)])
        hits = ratio*(int(authors[j])+1)-.5
        if abs(hits-round(hits)) > 1e-7 or not 0 <= round(hits) <= authors[j]:
            raise ValueError("Could not reconstruct operation/novice count")
        outcomes = {}
        for h in cfg["horizons"]:
            if i+h > len(sessions):
                continue
            # Midnight UTC after the last US session, including the close.
            due = datetime.combine(sessions[i+h-1], time(23,59,59), timezone.utc)
            outcomes[h] = dict(ret=float(close[i+h-1]/op[i]-1),
                               adverse=float(close[i:i+h].min()/op[i]-1), due=due.isoformat())
        if int(outcomes[20]["adverse"] <= -.1+1e-12) != int(y[j]):
            raise ValueError("20-session outcome differs from the prior study")
        rows.append(dict(asset="SP500", i=i, date=d.isoformat(),
                         decision=datetime.combine(d, time(), timezone.utc).isoformat(),
                         ratio=ratio, count=round(hits), closes=close[i-22:i].tolist(),
                         controls={k:float(x[j,l]) for l,k in enumerate(money.CONTROLS)},
                         outcomes=outcomes))
    return rows


def evaluate(directory, marker):
    cfg = copy.deepcopy(CONF)
    cfg["proxy"].update(first_test=str(money.TEST), min_train_dates=252)
    ref = "operations.json" if marker == "operations" else "result.json"
    reference = json.loads(Path(__file__).with_name(ref).read_text())
    sessions, prices = money.market(directory)
    market = money.sha([[str(d) for d in sessions], prices.tolist()])
    if market != reference["market_sha256"]:
        raise ValueError("Wrong market data")
    pattern = OPERATIONS if marker == "operations" else money.NOVICE
    questions, stats = money.read_archive(directory/"dump.7z", pattern)
    days, x, y, authors = money.build(questions, sessions, prices)
    panel = money.sha([[str(d) for d in days], x.tolist(), y.tolist()])
    if panel != reference["panel_sha256"] or stats != reference["extraction"]:
        raise ValueError("Question panel differs from previous experiment")
    print(marker, "panel verified", flush=True)
    rows = attach(days, x, y, authors, sessions, prices, cfg)
    summary, forecasts = run(rows, cfg, formal=False)
    if summary["horizons"]["20"]["mature_n"] != reference["n_oos"]:
        raise ValueError("Out-of-sample dates changed")
    for h, report in summary["horizons"].items():
        # Retain sufficient information for compact public review, no text or question keys.
        folds = report.pop("folds")
        report.update(n_folds=len(folds), first_fold=folds[0], last_fold=folds[-1],
                      interaction_folds=sum(bool(f.get("interaction_supported")) for f in folds))
        report["events"].pop("records")
        report.pop("per_asset")
        scored = [p for p in forecasts if p["h"] == int(h) and p["y"] is not None
                  and p["p_divergence"] is not None]
        report["delta_excluding_2020_without_refit"] = avg(
            (r["p_growth"]-r["y"])**2-(r["p_divergence"]-r["y"])**2
            for r in scored if not r["date"].startswith("2020"))
    summary.update(marker=marker, archive_sha256=money.ARCHIVE_SHA, market_sha256=market,
                   panel_sha256=panel, extraction=stats,
                   scope="Exploratory US historical transport only, not independent or a Chinese sample",
                   first_test_threshold=cfg["proxy"]["first_test"], min_training_days=252,
                   refit_every=cfg["proxy"]["refit_every"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--marker", choices=("operations","novice"), required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    if ROOT in output.parents and output.relative_to(ROOT).parts[0] not in {"private","build","run"}:
        raise ValueError("Use an ignored directory for results")
    result = evaluate(args.inputs, args.marker)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as fp:
        fp.write(json.dumps(result, allow_nan=False, indent=2)+"\n")
    print(args.marker, result["primary_delta_brier"])
