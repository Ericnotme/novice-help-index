"""v4. Matched positive ETF creations and walk-forward forecasts on historical proxies."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import v3_proxy as cn
from experiments.money_proxy import run as us
from experiments.money_proxy.operations import OPERATIONS
from experiments.v4_flows import net_flow

FLOW_HASH = {"cn": "d9ccb8973f72c62774c5b178b18df77d4fd95a05d6f21aa23b2ccc46e2284c76",
             "us": "e4081187b3b86cce8bcf0e4804a2da7d303b8e328649d19188ea43460c18e1c3"}
SPECS = [(2, 5), (2, 20), (5, 5)]
SEED = 12132026


def flows(path, market):
    if sha256(path.read_bytes()).hexdigest() != FLOW_HASH[market]:
        raise ValueError("Unrecognized flow input")
    out, prior = {}, {}
    with path.open() as fp:
        for r in csv.DictReader(fp):
            a, d = r["asset"], r["date"]
            if market == "cn":
                shares = int(r["shares"])
                f, q = net_flow(a[:6], d, prior.get(a), shares, r["nav"] or None)
                prior[a] = shares
            else:
                f, q = r["flow_usd"], r["flow_rate"]
            if f is not None and f != "":
                out[a, d] = (float(f), float(q))
    return out


def us_panel(directory):
    ref = json.loads((cn.ROOT/"experiments/money_proxy/operations.json").read_text())
    sessions, px = us.market(directory)
    questions, stats = us.read_archive(directory/"dump.7z", OPERATIONS)
    days, x, y, counts = us.build(questions, sessions, px)
    if (us.sha([[str(d) for d in sessions], px.tolist()]) != ref["market_sha256"] or
            us.sha([[str(d) for d in days], x.tolist(), y.tolist()]) != ref["panel_sha256"]
            or stats != ref["extraction"]):
        raise ValueError("Money archive or market input changed")
    loc = {d: i for i, d in enumerate(sessions)}
    series = []
    for d, v, n in zip(days, x, counts, strict=True):
        p = float(v[len(us.CONTROLS)])
        series.append(dict(i=loc[d], date=d.isoformat(), ratio=p, count=round((n+1)*p-.5), authors=int(n),
                           controls=dict(zip(us.CONTROLS, v[:len(us.CONTROLS)]))))
    return [d.isoformat() for d in sessions], px, series


def join(rows, fund, bars):
    audit, positive = Counter(), []
    for r in rows:
        a, d, i = r["asset"], r["date"], r["i"]
        if (a, d) not in fund:
            audit["missing"] += 1
            continue
        f, q = fund[a, d]
        if f <= 0:
            audit["redemptions" if f < 0 else "unchanged"] += 1
            continue
        audit["positive"] += 1
        px = bars[a]
        positive.append(dict(asset=a, date=d, i=i, logf=log(f), rate=q, p=r["ratio"],
                             controls=list(r["controls"].values()), hit=r["count"] > 0,
                             intraday=px[i][1]/px[i][0]-1, daily=px[i][1]/px[i-1][1]-1))
    return positive, dict(audit)


def matrix(rows, assets, forward=False):
    # The first column is always log F. Asset order is fixed ex ante.
    return np.array([[r["logf"], r["logf"]**2, r["rate"],
                      *(r["asset"] == a for a in assets[1:]), *r["controls"],
                      *([r["intraday"], r["daily"]] if forward else [])] for r in rows], float)


def match(rows, bound=1.20):
    candidates = []
    for i, r in enumerate(rows):
        for j in range(i):
            s = rows[j]
            diff = abs(r["logf"]-s["logf"])
            if r["asset"] == s["asset"] and diff <= log(bound)+1e-12 and r["p"] != s["p"]:
                candidates.append((diff, i, j))
    pairs, used = [], set()
    for diff, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used.update((i, j))
        hi, lo = sorted((rows[i], rows[j]), key=lambda r: -r["p"])
        pairs.append(dict(asset=hi["asset"], higher=hi["date"], lower=lo["date"],
                          ratio=np.exp(diff), gap_pp=(hi["p"]-lo["p"])*100,
                          spread_bp=1e4*(hi["intraday"]-lo["intraday"])))
    return pairs


def describe_pairs(pairs):
    if not pairs:
        return {"pairs": 0}
    y = np.array([r["spread_bp"] for r in pairs])
    return dict(pairs=len(y), high_smaller=int(sum(y < 0)), mean_bp=y.mean(),
                median_bp=np.median(y), median_ratio=np.median([r["ratio"] for r in pairs]),
                mean_gap_pp=np.mean([r["gap_pp"] for r in pairs]),
                mean_ex_largest_abs_bp=np.delete(y, np.argmax(abs(y))).mean() if len(y)>1 else None)


def index_blocks(idx, start, size=20):
    return np.unique((np.asarray(idx)-start)//size, return_inverse=True)


def estimate(rows, assets, start):
    # Descriptive partial slope evaluated only in the held-out period (not a forecast).
    x = StandardScaler().fit_transform(matrix(rows, sorted({r["asset"] for r in rows})))
    p = np.array([r["p"] for r in rows])
    x = np.c_[np.ones(len(rows)), x, p]
    y = np.array([r["intraday"] for r in rows])
    def slope(x, y):
        b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        return float(100*b[-1]) if rank == x.shape[1] and len(x)>rank else None
    value = slope(x, y)
    blocks, idx = index_blocks([r["i"] for r in rows], start)
    ci = None
    if len(blocks) >= 10 and value is not None:
        # Refit with whole-date blocks, via sufficient statistics.
        xx = np.array([x[idx==k].T @ x[idx==k] for k in range(len(blocks))])
        xy = np.array([x[idx==k].T @ y[idx==k] for k in range(len(blocks))])
        weights = draws(len(blocks))
        lhs = np.tensordot(weights, xx, axes=1)
        rhs = (weights @ xy)[:, :, None]
        boot = np.linalg.solve(lhs, rhs)[:, -1, 0]*100
        ci = np.quantile(boot, [.025, .975]).tolist()
    return dict(n=len(rows), dates=len(set(r["i"] for r in rows)), hits=sum(r["hit"] for r in rows),
                blocks=len(blocks), p_sd_pp=100*p.std(), bp_per_pp=value, ci95=ci)


def draws(k):
    return np.random.default_rng(SEED).multinomial(k, np.full(k, 1/k), size=4000)


def target(series, i, lag, h):
    end = i+lag+h-1
    return None if end >= len(series) else series[end][1]/series[i+lag][0]-1


def predict(train, test, assets):
    scale = StandardScaler().fit(matrix(train, assets, True))
    raw = np.array([r["p"] for r in train])
    mu, sd = raw.mean(), raw.std()
    def make(rows):
        x = scale.transform(matrix(rows, assets, True))
        p = (np.array([r["p"] for r in rows])-mu)/(sd or 1.)
        return np.c_[x, p, p*x[:, 0]]
    u, v = make(train), make(test)
    y = np.array([r["y"] for r in train])
    results = [np.full(len(test), y.mean())]
    for end in (-2, -1, None):
        # Rescale the product using only the training fold, too.
        z = StandardScaler().fit(u[:, :end])
        fit = Ridge(alpha=10., solver="svd").fit(z.transform(u[:, :end]), y)
        results.append(fit.predict(z.transform(v[:, :end])))
    return np.column_stack(results)


def rolling(rows, bars, days, start, assets, lag, h, cadence, minimum, dates):
    labeled = []
    for r in rows:
        y = target(bars[r["asset"]], r["i"], lag, h)
        if y is not None:
            labeled.append(dict(r, y=y, end=r["i"]+lag+h-1))
    scored, folds = [], []
    for t in range(start, len(days), cadence):
        train = [r for r in labeled if r["end"] < t]
        test = [r for r in labeled if t <= r["i"] < t+cadence]
        if len(train) < minimum or len({r["i"] for r in train}) < dates or not test:
            continue
        folds.append(dict(start=days[t], train_n=len(train), test_n=len(test),
                          last_due=days[max(r["end"] for r in train)]))
        for r, forecasts in zip(test, predict(train, test, assets), strict=True):
            scored.append(dict(i=r["i"], date=r["date"], asset=r["asset"],
                               entry=days[r["i"]+lag], due=days[r["end"]], hit=r["hit"],
                               losses=np.square(forecasts-r["y"])))
    return scored, folds


def summarize(scored, start, size=20):
    if not scored:
        return {"n": 0}, []
    loss = np.stack([r["losses"] for r in scored])
    blocks, idx = index_blocks([r["i"] for r in scored], start, size)
    pieces = np.array([loss[idx==k].sum(axis=0) for k in range(len(blocks))])
    def delta(vals):
        return 1-vals[..., 3]/vals[..., 1]
    ci = None
    if len(blocks)>=10:
        ci = np.quantile(delta(draws(len(blocks)) @ pieces), [.025, .975]).tolist()
    s = loss.sum(axis=0)
    ex20 = [r["date"][:4] != "2020" and r["due"][:4] != "2020" for r in scored]
    summary = dict(n=len(scored), dates=len(set(r["i"] for r in scored)),
                   hits=sum(r["hit"] for r in scored), first=scored[0]["date"], last=scored[-1]["date"],
                   first_entry=scored[0]["entry"], last_due=scored[-1]["due"], blocks=len(blocks),
                   rmse_bp=(1e4*np.sqrt(loss.mean(axis=0))).tolist(),
                   delta_p=1-s[2]/s[1], delta_interaction_vs_p=1-s[3]/s[2],
                   delta_both=delta(s), ci95=ci, base_vs_mean=1-s[1]/s[0], both_vs_mean=1-s[3]/s[0],
                   ex2020_score_only=delta(loss[ex20].sum(axis=0)) if not all(ex20) and any(ex20) else None,
                   drop_best_block=delta(s-pieces[np.argmax(pieces[:, 1]-pieces[:, 3])]) if len(blocks)>1 else None)
    detail = [[int(k), int(sum(idx==j)), *pieces[j].tolist()] for j, k in enumerate(blocks)]
    return summary, detail


def study(name, raw, funds, bars, days, local):
    rows, counts = join(raw, funds, bars)
    assets = sorted(bars)
    start = days.index("2026-10-19" if local else "2018-01-02")
    held = [r for r in rows if r["i"] >= start]
    pairs = match(held)
    result = dict(assets=assets, n_input=len(raw), counts=counts, controls=list(raw[0]["controls"]),
                  same_day=estimate(held, assets, start), matched=describe_pairs(pairs),
                  by_fund={a:describe_pairs([p for p in pairs if p["asset"]==a]) for a in assets},
                  tighter_10pct=describe_pairs(match(held,1.1)), forecasts={})
    if not local:
        # Post-hoc diagnostic. Remove smoothing, so two zero-hit windows cannot be paired.
        un = [dict(r, ratio=r["count"]/r["authors"]) for r in raw]
        raw_rows = join(un, funds, bars)[0]
        subset = [r for r in raw_rows if r["i"] >= start]
        result["unsmoothed"] = dict(matched=describe_pairs(match(subset)),
                                     same_day=estimate(subset, assets, start),
                                     forecast=summarize(rolling(raw_rows, bars, days, start, assets,
                                                                2, 5, 63, 252, 252)[0], start)[0])
    sums = []
    for lag, h in SPECS:
        scored, folds = rolling(rows, bars, days, start, assets, lag, h,
                                *((5, 20, 10) if local else (63, 252, 252)))
        score, detail = summarize(scored, start)
        key = f"lag{lag}_h{h}"
        sums.extend([[name, key]+b for b in detail])
        score["folds"] = folds
        score["by_fund"] = {a:summarize([r for r in scored if r["asset"]==a], start)[0]["delta_both"]
                            for a in assets if any(r["asset"]==a for r in scored)}
        result["forecasts"][key] = score
    return result, sums, [[name,*p.values()] for p in pairs]


def generate(root, out):
    out.mkdir(exist_ok=False, parents=True)
    summary, losses, pairs = {}, [], []
    def add(name, *args):
        report, sums, matches = study(name, *args)
        summary[name] = report
        losses.extend(sums)
        pairs.extend(matches)
        print(name, report["matched"], report["same_day"], flush=True)
    f = flows(root/"flow-cn/flows.csv", "cn")
    src = root/"v3-frozen"
    bars = cn.load_quotes(src/"quotes")[0]
    for mode in ("newbie","titles"):
        raw, meta = cn.load_proxy(src, mode)
        if (meta["social"]["numeric_sha256"] != "9d719b1d3ca8488a15a9554cb80443bb82d90378b3e9688c8ca02196206d8b7e"
            or meta["quotes"]["prices_sha256"] != "438414b66827a2af54ab338ab7748c194d44fc0868757c1f2a51f0993bf7124c"):
            raise ValueError("v3 proxy panel changed")
        add(mode, raw, f, {a:bars[a] for a in cn.ASSETS.values()}, cn.DAYS, True)
    f = flows(root/"flow-us/flows.csv", "us")
    days, px, series = us_panel(root/"money")
    for a in ("SPY", "IVV"):
        add(a, [dict(r, asset=a) for r in series], f, {a:px}, days, False)
    for name, head, rows in [
            ("block_loss", "sample,spec,block,n,mean_sse,base_sse,p_sse,both_sse", losses),
            ("pairs", "sample,asset,higher,lower,amount_ratio,gap_pp,spread_bp", pairs)]:
        with (out/(name+".csv")).open("w") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(head.split(","))
            w.writerows(rows)
    (out/"results.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("private"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, args.out)
