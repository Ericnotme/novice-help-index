"""Plan two blind replications from paired, matured DEVELOPMENT walk-forward scores.

No outcomes from either replication are inputs. This is a power simulation, not
a test for alpha. The caller must enforce the development cutoff and provenance.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import math

import numpy as np
from scipy.sparse import csr_matrix  # installed with scikit-learn


def _days(predictions):
    """Reduce paired observations to sufficient statistics, keeping day sizes."""
    days = defaultdict(dict)
    for row in predictions:
        stamp, asset = row["trade_date"], row["asset"]
        if not isinstance(stamp, str) or date.fromisoformat(stamp).isoformat() != stamp:
            raise ValueError("trade_date must be YYYY-MM-DD")
        if not isinstance(asset, str) or not asset.strip() or asset != asset.strip():
            raise ValueError("asset must be a nonempty, canonical name")
        if asset in days[stamp]:
            raise ValueError("duplicate asset/trade_date")
        if str(row.get("phase", "development")).lower() not in {"dev", "development"}:
            raise ValueError("development predictions only")
        if row["y"] not in (0, 1, "0", "1"):
            raise ValueError("development labels must be mature binary values")
        y = int(row["y"])
        a, b = float(row["pred_p0"]), float(row["pred_p2"])
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("invalid probability")
        days[stamp][asset] = ((y-a)**2 - (y-b)**2, y)
    sums, counts, flags = [], [], []
    for day in sorted(days):
        records = days[day].values()
        sums.append(math.fsum(d for d, _ in records))
        counts.append(len(records))
        flags.append(any(y for _, y in records))
    return np.array(sums), np.array(counts), np.array(flags, dtype=bool)


def _episodes(flags, lengths, gap):
    """Greedy, market-wide exclusion of the next gap-1 effective dates."""
    next_day = np.zeros(flags.shape[1], dtype=np.int64)
    count = np.zeros_like(next_day)
    requested = set(lengths)
    for i, events in enumerate(flags):
        take = events & (i >= next_day)
        count += take
        next_day[take] = i + gap
        if i+1 in requested:
            yield count.copy()


def _prefix(series, indices):
    result = np.zeros((len(indices)+1, indices.shape[1]), dtype=float)
    np.cumsum(series[indices], axis=0, out=result[1:])
    return result


def _inner_lower(sums, counts, length, block, draws, seed):
    """Percentile lower endpoints for all simulated paths, with fixed inner RNG.

    Common random numbers mirror one fixed-seed MBB routine on each path.
    Sparse start multiplicities avoid a paths x draws x length array. The last
    block is truncated to the requested length, exactly as in the v2 evaluator.
    """
    rng = np.random.default_rng(seed+block)
    full, tail = divmod(length, block)
    starts = rng.integers(0, length-block+1, size=(draws, full+bool(tail)))
    weights = csr_matrix((np.ones(draws*full), starts[:, :full].ravel(),
                          np.arange(draws+1)*full), shape=(draws, length-block+1))

    def total(prefix):
        result = weights @ (prefix[block:length+1] - prefix[:length-block+1])
        if tail:
            ix = starts[:, -1]
            result += prefix[ix+tail] - prefix[ix]
        return result

    result = np.empty(sums.shape[1])
    for start in range(0, len(result), 256):
        sl = slice(start, start+256)
        means = total(sums[:, sl]) / total(counts[:, sl])
        result[sl] = np.quantile(means, 0.025, axis=0, overwrite_input=True)
    return result


def _curve(centered, counts, flags, lengths, block, paths, draws, delta,
           event_gap, min_events, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, block, 3]))
    starts = rng.integers(0, len(flags)-block+1,
                          size=(math.ceil(lengths[-1]/block), paths))
    indices = (starts[:, None, :] + np.arange(block)[None, :, None]).reshape(-1, paths)[:lengths[-1]]
    # Each length uses the same path prefixes. Never condition on realized A/B.
    sums = _prefix(centered, indices)
    sizes = _prefix(counts, indices)
    events = list(_episodes(flags[indices], lengths, event_gap))
    del indices
    curve = []
    for length, episodes in zip(lengths, events):
        lo = _inner_lower(sums, sizes, length, block, draws, seed)
        point = sums[length] / sizes[length]
        # A constant per-row shift translates EVERY paired bootstrap mean
        # and its percentile by exactly delta, even with unequal day sizes.
        reject_null, detect = lo > 0, lo + delta > 0
        practical = point >= 0  # (point + delta) >= delta under the alternative
        size, power = float(np.mean(reject_null)), float(np.mean(detect))
        expected = float(np.mean(episodes))
        curve.append({
            "days": length,
            "false_positive_rate": size, "power": power,
            "expected_nonoverlapping_events": expected,
            "probability_enough_events": float(np.mean(episodes >= min_events)),
            "probability_point_ge_delta_under_delta": float(np.mean(practical)),
            "probability_point_ge_delta_under_null": float(np.mean(point >= delta)),
            "probability_ci_and_point_under_delta": float(np.mean(detect & practical)),
            "passes": size <= .05 and power >= .80 and expected >= min_events,
        })
    return curve


def plan_power(predictions, *, blocks=(20, 40, 60), paths=2000, draws=2000,
               delta=.001, start_days=630, step_days=63, max_days=2520,
               event_gap=20, min_events=30, min_dev_blocks=10, min_dev_events=5,
               seed=20261210):
    """Return a JSON-safe plan; A and B each need the same locked length.

    Use defaults for research. Reduced simulation sizes are for tests only.
    Rows must be from the same development forecast pairs that will be
    compared out of sample. Resolve A/B phase boundaries BEFORE calling.
    """
    blocks = tuple(blocks)
    settings = (*blocks, paths, draws, start_days, step_days, max_days, event_gap,
                min_events, min_dev_blocks, min_dev_events)
    if (not blocks or any(type(v) is not int or v < 1 for v in settings)
            or len(set(blocks)) != len(blocks) or start_days < 2*max(blocks)
            or start_days > max_days or min_dev_blocks < 2 or not 0 < delta < 1
            or type(seed) is not int or seed < 0):
        raise ValueError("invalid simulation design")
    lengths = list(range(start_days, max_days+1, step_days))
    sums, sizes, flags = _days(predictions)
    n = len(flags)
    dev_events = int(next(_episodes(flags[:, None], [n], event_gap))[0]) if n else 0
    mean = float(math.fsum(sums)/sizes.sum()) if n else None
    result = {
        "status": "insufficient_development_data", "a_days": None, "b_days": None,
        "development": {"effective_days": n, "asset_days": int(sizes.sum()),
                        "nonoverlapping_events": dev_events, "delta_brier": mean},
        "design": {"blocks": list(blocks), "paths": paths, "draws": draws,
                   "delta": delta, "seed": seed, "min_events": min_events,
                   "min_dev_events": min_dev_events, "min_dev_blocks": min_dev_blocks,
                   "event_gap": event_gap, "start_days": start_days, "step_days": step_days,
                   "max_days": max_days, "max_size": .05, "min_power": .80,
                   "lower_quantile": .025},
        "by_block": {}, "reasons": [],
        "limitations": [
            "Development-only planning; caller must isolate all blind observations.",
            "Row-weighted centered loss differential, paired moving blocks, fixed inner seed per block.",
            "Assumes transportable dependence and event frequency; no refitting or regime simulation.",
            "Marginal power per block and phase, not joint two-phase replication or practical-effect power.",
            "Non-overlap is not independence. Expected event counts do not replace actual phase gates.",
        ],
    }
    if n < min_dev_blocks*max(blocks):
        result["reasons"].append("too_few_development_days")
    if dev_events < min_dev_events or np.count_nonzero(~flags) < min_dev_events:
        result["reasons"].append("insufficient_event_or_nonevent_support")
    if n and np.ptp(sums/sizes) <= 1e-14:
        result["reasons"].append("degenerate_day_loss_differential")
    if result["reasons"]:
        return result
    centered = sums - mean*sizes
    common = set(lengths)
    for block in blocks:
        curve = _curve(centered, sizes, flags, lengths, block, paths, draws, delta,
                       event_gap, min_events, seed)
        passing = [r["days"] for r in curve if r["passes"]]
        result["by_block"][str(block)] = {
            "first_passing_days": passing[0] if passing else None, "curve": curve}
        common.intersection_update(passing)
    if not common:
        result["status"] = "no_common_length_within_cap"
        result["reasons"].append("no_length_passes_every_block")
    else:
        result.update(status="planned", a_days=min(common), b_days=min(common))
    return result
