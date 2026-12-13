"""Paired Brier comparisons with market-session block inference for v3."""

import numpy as np


def holm15(p_values: list[float | None]) -> list[float | None]:
    """Holm adjustment. Untestable hypotheses occupy their slots as p=1."""
    if len(p_values) > 15:
        raise ValueError("The registered family contains 15 hypotheses")
    adjusted = [None] * len(p_values)
    ranked = []
    for j, p in enumerate(p_values):
        if p is not None:
            if not 0 <= p <= 1:
                raise ValueError("Invalid p-value")
            ranked.append((float(p), j))
    upper = 0.
    for rank, (p, j) in enumerate(sorted(ranked)):
        upper = max(upper, min(1., (15 - rank) * p))
        adjusted[j] = upper
    return adjusted


def _events(sessions, horizon):
    """Count at most one episode per market, then skip overlapping windows."""
    last, total = None, 0
    for i in sorted(set(sessions)):
        if last is None or i - last >= horizon:
            last, total = i, total + 1
    return total


def _bootstrap(group, losses, delta, draws, seed):
    # Each sampled block retains its whole cross-section. Weight by the number
    # of observations, not by the number of blocks (which may vary in size).
    counts = np.bincount(group)
    totals = np.bincount(group, weights=losses)
    rng = np.random.default_rng(seed)
    dist = np.empty(draws)
    for start in range(0, draws, 128):
        batch = dist[start:start + 128]
        sample = rng.integers(len(counts), size=(len(batch), len(counts)))
        batch[:] = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
    if np.ptp(dist) <= 1e-14:
        return None, None, "degenerate_block_distribution"
    # Percentile interval; impose the null by centering the simulated differences.
    ci = np.quantile(dist, [.025, .975]).tolist()
    exceed = int(np.sum(np.abs(dist - delta) >= abs(delta)))
    return ci, (exceed + 1) / (draws + 1), None


def infer(predictions, horizon, cfg, formal, *, lower_only=False):
    """Return level, growth and divergence increments on the same scored rows.

    Blocks start at the first paired session. Missing dates never shorten a
    block. Partial blocks contribute to the point estimate and resampling,
    but only complete blocks count toward the inference threshold.
    """
    opts = cfg["inference"]
    if horizon <= 0 or opts["draws"] < 1:
        raise ValueError("Invalid horizon or bootstrap draws")
    models = ("base", "level", "growth", "divergence")
    if lower_only:
        models = models[:-1]
    seen, scored, probs = set(), [], []
    for r in predictions:
        if r["y"] is None:
            continue
        p = [r["p_" + m] for m in models]
        if all(v is None for v in p):
            continue
        if any(v is None or not 0 <= v <= 1 for v in p):
            raise ValueError("Paired comparisons require complete valid probabilities")
        if any(r[k] not in (0, 1) for k in ("y", "rise", "no_high", "divergence")):
            raise ValueError("Expected binary flags")
        if r["divergence"] != r["rise"] * r["no_high"]:
            raise ValueError("Divergence must be the joint condition")
        key = (r["i"], r["asset"])
        if key in seen:
            raise ValueError("Duplicate asset-session pair")
        seen.add(key)
        scored.append(r)
        probs.append(p)

    indices = np.array([r["i"] for r in scored], dtype=int)
    # Group on exchange-session indices before compressing empty blocks.
    days = np.unique(indices)
    groups = (indices - indices.min()) // horizon if scored else indices
    _, group = np.unique(groups, return_inverse=True)
    blocks = 0
    if scored:
        _, sizes = np.unique((days - days[0]) // horizon, return_counts=True)
        blocks = int(np.sum(sizes == horizon))
    events = _events((r["i"] for r in scored if r["y"]), horizon)
    div_events = _events((r["i"] for r in scored if r["divergence"]), horizon)
    cells = {(int(r["rise"]), int(r["no_high"])) for r in scored}
    reasons = []
    if not scored:
        reasons.append("no_paired_scores")
    if not formal:
        reasons.append("proxy_only")
    if blocks < max(10, opts["min_blocks"]):
        reasons.append("insufficient_complete_blocks")
    if events < opts["min_events"]:
        reasons.append("insufficient_downside_events")

    out = {}
    if scored:
        y = np.array([r["y"] for r in scored], dtype=float)
        squared = (np.asarray(probs, dtype=float) - y[:, None]) ** 2
    for j, model in enumerate(models[1:]):
        blocked = reasons.copy()
        if model == "divergence":
            if div_events < opts["min_events"]:
                blocked.append("insufficient_divergence_events")
            if scored and ((1, 1) not in cells or len(cells) == 1):
                blocked.append("constant_divergence")
            if scored and (1, 0) not in cells:
                blocked.append("no_rise_with_breakout")
            # For [1, rise, no_high, rise*no_high] all four cells must occur.
            if scored and len(cells) < 4:
                blocked.append("collinear_interaction")
        before = after = delta = ci = p_raw = None
        if scored:
            before, after = map(float, squared[:, j:j+2].mean(axis=0))
            delta = before - after
            if not blocked:
                ci, p_raw, reason = _bootstrap(group, squared[:, j] - squared[:, j+1],
                                               delta, opts["draws"], cfg["model"]["seed"] + horizon)
                if reason:
                    blocked.append(reason)
        out[model] = dict(n=len(scored), n_dates=len(days), blocks=blocks,
                          events=events, divergence_events=div_events,
                          brier_before=before, brier_after=after, delta_brier=delta,
                          ci95=ci, p_raw=p_raw, reason="|".join(blocked) or None)
    return out
