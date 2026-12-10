"""Summarize public aggregate-only proxy readiness; no forecast on inadequate data."""
import argparse
import json
from collections import Counter
from pathlib import Path

def summarize(root):
    primary = [json.loads(p.read_text()) for p in sorted((root/"xhs-status").glob("*/*.json"))]
    rows = [json.loads(p.read_text()) for p in sorted((root/"jetstream").glob("*/*.json"))]
    # Data type and protocol strictly separated; morning calibration never included.
    proxy=[r for r in rows if r.get("data_kind")=="third_party_prospective_proxy"
           and r.get("run_kind")=="prospective_proxy" and r.get("main_h2_eligible") is False
           and r.get("requested_span_minutes")==5 and r.get("sampling_protocol")=="jetstream_density_subwindow_5m_v1"]
    completed=[r for r in proxy if r.get("complete_proxy_window") is True]
    counts=Counter()
    per_day={}
    for r in completed:
        assets=r.get("exact_code_han_sample") or {}
        for a,d in assets.items():
            if d.get("denominator_gate") is True:
                counts[a]+=1
                per_day.setdefault((r["date_beijing"],a),set()).add(r["pool"])
    both=Counter(a for (_,a),pools in per_day.items() if pools=={"early","late"})
    result={"primary_status":"source_blocked" if not any(r.get("main_h2_eligible") for r in primary) else "needs_private_source_verification",
            "primary_window_status_records":len(primary),"primary_complete_windows":sum(r.get("complete") is True for r in primary),
            "primary_reasons":dict(Counter(r.get("failure_reason","unknown") for r in primary)),
            "calibration_windows":sum(r.get("run_kind")=="calibration" for r in rows),
            "proxy_5min_attempted":len(proxy),"proxy_5min_complete":len(completed),
            "proxy_5min_failures":dict(Counter(r.get("failure_reason") or "unknown" for r in proxy if not r.get("complete_proxy_window"))),
            "eligible_windows_by_asset":dict(counts),"both_windows_eligible_asset_days":dict(both),
            "density_pilot_target_windows":14,
            "proxy_status":"density_only_insufficient_for_prediction",
            "primary_prediction_status":"not_evaluable_without_admissible_source_and_mature_labels",
            "primary_delta_brier":None,
            "next_gate":"source authorization, true fixed windows, independent labels and 19 point-in-time controls; then 252 training sessions and matured outcomes"}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("data/prospective"))
    a=p.parse_args();print(json.dumps(summarize(a.root),indent=2,ensure_ascii=False))
