"""Run only the development study from authorized, private, time-stamped inputs."""
import argparse
import csv
from datetime import date, datetime
from pathlib import Path
import re

from evaluate_incremental import EXPECTED_CN_CONTROLS
from evaluate_incremental_v3 import NET, evaluate
import run_v2
from run_v2 import ROOT, digest, read_json, write_json
from v2_dataset import stamp
from v3_power import plan_power

CONFIG = ROOT / "config/protocol-v3-incremental.json"
FILES = ["export.csv", "captures.csv", "controls-v2.csv", "prices-v2.csv",
         "calendar-v2.csv", "label-audit.json", "manifest-v2.json"]


def check_reviews(document, classifier):
    reviews = document.get("audits", [document])
    if not reviews:
        raise ValueError("no label reviews")
    seen = set()
    for a in reviews:
        key = (a["classifier_version"], date.fromisoformat(a["review_date"]))
        if key in seen:
            raise ValueError("ambiguous same-day reviews")
        seen.add(key)
        if a.get("eligible_for_real_gate") is not True or key[0] != classifier:
            continue  # Keep failed/outdated reviews visible to the v2 freshness gate.
        if (a.get("dataset_kind") != "real" or a.get("statistical_pass") is not True
                or a.get("reasons") != [] or a.get("missing_attestations") != []
                or not re.fullmatch("[0-9a-f]{64}", a.get("key_sha256", ""))
                or not date.fromisoformat(a["holdout_start"]) <= date.fromisoformat(a["holdout_end"]) <= key[1]
                or not 500 <= a["holdout_sample_n"] <= a["frame_n"]
                or not .70 <= float(a["weighted_kappa"]) <= 1):
            raise ValueError("inconsistent or incomplete held-out review")
        for name in ("novice", "promotion"):
            m = a["metrics"][name]
            if (not .85 <= float(m["precision"]) <= 1 or not .75 <= float(m["recall"]) <= 1
                    or min(m["actual_count"], m["predicted_count"]) < 20):
                raise ValueError("insufficient independent label quality")


def check_input(inp, cfg):
    manifest = read_json(inp / "manifest-v2.json")
    if manifest.get("study_phase") != "development" or manifest.get("platform") != "xhs":
        raise ValueError("only development XHS inputs allowed, never confirmation data or proxies")
    if manifest.get("protocol_sha256") != digest(CONFIG):
        raise ValueError("unbound or changed v3 configuration")
    if set(cfg["controls"]) != EXPECTED_CN_CONTROLS | {NET} or list(cfg["controls"])[-1] != NET:
        raise ValueError("unexpected comparison controls")
    if not manifest.get("net_sentiment_method") or not manifest.get("net_sentiment_evidence"):
        raise ValueError("document the separate same-source sentiment measurement")
    cutoff = stamp(manifest["as_of"])
    if cutoff > datetime.now(cutoff.tzinfo):
        raise ValueError("future development cutoff")
    check_reviews(read_json(inp / "label-audit.json"), cfg["classifier_version"])
    with (inp / "controls-v2.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("ingested_at") or not r.get("published_at"):
                raise ValueError("requires actual ingestion and publication times")
            if stamp(r["ingested_at"]) < stamp(r["published_at"]):
                raise ValueError("ingestion before release")
            if r["feature"] == NET and r["value"] and not -1 <= float(r["value"]) <= 1:
                raise ValueError("net sentiment outside [-1,1]")
    return cutoff


def blocked(out, reasons):
    result = {"protocol": "v3", "status": "source_blocked", "stage": "development",
              "missing_or_blocked": reasons, "matured_predictions": 0,
              "primary_delta_brier": None, "interval_95": None,
              "independent_value_established": False, "trading_enabled": False,
              "power": plan_power([]), "protocol_sha256": digest(CONFIG)}
    write_json(out / "report.json", result)
    print("source_blocked", reasons)
    return 2


def run(inp, out):
    cfg = read_json(CONFIG)
    inp, out = inp.resolve(), out.resolve()
    if inp == out or inp in out.parents or out in inp.parents:
        raise ValueError("use separate input and output locations")
    for directory, allowed in ((inp, {"private"}), (out, {"private", "build", "run"})):
        if directory == ROOT or (ROOT in directory.parents and directory.relative_to(ROOT).parts[0] not in allowed):
            raise ValueError("keep source materials and outputs private")
    out.mkdir(parents=True, exist_ok=False)
    missing = [f for f in FILES if not (inp / f).is_file()]
    if missing:
        return blocked(out, missing)
    cutoff = check_input(inp, cfg)
    source = out / "source"
    rc = run_v2.main(["--inputs", str(inp), "--out", str(source), "--config", str(CONFIG)],
                     prepare_only=True)
    if rc:
        return blocked(out, ["preparation_failed"])
    ap = source / "prepared/audit.json"
    panel = source / "prepared/panel.csv"
    audit = read_json(ap)
    if audit["status"] != "prepared" or audit["blockers"]:
        return blocked(out, audit["blockers"] or ["not_prepared"])
    if (audit.get("dataset_type") != "real" or audit["panel_sha256"] != digest(panel)
            or audit["manifest_sha256"] != digest(source / "derived-manifest.json")
            or audit["config_sha256"] != digest(CONFIG) or stamp(audit["as_of"]) != cutoff
            or audit["controls"] != list(cfg["controls"]) or audit["horizon"] != 20
            or audit["loss_threshold"] != .10):
        raise ValueError("invalid prepared development panel")
    with panel.open(encoding="utf-8-sig", newline="") as fp:
        report, ledgers = evaluate(csv.DictReader(fp), audit["controls"], as_of=cutoff)
    report.update(stage="development", as_of=cutoff.isoformat(), protocol_sha256=digest(CONFIG),
                  panel_sha256=digest(panel), audit_sha256=digest(ap), controls=audit["controls"],
                  primary_delta_brier=report["standard"]["contrasts"]["primary"]["delta_brier"],
                  matured_predictions=report["standard"]["matured_n"])
    report["power"] = plan_power([p for p in ledgers["standard"] if p["y"] is not None])
    for key, rows in ledgers.items():
        predictions, labels = [], []
        for row in rows:
            predictions.append({k: v for k, v in row.items() if k not in ("label_due_at", "label_reason", "y")})
            labels.append({k: row[k] for k in ("asset", "trade_date", "label_due_at", "label_reason", "y")})
        for tag, values in (("forecasts", predictions), ("outcomes", labels)):
            path = out / (key + "-" + tag + ".json")
            write_json(path, values)
            report[key][tag + "_sha256"] = digest(path)
    write_json(out / "report.json", report)
    print(report["status"], report["matured_predictions"])
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    return run(args.inputs, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
