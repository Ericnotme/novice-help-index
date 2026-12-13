"""Run frozen v2 on explicitly supplied private raw sources; never fetch or infer missing data."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def call(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None, *, prepare_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path, help="private source directory")
    p.add_argument("--out", required=True, type=Path, help="separate private or ignored output directory")
    p.add_argument("--config", type=Path, default=ROOT / "config/protocol-v2.json")
    a = p.parse_args(argv)
    inp, out, cfg = a.inputs.resolve(), a.out.resolve(), a.config.resolve()
    if out == inp or inp in out.parents or out in inp.parents:
        p.error("Keep input and output directories separate; never overwrite source files")
    # Never accidentally put real intermediate content into the public Git tree.
    if ROOT in out.parents and out.relative_to(ROOT).parts[0] not in {"private", "build", "run"}:
        p.error("Output inside repository must be under ignored private/, build/, or run/")
    if ROOT in inp.parents and inp.relative_to(ROOT).parts[0] != "private":
        p.error("Inputs inside repository must be under ignored private/")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Output directory must be empty; use a new immutable run directory")
    names = dict(export="export.csv", captures="captures.csv", controls="controls-v2.csv",
                 prices="prices-v2.csv", calendar="calendar-v2.csv", label_audit="label-audit.json")
    files = {k:inp/v for k,v in names.items()}
    mfile = inp/"manifest-v2.json"
    missing = [k for k,f in {**files, "manifest":mfile}.items() if not f.is_file()]
    if missing:
        write_json(out/"source-status.json", {"status":"source_blocked","missing_inputs":missing,
                   "matured_predictions":0, "primary_delta_brier":None,
                   "reason":"No predictions were generated. Missing source data are not zero values."})
        print("source_blocked:", ", ".join(missing))
        return 2
    manifest = read_json(mfile)
    if manifest.get("dataset_type") != "real":
        p.error("This raw-source command is for real data only; use explicit synthetic testing tools")
    protocol = read_json(cfg)
    if manifest.get("classifier_version") != protocol.get("classifier_version"):
        p.error("Classifier version mismatch")
    meta = manifest.get("files", {})
    for k,path in files.items():
        record = meta.get(k, {})
        if (record.get("sha256") != digest(path) or record.get("authorized") is not True
                or record.get("point_in_time") is not True or not record.get("source")
                or not record.get("evidence")):
            p.error(f"Missing, altered, or unaudited provenance for {k}")
    for k in ("export","captures"):
        if meta[k].get("fixed_window") is not True:
            p.error(f"{k}: require fixed-window evidence")
    if meta["prices"].get("point_in_time_adjustment") is not True or meta["calendar"].get("full_market_sessions") is not True:
        p.error("Requires point-in-time price adjustment and complete market sessions")
    v1 = read_json(ROOT/"config/pilot-cn-etf.json")
    if (protocol["assets"] != v1["assets"] or protocol["windows"] != v1["windows"]
            or protocol["pools"] != list(v1["pools"])):
        p.error("The v2 CN pilot must match the frozen v1 universe and windows")
    # Source capture/post times are independently checked by the v1 prep module.
    panel = out/"raw-panel"
    call("prepare_panel.py", "--config", ROOT/"config/pilot-cn-etf.json",
         "--export", files["export"], "--captures", files["captures"], "--out", panel)
    idx = out/"index.csv"
    call("v2_index.py", "--config", ROOT/"config/pilot-cn-etf.json",
         "--posts", panel/"posts.csv", "--coverage", panel/"coverage.csv", "--out", idx)
    # Bind derived index to exact private-source manifest and prepared inputs.
    index_provenance = {"sha256":digest(idx), "source":"v2_index.py from authorized fixed-window export",
        "authorized":True,"point_in_time":True,"fixed_window":True,
        "classifier_version":protocol["classifier_version"],
        "evidence":"derived locally from hash-verified export/captures; see source manifest and prepare_panel audit",
        "raw_export_sha256":digest(files["export"]), "raw_captures_sha256":digest(files["captures"])}
    derived = {**manifest,"files":{**meta,"index":index_provenance},
               "source_manifest_sha256":digest(mfile)}
    write_json(out/"derived-manifest.json",derived)
    call("v2_dataset.py","--config",cfg,"--manifest",out/"derived-manifest.json",
         "--index",idx,"--captures",files["captures"],"--controls",files["controls"],
         "--prices",files["prices"],"--calendar",files["calendar"],
         "--label-audit",files["label_audit"],"--out",out/"prepared")
    if prepare_only:  # v3 consumes the audited panel without running a second evaluation.
        return 0
    call("evaluate_incremental.py","--panel",out/"prepared/panel.csv","--audit",
         out/"prepared/audit.json","--out-dir",out/"evaluation")
    call("v2_alerts.py","--predictions",out/"evaluation/predictions.csv","--evaluation",
         out/"evaluation/evaluation.json","--index",idx,"--audit",out/"prepared/audit.json",
         "--calendar",files["calendar"],"--out",out/"alerts.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
