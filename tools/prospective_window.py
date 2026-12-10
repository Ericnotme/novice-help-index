#!/usr/bin/env python3
"""Record immutable window coverage; proxy aggregates never become primary inputs."""
import argparse
import json
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("Asia/Shanghai")
START = date(2026, 12, 10)
ASSETS = ("510050.SH","510300.SH","510500.SH","512100.SH","159915.SZ")
WINDOWS = {"early":(8,9),"late":(20,21)}
DENSITY_START=(START,"late")
DENSITY_END=(date(2026,12,17),"early")

def write_once(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")

def record_status(root, day, pool, reason):
    path = root/"xhs-status"/day.isoformat()/(pool+".json")
    if not path.exists():
        start,end=WINDOWS[pool]
        write_once(path,{"schema":"xhs_primary_status_v1","date_beijing":day.isoformat(),"pool":pool,
                         "window_start":datetime.combine(day,time(start),TZ).isoformat(),
                         "window_end":datetime.combine(day,time(end),TZ).isoformat(),
                         "recorded_at":datetime.now(TZ).isoformat(),
                         "data_kind":"primary_xhs_status_only","complete":False,
                         "failure_reason":reason,
                         "assets":{a:{"eligible_authors":None,"novice_authors":None,"purity":None} for a in ASSETS},
                         "main_h2_eligible":False})
    return path

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True)
    p.add_argument("--pool",choices=WINDOWS,required=True)
    p.add_argument("--root",type=Path,default=ROOT/"data/prospective")
    p.add_argument("--calibration",action="store_true")
    p.add_argument("--status-only",action="store_true")
    a=p.parse_args(argv)
    day=date.fromisoformat(a.date)
    now=datetime.now(TZ)
    if day<START or day>now.date():
        p.error("date outside registered prospective period")
    if day==START and a.pool=="early" and not (a.calibration or a.status_only):
        p.error("first day morning is calibration only")
    if now<datetime.combine(day,time(WINDOWS[a.pool][1]),TZ):
        p.error("window not closed")
    reason="missed_before_protocol_launch" if day==START and a.pool=="early" else "no_authorized_fixed_window_source"
    record_status(a.root,day,a.pool,reason)
    if a.status_only:
        return 0
    if not a.calibration and not (DENSITY_START <= (day,a.pool) <= DENSITY_END):
        print("Seven-day low-density feasibility pilot ended; primary source remains blocked. No proxy capture.")
        return 0
    suffix=a.pool+("-calibration" if a.calibration else "")+".json"
    path=a.root/"jetstream"/day.isoformat()/suffix
    if path.exists():
        print("Frozen window already recorded; skipping");return 0
    args=[sys.executable,str(ROOT/"collect_jetstream_proxy.py"),"--date",a.date,"--pool",a.pool,"--out",str(path),"--max-seconds","60","--span-minutes","5"]
    if a.calibration:args.append("--calibration")
    try:
        r=subprocess.run(args,cwd=ROOT,timeout=120)
    except subprocess.TimeoutExpired:
        r=None
    if not path.exists():
        # Failure before the collector could write: explicit status, never a fake zero.
        write_once(path,{"schema":"jetstream_proxy_status_v1","data_kind":"third_party_prospective_proxy",
                         "run_kind":"calibration" if a.calibration else "prospective_proxy",
                         "main_h2_eligible":False,"date_beijing":a.date,"pool":a.pool,
                         "requested_span_minutes":5,"sampling_protocol":"jetstream_density_subwindow_5m_v1",
                         "capture_finished_at":datetime.now(TZ).isoformat(),"coverage":"incomplete",
                         "complete_proxy_window":False,"failure_reason":"collector_failed_before_evidence",
                         "event_n":None,"exact_code_han_sample":None})
    if r is not None and r.returncode not in (0,2):
        print("Collection failed; see recorded coverage status.")
    return 0  # record failure as evidence; do not relabel it success.

if __name__=="__main__":
    raise SystemExit(main())
