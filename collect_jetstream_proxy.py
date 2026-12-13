"""Fixed-hour AT Protocol Jetstream aggregate calibration/prospective proxy only.

No raw event, text, account identifier, or hashed identifier is written to disk.
Use the officially exposed public live-tail timestamp cursor (36 hour lookback).
A completed calibrated window is not proof of comparable XHS coverage nor H2.
"""
from __future__ import annotations
import argparse
import asyncio
import datetime as dt
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.parse import urlencode
from collections import Counter
from index_pipeline import Copies
from v2_labels import classify, CLASSIFIER_VERSION

CN = dt.timezone(dt.timedelta(hours=8))
UTC = dt.timezone.utc
BASE = "wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents"
ASSETS = {
    "510050.SH": "510050", "510300.SH": "510300", "510500.SH": "510500",
    "512100.SH": "512100", "159915.SZ": "159915",
}
ALIAS = {
    "510050.SH": ("上证50ETF","上证50 ETF","上证50"),
    "510300.SH": ("沪深300ETF","沪深300 ETF","沪深300"),
    "510500.SH": ("中证500ETF","中证500 ETF","中证500"),
    "512100.SH": ("中证1000ETF","中证1000 ETF","中证1000"),
    "159915.SZ": ("创业板ETF","创业板 ETF"), # no broad 创业板
}
PAT = {a: re.compile(r"(?<![0-9])"+c+r"(?![0-9])") for a,c in ASSETS.items()}
HAN = re.compile(r"[\u3400-\u9fff]")
LABELS = ("novice","ordinary","ambiguous","promotion","tutorial","professional","off_topic","uncertain")

def iso(ts):
    return ts.astimezone(UTC).isoformat().replace("+00:00","Z")
def stamp(s):
    try:
        d = dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    except Exception:
        raise ValueError("malformed timestamp") from None
    if d.tzinfo is None:
        raise ValueError("timestamp offset required")
    return d.astimezone(UTC)
def bounds(date,pool,span_minutes=60):
    day = dt.date.fromisoformat(date)
    if date!=day.isoformat() or pool not in ("early","late") or span_minutes not in (5,60):
        raise ValueError("invalid date/window")
    start=dt.datetime.combine(day,dt.time(8 if pool=="early" else 20), CN).astimezone(UTC)
    return start,start+dt.timedelta(minutes=span_minutes)

class Capture:
    def __init__(self,start,end,max_gap=120):
        self.start,self.end=start,end
        self.max_gap=max_gap
        self.first=self.last=None
        self.first_seq=self.last_seq=None
        self.event_n=0
        self.in_window=Counter()
        self.salt=os.urandom(32)
        self.stats={a: Counter() for a in ASSETS}
        self.alias_stats={a: Counter() for a in ASSETS}
        self.author_seen={a:set() for a in ASSETS}
        self.alias_seen={a:set() for a in ASSETS}
        self.copies={a:Copies() for a in ASSETS}
        self.alias_copies={a:Copies() for a in ASSETS}
        self.finished=False
        self.error=None

    def _counts(self, a, text, digest, stats, seen, copies):
        c=stats[a]; c["matched_posts"]+=1
        if copies[a].repeated(text):
            c["duplicate"]+=1
            return
        r=classify(text,a)
        if r.label not in LABELS: raise ValueError("invalid classifier label")
        c["label_"+r.label]+=1
        if not r.eligible: return
        if digest in seen[a]:
            c["author_cap"]+=1
            return
        seen[a].add(digest)
        c["eligible_authors"]+=1
        c["novice_authors"]+=int(r.label=="novice")
        c["fomo_authors"]+=int(r.direction=="fomo")
        c["panic_authors"]+=int(r.direction=="panic")

    def feed(self,event):
        """Consume one decoded frame and return True on witnessed end boundary."""
        if self.finished: raise ValueError("capture already completed")
        p=event.get("payload")
        if event.get("$type")!="message" or not isinstance(p,dict):
            raise ValueError("malformed or non-message event")
        t=stamp(p["time"]); seq=p["seq"]
        if not isinstance(seq,int) or isinstance(seq,bool) or seq<0:
            raise ValueError("invalid sequence")
        if self.last is not None:
            if self.last>t or seq<=self.last_seq:
                raise ValueError("nonmonotonic or repeated event")
            if (t-self.last).total_seconds()>self.max_gap:
                raise ValueError("excessive temporal event gap")
        if self.first is None:
            self.first=t;self.first_seq=seq
            if t>self.start or t<self.start-dt.timedelta(seconds=120):
                raise ValueError("missing start-boundary witness")
        self.last=t;self.last_seq=seq; self.event_n+=1
        if (p.get("collection")!="app.bsky.feed.post" or
                p.get("$type")!="network.bsky.jetstream.subscribeEvents#commit"):
            raise ValueError("unexpected stream collection or kind")
        op=p.get("operation")
        if op not in ("create","update","delete"):
            raise ValueError("unexpected operation")
        if t>=self.end:
            self.finished=True
            return True
        if t<self.start: return False
        self.in_window[op]+=1
        if op!="create": return False
        # Event time is relay time, not the untrusted author's createdAt.
        r=p.get("record")
        if not isinstance(r,dict) or not isinstance(r.get("text"),str):
            raise ValueError("creation missing text")
        text=unicodedata.normalize("NFKC",r["text"])
        if not HAN.search(text): return False
        self.in_window["han_text_creates"]+=1
        # Ephemeral keyed account digest only, never persisted. No cross-window linkage.
        did=p.get("did"); rkey=p.get("rkey")
        if not isinstance(did,str) or not did or not isinstance(rkey,str) or not rkey:
            raise ValueError("missing account or post key")
        digest=hmac.new(self.salt,did.encode(),hashlib.sha256).digest()
        for a,pat in PAT.items():
            exact=bool(pat.search(text))
            if exact: self._counts(a,text,digest,self.stats,self.author_seen,self.copies)
            # Alias-only is an exploratory density estimate, not part of frozen primary code sample.
            if not exact and any(s in text for s in ALIAS[a]):
                self._counts(a,text,digest,self.alias_stats,self.alias_seen,self.alias_copies)
        return False

    def result(self,date,pool,calibration,elapsed,bytes_n,error=None, capture_started_at=None, capture_finished_at=None):
        complete=self.finished and not error and self.first is not None and self.first<=self.start and self.last>=self.end
        def display(stats):
            out={}
            for a,c in stats.items():
                n=c["eligible_authors"]; h=c["novice_authors"]
                # Suppress an entire small-category decomposition rather than allow
                # exact small positives to be recovered by subtracting from totals.
                def show(v):
                    return int(v) if v==0 or v>=5 else None
                measures=("duplicate","author_cap","eligible_authors","novice_authors","fomo_authors","panic_authors")
                small = any(0<c[k]<5 for k in measures)
                label_values=[c["label_"+label] for label in LABELS]
                label_safe=not any(0<v<5 for v in label_values)
                matched=c["matched_posts"]
                out[a]={
                    "matched_posts":show(matched),
                    "matched_count_band":"zero" if matched==0 else "lt5_suppressed" if matched<5 else "ge5",
                    **{k:(None if small else show(c[k])) for k in measures},
                    "label_counts":{label:show(c["label_"+label]) for label in LABELS} if label_safe and not small else None,
                    "descriptive_purity":h/n if complete and n>=30 and h>=5 and n-h>=5 else None,
                    "denominator_gate": bool(complete and n>=30),
                    "privacy_suppression":bool(small or not label_safe or 0<matched<5 or (n>=30 and (h<5 or n-h<5))),
                }
            return out
        # No metric from a partially observed window is an index observation.
        return {
            "schema":"jetstream_proxy_window_v1","data_kind":"third_party_prospective_proxy",
            "requested_span_minutes":int((self.end-self.start).total_seconds()/60),
            "sampling_protocol":"jetstream_density_subwindow_5m_v1" if self.end-self.start==dt.timedelta(minutes=5) else "jetstream_full_hour_calibration_v1",
            "run_kind":"calibration" if calibration else "prospective_proxy",
            "main_h2_eligible":False,"source":"Bluesky AT Protocol official Jetstream v2 public live-tail replay",
            "source_docs":"https://bsky.network/docs/jetstream/",
            "endpoint":BASE,"classifier_version":CLASSIFIER_VERSION, "date_beijing":date,"pool":pool,
            "window_start_utc":iso(self.start),"window_end_utc":iso(self.end),
            "first_event_at":iso(self.first) if self.first else None,
            "last_event_at":iso(self.last) if self.last else None,
            "first_seq":self.first_seq,"last_seq":self.last_seq,
            "coverage":"observed_stream_bracketed" if complete else "incomplete",
            "complete_proxy_window":bool(complete),"failure_reason":error,
            "event_n":self.event_n,"window_counts":dict(self.in_window),
            "capture_started_at_utc":iso(capture_started_at) if capture_started_at else None,
            "capture_finished_at_utc":iso(capture_finished_at) if capture_finished_at else None,
            "wall_duration_seconds":round(elapsed,3),"decoded_frame_payload_bytes":bytes_n,
            "exact_code_han_sample":display(self.stats),"alias_only_exploratory_sample":display(self.alias_stats),
            "limitations":["No proof of upstream firehose completeness beyond successful ordered bracketed stream",
              "Bluesky user population differs from XHS; not a mainland retail sample",
              "Chinese Han character + code is a lexical filter; numeric collisions possible",
              "Uses relay event time and create events; not a final surviving-post snapshot",
              "One eligible author per asset/window; no author identifier or cross-window linking retained",
              "Small cell decompositions suppressed; null counts are unknown publicly, not zero",
              "Alias-only sample exploratory and not mixed into exact-code metrics",
              "Rules not independently validated on Bluesky; no real-main signal or prediction"],
        }

async def capture(date,pool,calibration=False,max_seconds=180,max_events=350000,max_bytes=350*1024*1024,span_minutes=60):
    import websockets
    start,end=bounds(date,pool,span_minutes)
    if span_minutes==5:
        max_events=min(max_events,100000);max_bytes=min(max_bytes,160*1024*1024);max_seconds=min(max_seconds,60)
    c=Capture(start,end)
    beginning=time.monotonic(); bytes_n=0; error=None
    now=dt.datetime.now(UTC)
    if not calibration and span_minutes!=5:
        error="full_hour_not_active_prospective_protocol"
    elif not calibration and (date<"2026-12-10" or (date=="2026-12-10" and pool!="late")):
        error="before_prospective_preregistration"
    elif not calibration and now.astimezone(CN).date().isoformat()!=date:
        error="not_same_beijing_date"
    elif end>now:
        error="window_not_closed"
    elif now-start>dt.timedelta(hours=35):
        # conservative cap; official docs say 36h lookback
        error="outside_live_lookback"
    else:
        cursor=int((start.timestamp()-5)*1_000_000)
        uri=BASE+"?"+urlencode({"collections":"app.bsky.feed.post","kinds":"commit","cursor":cursor})
        async def get_events():
            nonlocal bytes_n
            async with websockets.connect(uri,subprotocols=["xrpc.v1.json"],open_timeout=10,max_size=1_000_000) as ws:
                if ws.subprotocol!="xrpc.v1.json":
                    raise ValueError("negotiated subprotocol mismatch")
                async for raw in ws:
                    bytes_n+=len(raw.encode("utf-8") if isinstance(raw,str) else raw)
                    if bytes_n>max_bytes or c.event_n>=max_events:
                        raise ValueError("volume_limit")
                    if c.feed(json.loads(raw)):
                        return
                raise ValueError("socket_ended_before_window_closed")
        try:
            await asyncio.wait_for(get_events(),timeout=max_seconds)
        except asyncio.TimeoutError:
            error="runtime_limit_or_timeout"
        except ValueError as e:
            # Only explicit safe fixed error codes; JSONDecodeError contains unknown data.
            error="invalid_stream_or_limit" if type(e) is not ValueError else str(e)[:90]
        except Exception as e:
            error=type(e).__name__  # never expose raw exception bodies
    finish=dt.datetime.now(UTC)
    if error is None and not calibration and finish.astimezone(CN).date().isoformat()!=date:
        error="not_same_beijing_date"
    return c.result(date,pool,calibration,time.monotonic()-beginning,bytes_n,error,now,finish)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True); p.add_argument("--pool",choices=["early","late"],required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--calibration",action="store_true")
    p.add_argument("--max-seconds",type=int,default=180)
    p.add_argument("--span-minutes",type=int,choices=[5,60],default=5)
    args=p.parse_args()
    if not (1<=args.max_seconds<=250): p.error("max-seconds outside safe range")
    if args.out.exists(): p.error("refuse overwrite of captured evidence")
    result=asyncio.run(capture(args.date,args.pool,args.calibration,args.max_seconds,span_minutes=args.span_minutes))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:result[k] for k in ["date_beijing","pool","coverage","event_n","failure_reason"]}))
    return 0 if result["complete_proxy_window"] else 2
if __name__=="__main__":
    raise SystemExit(main())
