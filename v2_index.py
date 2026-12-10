"""v2 aggregate adapter: unchanged v1 sampling, v2 classification, no raw identifiers in results."""
import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

import index_pipeline as v1
from v2_labels import CLASSIFIER_VERSION, classify, classify_label

EXTRA_FIELDS = ["classifier_version","fomo_share","panic_share","mixed_share","first_seen_share","first_seen_history_complete","first_seen_authors","unique_authors"]

def compute(config, posts, coverage):
    weights, _, _ = v1.options(config)
    by_day = defaultdict(lambda: {"authors": set(), "directions": defaultdict(Counter)})
    # No cross-date raw IDs in output. In-memory accepted author sets expire at 90 days.
    history = defaultdict(deque)
    def accepted(row, kind):
        g=by_day[(row["date"],row["asset"])]
        g["authors"].add(row["author_key"])
        g["directions"][row["pool"]][classify(row["text"],row["asset"]).direction]+=1

    for row in v1.compute(config,posts,coverage,classifier=classify_label,accepted_callback=accepted):
        d=date.fromisoformat(row["date"]);a=row["asset"];g=by_day.pop((row["date"],a),None)
        if g is None: g={"authors":set(),"directions":{}}
        audit=json.loads(row["pool_audit"])
        complete=all(audit[p].get("complete",0)==1 and not audit[p].get("late",0) for p in weights)
        authors=g["authors"]
        queue=history[a]
        while queue and queue[0][0]<d-timedelta(days=90): queue.popleft()
        # Require complete coverage on ALL 90 prior days, not 90 available observations.
        history_ok=(complete and len(queue)==90 and queue[0][0]==d-timedelta(days=90)
                    and all(r[1] for r in queue))
        previous=set().union(*(r[2] for r in queue)) if history_ok else set()
        first_seen=len(authors-previous) if history_ok else None
        row.update(classifier_version=CLASSIFIER_VERSION,
                   first_seen_history_complete=int(history_ok),
                   first_seen_authors=first_seen,unique_authors=len(authors) if complete else None,
                   first_seen_share=first_seen/len(authors) if first_seen is not None and authors else None)
        # Textual direction independent from main label. Rates on same accepted denominator, same pool weights.
        for direction in ("fomo","panic","mixed"):
            row[direction+"_share"]=sum(weights[p]*g["directions"].get(p,{}).get(direction,0)/audit[p]["eligible"] for p in weights) if row["purity"] is not None else None
        queue.append((d,complete,authors if complete else set()))
        yield row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("config","posts","coverage","out"):
        p.add_argument("--"+k,required=True,type=Path)
    args=p.parse_args()
    config=json.loads(args.config.read_text(encoding="utf-8"))
    rows=compute(config,v1.read_csv(args.posts,v1.POST_FIELDS),v1.read_csv(args.coverage,v1.COVER_FIELDS))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=v1.FIELDS+EXTRA_FIELDS);w.writeheader();w.writerows(rows)

if __name__=="__main__": main()
