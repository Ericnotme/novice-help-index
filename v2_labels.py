"""Conservative text-only labels, blinded sample preparation, audit and drift checks."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CLASSIFIER_VERSION = "novice-help-v2-rules.1"
LABELS = ("novice", "ordinary", "ambiguous", "promotion", "tutorial", "professional", "off_topic", "uncertain")
ELIGIBLE = {"novice", "ordinary", "ambiguous"}

def rx(s):
    return re.compile(s, re.I)

ADS = rx(r"加我|加微|私聊|私信(?:我|领|发)|扫码|返佣|返现|开户链接|开户福利|跟单群|进群|领资料|带单|引流|商务合作|广告合作|邀请码|赞助内容|#广告#")
AD_CRITIQUE = rx(r"举报|骗局|诈骗|防骗|不要点|别点|不要信|别信|警惕|曝光|起底|有人让我|又看见|禁止.*返佣|我被.*骗|别加|不要加")
CTA = rx(r"加我|加微|私信我|扫码|开户链接|进群|领资料|跟单群|广告合作|商务合作|赞助内容|#广告#")
GUIDE = rx(r"教程|手把手|保姆级|攻略|一文(?:读懂|看懂)|新手必看|教你|教大家|教学|开课|懒人包|新手指南|FAQ")
GUIDE_ASK = rx(r"求.*(?:教程|攻略)|有没有.*(?:教程|攻略)|有.*(?:教程|攻略).*吗")
EXPERT = rx(r"套利|久期凸性|期现基差|希腊字母|做市商|统计显著|协整|波动率曲面|因子回测|风险平价|对冲比率|delta.?hedg|gamma.?squeez")
FINANCE = rx(r"交易|开户|券商|申购|定投|赎回|涨跌|休市|开盘|收盘|股市|股价|手续费|买入|卖出|持仓|仓位|净值|投资|股票|基金|指数|大盘|行情|黄金|金条|纳指|纳斯达克|标普|沪深|中证|上证|港股|美股|A股|比特币|以太坊|理财|收益率|成交量|黄金积存|ETF|QDII|BTC|ETH")
ASK = rx(r"怎么|怎样|如何|为什么|为啥|哪里|哪[儿个家天里]|多久|几天|几[点号]|多少|什么时候|啥时候|能不能|能否|可不可以|是不是|要不要|可以.*吗|能.*吗|需要.*吗|是什么|什么意思|啥意思|有啥区别|有何区别|吗[？?]?$|[？?]")
BASIC = rx(r"开户|开通账户|注册账户|入金|出金|身份证|起投|门槛|最低|最少|一手|到账|手续费|交易时间|开盘时间|休市|周末|周六|周日|周天|节假日|不能交易|怎么买|如何买|怎样买|在哪.{0,5}买|能在.{0,8}买|买.{0,7}(?:软件|平台)|(?:软件|平台|app).{0,4}买|申购|赎回|怎么卖|如何卖|(?:基金|净值|ETF|QDII|成交量|定投|T\+1).{0,4}(?:是什么|什么意思|啥意思)|(?:什么是|什么叫).{0,3}(?:ETF|QDII|定投|净值|基金)")
SPEC = rx(r"追高|抄底|能涨|会涨|会跌|涨到|跌到|涨多少|跌多少|会不会涨|会不会跌|现在.*(?:该买|该卖|能买吗|能不能买|值得买吗)|目标价|买点")
RHETORICAL = rx(r"难道|怎么可能|谁不知道|笑死|呵呵|不是吧|讽刺")
FOMO = rx(r"追涨|追高|怕踏空|怕错过|错过就|赶紧上车|冲进去|冲了|梭哈|满仓干|赶紧买|再不买|起飞|暴涨.*买|涨疯|必涨")
PANIC = rx(r"恐慌|崩盘|血亏|爆仓|止损|割肉|亏惨|全卖|清仓|赶紧卖|卖光|套牢|跌疯|不敢拿|跑路|赎回.*怕|吓死")

@dataclass(frozen=True)
class LabelResult:
    label: str
    direction: str
    reasons: tuple
    needs_review: bool
    version: str = CLASSIFIER_VERSION
    @property
    def eligible(self):
        return self.label in ELIGIBLE

def classify(text, asset=""):
    t=unicodedata.normalize("NFKC",str(text or "")).strip()
    f,p=bool(FOMO.search(t)),bool(PANIC.search(t))
    direction="mixed" if f and p else "fomo" if f else "panic" if p else "neutral"
    def result(label, reason, review=False):
        return LabelResult(label,direction,(reason,),review)
    if not t: return result("uncertain","EMPTY_TEXT",True)
    ask,basic,spec=ASK.search(t),BASIC.search(t),SPEC.search(t)
    if ADS.search(t):
        if AD_CRITIQUE.search(t): return result("uncertain","POSSIBLE_QUOTED_AD_CRITIQUE",True)
        if CTA.search(t) or not ask: return result("promotion","PROMOTION_CUE")
        return result("uncertain","AD_CUE_IN_QUESTION",True)
    if GUIDE.search(t) and not GUIDE_ASK.search(t):
        return result("tutorial","INSTRUCTIONAL_CUE")
    symbols=[asset,asset.split(".")[0]] if asset else []
    ticker=any(s and re.search(r"(?<![A-Za-z0-9_])"+re.escape(s)+r"(?![A-Za-z0-9_])",t,re.I) for s in symbols)
    if not (FINANCE.search(t) or ticker or spec or EXPERT.search(t)): return result("off_topic","NO_FINANCE_CUE")
    if EXPERT.search(t):
        if ask and basic: return result("uncertain","BASIC_AND_PROFESSIONAL_CUES",True)
        return result("professional","PROFESSIONAL_CUE")
    if ask and basic and RHETORICAL.search(t): return result("uncertain","RHETORICAL_QUESTION",True)
    if ask: return result("novice","CONCRETE_OPERATION_QUESTION") if basic and not spec else result("ambiguous","NON_OPERATION_QUESTION")
    return result("ordinary","FINANCE_DISCUSSION")

def classify_label(text,asset=""):
    return classify(text,asset).label

def classify_rows(rows):
    for r in rows:
        c=classify(r["text"],r["asset"])
        yield {**{k:r[k] for k in ("post_id","date","asset","pool")},
               "label":c.label,"direction":c.direction,"reasons":";".join(c.reasons),
               "eligible":int(c.eligible),"needs_review":int(c.needs_review),
               "classifier_version":c.version}

def read_csv(path,required):
    with open(path,encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if set(required)-set(reader.fieldnames or ()): raise ValueError("missing required columns")
        return list(reader)

def write_csv(path,rows,fields):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def write_json(path,doc):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def checked_date(s):
    d=date.fromisoformat(s)
    if d.isoformat()!=s: raise ValueError("expected ISO date")
    return d

KEY=("sample_id","asset","pool","date","prediction","weight","classifier_version")
def key_hash(key):
    return hashlib.sha256(json.dumps(sorted([str(r[k]) for k in KEY] for r in key),ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def prepare_blind_sample(posts, *, start,end,sample_size=500,seed=1729,dataset_kind):
    if checked_date(start)>checked_date(end) or sample_size<1 or dataset_kind not in ("real","synthetic"):
        raise ValueError("invalid holdout or dataset kind")
    strata=defaultdict(list);seen=set()
    for r in posts:
        checked_date(r["date"])
        if not start<=r["date"]<=end: continue
        k=(r["asset"],r["pool"],r["date"],r["post_id"])
        if not all(k) or k in seen: raise ValueError("duplicate or incomplete frame key")
        seen.add(k);strata[(r["asset"],r["pool"],classify_label(r["text"],r["asset"]))].append(r)
    n=min(sample_size,len(seen))
    if not n or n<len(strata): raise ValueError("insufficient sample for strata")
    # Proportional allocation with at least one sample for each stratum.
    keys=sorted(strata);cap=len(seen)-len(keys);rest=n-len(keys)
    ideal={k:(rest*(len(strata[k])-1)/cap if cap else 0) for k in keys}
    allocation={k:1+int(ideal[k]) for k in keys}
    for k in sorted(keys,key=lambda k: (-(ideal[k]%1),k)):
        if sum(allocation.values())>=n: break
        if allocation[k]<len(strata[k]): allocation[k]+=1
    rng=random.Random(seed);blind=[];key=[]
    for k in keys:
        rows=sorted(strata[k],key=lambda r:(r["date"],r["post_id"]))
        for r in rng.sample(rows,allocation[k]):
            sid=hashlib.sha256(json.dumps([seed,*k,r["date"],r["post_id"]],ensure_ascii=False).encode()).hexdigest()
            blind.append(dict(sample_id=sid,text=r["text"],asset=r["asset"],pool=r["pool"],label="",annotator_code=""))
            key.append(dict(sample_id=sid,asset=r["asset"],pool=r["pool"],date=r["date"],prediction=k[2],
                            classifier_version=CLASSIFIER_VERSION,weight=format(len(rows)/allocation[k],".17g")))
    rng.shuffle(blind);rng.shuffle(key)
    manifest=dict(dataset_kind=dataset_kind,classifier_version=CLASSIFIER_VERSION,
                  holdout_start=start,holdout_end=end,frame_n=len(seen),sample_n=len(key),
                  strata=len(keys),seed=seed,sample_size=sample_size,key_sha256=key_hash(key),
                  note="Private sheets contain text. Never expose predictions, price outcomes or key to reviewers.")
    return blind,key,manifest

def audit_annotations(key,review_a,review_b,adjudications,manifest,attestations, *,
                      review_date,dataset_kind,min_sample=500,min_precision=.85,min_recall=.75,min_kappa=.70,min_support=20):
    """Join fully blind independent reviews with frozen predictions; no raw text output."""
    checked_date(review_date)
    if dataset_kind not in ("real","synthetic") or not key: raise ValueError("invalid dataset kind or empty key")
    if manifest.get("classifier_version")!=CLASSIFIER_VERSION or manifest.get("key_sha256")!=key_hash(key):
        raise ValueError("classifier version or frozen key SHA mismatch")
    if manifest.get("sample_n")!=len(key) or checked_date(manifest["holdout_end"])>checked_date(review_date):
        raise ValueError("sample count mismatch or review earlier than holdout")
    def indexed(rows,annotation=False):
        d={}
        for r in rows:
            i=r["sample_id"]
            if not i or i in d: raise ValueError("duplicate or empty sample ID")
            if annotation and (r["label"] not in LABELS or not r["annotator_code"].strip()):
                raise ValueError("invalid human label or reviewer code")
            d[i]=r
        return d
    ik,ia,ib,ij=indexed(key),indexed(review_a,True),indexed(review_b,True),indexed(adjudications,True)
    if set(ik)!=set(ia) or set(ik)!=set(ib): raise ValueError("reviews must cover exactly the frozen sample")
    disagree={i for i in ik if ia[i]["label"]!=ib[i]["label"]}
    if disagree!=set(ij): raise ValueError("third review must cover exactly the disagreements")
    codes=lambda d:{r["annotator_code"].strip() for r in d.values()}
    if codes(ia)&codes(ib) or codes(ij)&(codes(ia)|codes(ib)):
        raise ValueError("reviewers and adjudicators must be distinct")
    cc,raw,hh=Counter(),Counter(),Counter()
    reasons=[]
    for i,k in ik.items():
        w=float(k["weight"])
        if not math.isfinite(w) or w<1 or k["classifier_version"]!=CLASSIFIER_VERSION or k["prediction"] not in LABELS:
            raise ValueError("invalid sample weight, version or prediction")
        if not manifest["holdout_start"]<=k["date"]<=manifest["holdout_end"]: raise ValueError("sample outside holdout")
        checked_date(k["date"])
        a,b=ia[i]["label"],ib[i]["label"];hh[a,b]+=w
        gold=a if a==b else ij[i]["label"]
        cc[gold,k["prediction"]]+=w;raw[gold,k["prediction"]]+=1
    total=sum(hh.values())
    po=sum(hh[l,l] for l in LABELS)/total
    pe=sum(sum(hh[a,l] for a in LABELS)*sum(hh[l,b] for b in LABELS) for l in LABELS)/total**2
    kappa=(po-pe)/(1-pe) if pe<1-1e-12 else None
    if len(key)<min_sample: reasons.append("INSUFFICIENT_HOLDOUT_SAMPLE")
    if kappa is None or kappa<min_kappa: reasons.append("KAPPA_BELOW_THRESHOLD_OR_UNDEFINED")
    metrics={}
    for l in LABELS:
        ap=sum(cc[a,l] for a in LABELS);aa=sum(cc[l,b] for b in LABELS)
        np=sum(raw[a,l] for a in LABELS);na=sum(raw[l,b] for b in LABELS)
        precision=cc[l,l]/ap if ap else None
        recall=cc[l,l]/aa if aa else None
        f1=(2*precision*recall/(precision+recall) if precision+recall else 0.) if precision is not None and recall is not None else None
        metrics[l]=dict(precision=precision,recall=recall,f1=f1,predicted_count=np,actual_count=na,
                        weighted_actual=aa,weighted_predicted=ap)
        if l in ("novice","promotion"):
            if min(np,na)<min_support: reasons.append(l.upper()+"_INSUFFICIENT_CLASS_SUPPORT")
            if precision is None or precision<min_precision: reasons.append(l.upper()+"_PRECISION_BELOW_THRESHOLD")
            if recall is None or recall<min_recall: reasons.append(l.upper()+"_RECALL_BELOW_THRESHOLD")
    statistical_pass=not reasons
    flags=("holdout_frozen_before_results","reviewers_blind_to_predictions_and_outcomes","classifier_frozen_before_review",
           "source_authorized_and_frame_deduplicated","dataset_kind_attested")
    missing=[f for f in flags if attestations.get(f) is not True]
    if missing: reasons.append("MISSING_REVIEW_ATTESTATIONS")
    if manifest.get("dataset_kind")!=dataset_kind: reasons.append("DATASET_KIND_MISMATCH")
    if dataset_kind!="real": reasons.append("SYNTHETIC_NOT_REAL_VALIDATION")
    return dict(classifier_version=CLASSIFIER_VERSION,review_date=review_date,dataset_kind=dataset_kind,
                holdout_start=manifest["holdout_start"],holdout_end=manifest["holdout_end"],holdout_sample_n=len(key),
                weighted_kappa=kappa,disagreement_n=len(disagree),frame_n=manifest.get("frame_n"),
                metrics=metrics,raw_confusion={a:{b:raw[a,b] for b in LABELS} for a in LABELS},
                weighted_confusion={a:{b:cc[a,b] for b in LABELS} for a in LABELS},
                thresholds=dict(min_sample=min_sample,min_precision=min_precision,min_recall=min_recall,min_kappa=min_kappa,min_support=min_support),
                statistical_pass=statistical_pass,eligible_for_real_gate=not reasons,
                missing_attestations=missing,reasons=reasons,key_sha256=manifest["key_sha256"],
                note="Weighted metrics use inverse sampling probability. Attestations document but cannot prove reviewer blindness or data authenticity. Not a prediction audit.")

def drift_report(reference,current, *, tv_threshold=.15,min_count=100):
    """Compare class distributions per identical asset/pool; a flag requires fresh manual audit."""
    def groups(data):
        d=defaultdict(Counter)
        for r in data:
            if r["label"] not in LABELS or r["classifier_version"]!=CLASSIFIER_VERSION:
                raise ValueError("classification version or label mismatch")
            d[r["asset"],r["pool"]][r["label"]]+=1
        return d
    a,b=groups(reference),groups(current);out=[]
    for k in sorted(set(a)|set(b)):
        na,nb=sum(a[k].values()),sum(b[k].values())
        tv=.5*sum(abs(a[k][l]/na-b[k][l]/nb) for l in LABELS) if min(na,nb)>=min_count else None
        out.append(dict(asset=k[0],pool=k[1],reference_n=na,current_n=nb,tv_distance=tv,
                        status="insufficient_sample" if tv is None else "review_required" if tv>=tv_threshold else "no_shift_above_threshold"))
    return dict(classifier_version=CLASSIFIER_VERSION,threshold=tv_threshold,min_count=min_count,groups=out,
                requires_reaudit=not out or any(r["status"]!="no_shift_above_threshold" for r in out),
                note="Distribution shift is not proof of declining classification accuracy.")

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    c=sub.add_parser("classify");c.add_argument("--posts",required=True);c.add_argument("--out",required=True)
    p=sub.add_parser("prepare")
    for k in ("posts","start","end","out-dir"): p.add_argument("--"+k,required=True)
    p.add_argument("--sample-size",type=int,default=500);p.add_argument("--seed",type=int,default=1729)
    p.add_argument("--dataset-kind",choices=("real","synthetic"),required=True)
    a=sub.add_parser("audit")
    for k in ("key","review-a","review-b","adjudications","manifest","attestations","review-date","out"): a.add_argument("--"+k,required=True)
    a.add_argument("--dataset-kind",choices=("real","synthetic"),required=True)
    d=sub.add_parser("drift")
    for k in ("reference","current","out"): d.add_argument("--"+k,required=True)
    args=parser.parse_args()
    inputs=("post_id","date","asset","pool","text")
    if args.command=="classify":
        write_csv(args.out,list(classify_rows(read_csv(args.posts,inputs))),("post_id","date","asset","pool","label","direction","reasons","eligible","needs_review","classifier_version"))
    elif args.command=="prepare":
        blind,key,manifest=prepare_blind_sample(read_csv(args.posts,inputs),start=args.start,end=args.end,sample_size=args.sample_size,seed=args.seed,dataset_kind=args.dataset_kind)
        out=Path(args.out_dir)
        for reviewer in ("review-a.csv","review-b.csv"):
            write_csv(out/reviewer,blind,("sample_id","text","asset","pool","label","annotator_code"))
        write_csv(out/"adjudications.csv",[],("sample_id","label","annotator_code"))
        write_csv(out/"PRIVATE-key.csv",key,KEY)
        write_json(out/"manifest.json",manifest)
    elif args.command=="audit":
        load=lambda p:json.loads(Path(p).read_text(encoding="utf-8"))
        cols=("sample_id","label","annotator_code")
        write_json(args.out,audit_annotations(read_csv(args.key,KEY),read_csv(args.review_a,cols),read_csv(args.review_b,cols),read_csv(args.adjudications,cols),load(args.manifest),load(args.attestations),review_date=args.review_date,dataset_kind=args.dataset_kind))
    else:
        cols=("asset","pool","label","classifier_version")
        write_json(args.out,drift_report(read_csv(args.reference,cols),read_csv(args.current,cols)))

if __name__=="__main__": main()
