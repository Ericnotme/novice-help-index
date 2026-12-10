"""Exploratory chronological check of a third-party composite (NOT v2 purity or PIT eligible).
Consumes private aggregate CSVs only; reports aggregate metrics. No model selection.
"""
from pathlib import Path
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone, timedelta
from collections import Counter
from zoneinfo import ZoneInfo
import json,csv,hashlib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score

TIMEZONE=ZoneInfo('Asia/Shanghai')
SECTORS=('nasdaq','gold','cpo','semiconductor')
# Third-party README indicates nasdaq forum of159941 (ETF col 513100 conflicts).
# Match known source discussion forum; CPO uses communications ETF as broad proxy.
MIN_DATE='2026-08-03'
TEST_START='2026-10-19'  # fixed calendar cutoff before fitting; no tuning by outcomes
HORIZON=20
FEATURES=['ret1','ret5','ret20','vol20','rel_volume','market_ret20','market_vol20',
          'log_valid_posts','avg_sentiment','mom_buy_index','mom_sell_index']

def dt(d,h,m=0):
    return datetime.fromisoformat(d).replace(tzinfo=TIMEZONE,hour=h,minute=m)

def main():
    raws=list(csv.DictReader(open('mom_public_aggregates.csv')))
    prices=pd.read_csv('proxy_prices.csv')
    series={k:g.sort_values('date').reset_index(drop=True) for k,g in prices.groupby('sector')}
    cal=series['market'].date.tolist()
    for k,g in series.items(): assert g.date.tolist()==cal, ('calendar differences',k)
    opens=[dt(d,9,30) for d in cal]; closes=[dt(d,15) for d in cal]
    reasons=Counter()
    accepted={}
    for r in raws:
        if r['sector'] not in SECTORS: continue
        if r['date']<MIN_DATE: reasons['before_credible_period']+=1; continue
        if not r['timestamp']: reasons['no_timestamp']+=1; continue
        obs=datetime.fromisoformat(r['timestamp'])
        if obs.tzinfo is None: obs=obs.replace(tzinfo=timezone.utc)  # host UTC per deployment docs
        obs=obs.astimezone(TIMEZONE)
        if datetime.fromisoformat(r['timestamp']).date().isoformat()!=r['date']:
            reasons['date_timestamp_mismatch']+=1; continue
        floats={k:float(r[k]) for k in ('index','total_posts','valid_posts','newbie_posts','pure_newbie','spam_posts','avg_sentiment','mom_buy_index','mom_sell_index')}
        if not (floats['total_posts']>=floats['valid_posts']>0 and floats['valid_posts']>=floats['newbie_posts']>=floats['pure_newbie']>=0
                and floats['total_posts']-floats['valid_posts']==floats['spam_posts']
                and 0<=floats['index']<=100):
            reasons['invalid_counts_or_score']+=1; continue
        start=bisect_right(opens, obs)
        feature=bisect_right(closes,obs)-1
        if start>=len(cal) or feature<20: reasons['no_future_open_or_price_history']+=1;continue
        if feature>=start: raise ValueError('Leakage!')
        key=(r['sector'],start)
        if key in accepted:
            reasons['duplicate_next_open']+=1
            if accepted[key][0]>=obs: continue
        accepted[key]=(obs,feature,floats)
    out=[]
    for (sector,start),(obs,feature,r) in sorted(accepted.items()):
        end=start+HORIZON-1
        if end>=len(cal): reasons['outcome_not_mature']+=1;continue
        g=series[sector]; c=g.adjusted_close.to_numpy(); o=g.adjusted_open.to_numpy(); v=g.volume.to_numpy()
        m=series['market'].adjusted_close.to_numpy()
        row={'sector':sector,'decision_date':obs.date().isoformat(),'trade_date':cal[start],'feature_date':cal[feature],'label_due':cal[end],
             'risk':int(min(c[start:end+1])/o[start]-1<=-.10),'return20':c[end]/o[start]-1,
             'ret1':c[feature]/c[feature-1]-1,'ret5':c[feature]/c[feature-5]-1,'ret20':c[feature]/c[feature-20]-1,
             'vol20':np.std(np.diff(np.log(c[feature-20:feature+1]))),'rel_volume':v[feature]/np.median(v[feature-19:feature+1]),
             'market_ret20':m[feature]/m[feature-20]-1,'market_vol20':np.std(np.diff(np.log(m[feature-20:feature+1]))),
             'log_valid_posts':np.log1p(r['valid_posts']),'avg_sentiment':r['avg_sentiment'],'mom_buy_index':r['mom_buy_index'],
             'mom_sell_index':r['mom_sell_index'],'composite':r['index']}
        if not all(np.isfinite(v) for k,v in row.items() if k not in ('sector','decision_date','trade_date','feature_date','label_due')):
            reasons['nonfinite_feature']+=1;continue
        out.append(row)

    data=pd.DataFrame(out)
    test=data[data.trade_date>=TEST_START].copy()
    # training labels must be fully visible before first test execution; exact 20-session purge:
    # latest allowed trade date < test trade start minus HORIZON trading intervals.
    boundary=cal.index(TEST_START)
    train=data[data.trade_date<cal[boundary-HORIZON]].copy()
    purge=data[(data.trade_date>=cal[boundary-HORIZON])&(data.trade_date<TEST_START)]
    assert len(train)==0 or train.label_due.max()<TEST_START
    assert (data.feature_date<data.trade_date).all()
    def counts(d):
        return dict(n=len(d),session_dates=int(d.trade_date.nunique()),first=str(d.trade_date.min()),last=str(d.trade_date.max()),
                    positives=int(d.risk.sum()),positive_dates=int(d[d.risk==1].trade_date.nunique()),by_sector=d.groupby('sector').size().to_dict())
    report={'status':'exploratory_proxy_only','input_sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ('mom_public_aggregates.csv','proxy_prices.csv')},'provenance_warning':'Latest snapshot, mutable same-day history, published timestamp asserted by source (not immutable PIT archive), no licensed completeness or source-independent label.', 'horizon_sessions':HORIZON,
            'risk_event':'20-session minimum adjusted close/next adjusted open-1 <= -0.10','split_fixed_before_fit':TEST_START,
            'features':FEATURES,'candidate':'M0 plus third-party composite score (not de-biased novice operations ratio).',
            'exclusions':dict(reasons),'accepted_dedup_before_maturity':len(accepted),'train':counts(train),'purge':counts(purge),'test':counts(test),
            'inference_status':'insufficient history/power; <252 baseline days and too few independent 20-session blocks, no valid CI or claims',
            'models':{}}
    if train.risk.nunique()!=2 or test.empty:
        report['fit_status']='model_not_fit_train_single_class_or_no_test_rows'
    else:
        report['fit_status']='descriptive_only'
        ytr=train.risk; yt=test.risk
        for name,cols in [('M0',FEATURES),('M1',FEATURES+['composite'])]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,solver='lbfgs',max_iter=1000))
            model.fit(train[cols],ytr)
            pred=model.predict_proba(test[cols])[:,1]
            result={'brier':float(brier_score_loss(yt,pred)), 'log_loss':float(log_loss(yt,pred,labels=[0,1])), 'mean_prediction':float(np.mean(pred)),
                    'roc_auc':float(roc_auc_score(yt,pred)) if yt.nunique()==2 else None,'average_precision':float(average_precision_score(yt,pred)) if yt.nunique()==2 else None}
            report['models'][name]=result
        report['descriptive_delta_brier']=report['models']['M0']['brier']-report['models']['M1']['brier']
    Path('proxy_exploratory_result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
