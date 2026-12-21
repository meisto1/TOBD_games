"""Validate the publisher's CSV schema before loading; prepare the sampling frame."""
import csv, json, re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'raw'; OUT=ROOT/'data'/'processed'; REPORTS=ROOT/'reports'
MAPPING={
 'AppID':'appid','Name':'name','Release date':'release_date','Estimated owners':'estimated_owners',
 'Peak CCU':'hist_peak_ccu','Required age':'hist_required_age','Price':'hist_price_usd',
 'Discount':'hist_discount_percent','DLC count':'hist_dlc_count','Windows':'windows','Mac':'mac','Linux':'linux',
 'Metacritic score':'hist_metacritic_score','Positive':'hist_positive','Negative':'hist_negative',
 'Achievements':'hist_achievements','Recommendations':'hist_recommendations',
 'Average playtime forever':'hist_average_playtime_minutes','Average playtime two weeks':'hist_playtime_2weeks_minutes',
 'Developers':'developers','Publishers':'publishers','Categories':'categories','Genres':'genres','Tags':'tags'
}
NUMERIC=[v for k,v in MAPPING.items() if v.startswith('hist_')]

def prepare_catalog():
    OUT.mkdir(parents=True,exist_ok=True); REPORTS.mkdir(exist_ok=True)
    path=RAW/'games.csv'
    rows=[]; bad=[]; report={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f); header=next(reader); report['original_header']=header.copy()
        if len(header)==39 and 'DiscountDLC count' in header:
            i=header.index('DiscountDLC count')
            header[i:i+1]=['Discount','DLC count']
            report['header_repair']='Split the merged DiscountDLC count header into Discount and DLC count; validate every row has 40 fields.'
        else: report['header_repair']='No known repair required.'
        if not set(MAPPING).issubset(header): raise ValueError('Unexpected schema; manual review required')
        indices=[header.index(k) for k in MAPPING]
        for row_number,row in enumerate(reader,2):
            if len(row)!=len(header):
                bad.append({'row_number':row_number,'n_fields':len(row)}); continue
            rows.append([row[i] for i in indices])
    report.update(raw_rows=len(rows)+len(bad),malformed_rows=len(bad),validated_field_count=len(header))
    pd.DataFrame(bad,columns=['row_number','n_fields']).to_csv(REPORTS/'catalog_malformed_rows.csv',index=False)
    df=pd.DataFrame(rows,columns=list(MAPPING.values()))
    report['raw_duplicates']=int(df.duplicated().sum())
    report['duplicate_appids']=int(df.appid.duplicated().sum())
    df['appid']=pd.to_numeric(df.appid,errors='coerce')
    df=df[df.appid.notna() & (df.appid>0)].drop_duplicates('appid',keep='last').copy()
    df['appid']=df.appid.astype('int64')
    for col in NUMERIC: df[col]=pd.to_numeric(df[col],errors='coerce')
    df['release_date']=pd.to_datetime(df.release_date,format='mixed',errors='coerce',utc=True)
    for col in ['windows','mac','linux']:
        df[col]=df[col].str.lower().map({'true':True,'false':False}).astype('boolean')
    for col in ['genres','categories','developers','publishers','tags']:
        df[col]=df[col].replace('',pd.NA).astype('string')
    report['invalid_ranges']={}
    for col in NUMERIC:
        invalid=df[col]<0
        if col=='hist_discount_percent': invalid|=df[col]>100
        if col=='hist_required_age': invalid|=df[col]>21
        if col=='hist_metacritic_score': invalid|=df[col]>100
        report['invalid_ranges'][col]=int(invalid.sum()); df.loc[invalid,col]=np.nan
    df.loc[df.hist_metacritic_score==0,'hist_metacritic_score']=np.nan
    df['hist_total_reviews']=df.hist_positive+df.hist_negative
    df['hist_positive_ratio']=df.hist_positive/df.hist_total_reviews.replace(0,np.nan)
    report['clean_rows']=len(df)
    report['remaining_missing']=df.isna().sum().to_dict()
    report['newest_release']=str(df.release_date.max())
    df.to_parquet(OUT/'catalog.parquet',index=False,compression='zstd')
    (REPORTS/'catalog_quality.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return df,report

def select_sample(df,n_per_stratum=40,seed=42,as_of=None):
    now=pd.Timestamp(as_of or datetime.now(timezone.utc))
    if now.tzinfo is None: now=now.tz_localize('UTC')
    frame=df.copy()
    age=(now-frame.release_date).dt.total_seconds()/86400
    frame['sample_age_band']=pd.cut(age,[-1,365,1095,np.inf],labels=['up_to_1_year','1_to_3_years','over_3_years'])
    frame['sample_volume_band']=pd.cut(frame.hist_total_reviews,[29,299,2999,np.inf],labels=['30_to_299','300_to_2999','3000_plus'])
    frame=frame[frame.sample_age_band.notna() & frame.sample_volume_band.notna() &
                ~frame.name.str.contains(r'\b(playtest|demo)\b',case=False,na=False,regex=True)].copy()
    samples=[]; allocation=[]
    for key,group in frame.sort_values('appid').groupby(['sample_age_band','sample_volume_band'],observed=True):
        n=min(n_per_stratum,len(group)); chosen=group.sample(n=n,random_state=seed)
        chosen['sampling_weight']=len(group)/n
        samples.append(chosen)
        allocation.append({'age_band':key[0],'review_band':key[1],'population':len(group),'sample':n})
    sample=pd.concat(samples).sort_values('appid').reset_index(drop=True)
    for c in ['sample_age_band','sample_volume_band']: sample[c]=sample[c].astype(str)
    sample.to_parquet(OUT/'sample.parquet',index=False)
    sample[['appid','name','sample_age_band','sample_volume_band','sampling_weight']].to_csv(OUT/'sample_ids.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(allocation).to_csv(REPORTS/'sample_allocation.csv',index=False)
    plan={'created_at_utc':now.isoformat(),'seed':seed,'games_requested':len(sample),
          'hypothesis':'Adding reputation and review-content features improves out-of-sample explanation of log1p(current players) beyond price, age, genre, multiplayer and review volume.',
          'support_rule':'At least 5 percent lower test MAE plus paired bootstrap 95 percent lower confidence bound of improvement greater than zero.',
          'target':'log1p(current_players); contemporaneous association, not forecasting or causality',
          'test_fraction':0.25,'model_minimum_games':100,'minimum_train_games':75,
          'reviews':'up to 100 latest English reviews per game created in the preceding 365 days',
          'scope':'Games available in the publisher CSV dated 2026-06-20, with >=30 historical reviews; stratified balanced sample, not representative of every Steam title.'}
    (ROOT/'analysis_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    return sample

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Validate the CSV and sample Steam games by stratum.')
    parser.add_argument('--as-of',help='ISO 8601 timestamp for the age strata')
    args=parser.parse_args()
    df,quality=prepare_catalog(); sample=select_sample(df,as_of=args.as_of)
    print(json.dumps({k:quality[k] for k in ['raw_rows','clean_rows','malformed_rows','duplicate_appids','header_repair']},ensure_ascii=False))
    print('Selected:',len(sample)); print(sample.groupby(['sample_age_band','sample_volume_band']).size())
