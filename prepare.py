"""CRISP-DM 2.3: normalisation, text annotation, cardinality-safe joins and storage."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, html, json, re, sqlite3, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'processed'; REPORTS=ROOT/'reports'
ASPECTS={
 'technical':r'\b(?:bugs?|crash\w*|lag\w*|fps|optimi[sz]\w*|stutter\w*|performance|glitch\w*)\b',
 'gameplay':r'\b(?:gameplay|combat|mechanics?|controls?|difficulty|grind\w*|balanc\w*)\b',
 'story':r'\b(?:story|stories|narrative|characters?|plot|dialogue|lore)\b',
 'price_value':r'\b(?:price|worth|money|expensive|cheap|refund\w*|microtransactions?|paywall\w*)\b',
 'community':r'\b(?:community|friends?|multiplayer|co-op|coop|toxic\w*|cheaters?|team\w*)\b'
}

def current_run():
    return ROOT/json.loads((ROOT/'data'/'raw'/'current_run.json').read_text(encoding='utf-8'))['path']
def load_json(p, file_bytes=None):
    return json.loads(p.read_text(encoding='utf-8') if file_bytes is None else file_bytes[p])

def collected_at(p, file_bytes=None):
    return load_json(p.with_suffix(p.suffix+'.meta.json'), file_bytes)['collected_at_utc']
def clean_text(x):
    x=html.unescape(str(x or ''))
    x=re.sub(r'<[^>]+>|\[/?[a-zA-Z][^\]]*\]',' ',x)
    x=re.sub(r'https?://\S+',' ',x)
    return re.sub(r'\s+',' ',x).strip()
def missing_number(x):
    try: return float(x) if x is not None and x!='' else np.nan
    except (ValueError,TypeError): return np.nan
def primary_genre(values):
    vals=[str(v) for v in values if v]
    specific=[v for v in vals if v.lower() not in ['indie','early access','free to play','casual']]
    return (specific or vals or ['Unknown'])[0]

def parse_xml(run, file_bytes=None):
    rows=[]
    for path in sorted((run/'xml').glob('*.xml')):
        tree=ET.parse(path) if file_bytes is None else ET.fromstring(file_bytes[path])
        for node in tree.findall('./store_items/message'):
            if node.findtext('success')!='1' or node.findtext('appid') is None: continue
            def txt(k,default=None): return node.findtext(k,default)
            catids=[x.text for x in node.findall('./categories/supported_player_categoryids/uint32')]
            weights=[missing_number(x.text) for x in node.findall('./tags/message/weight')]
            platforms=[name for name,key in [('Windows','windows'),('Mac','mac'),('Linux','steamos_linux')]
                       if txt('platforms/'+key)=='true']
            rows.append({'appid':int(txt('appid')),'xml_name':txt('name'),'xml_is_free':txt('is_free','false')=='true',
                         'xml_multiplayer':'1' in catids,'xml_platform_set':','.join(platforms) or 'Unknown',
                         'xml_deck_category':txt('platforms/steam_deck_compat_category','0'),
                         'xml_review_score_label':txt('reviews/summary_filtered/review_score_label','Unknown'),
                         'xml_review_count':missing_number(txt('reviews/summary_filtered/review_count')),
                         'xml_percent_positive':missing_number(txt('reviews/summary_filtered/percent_positive')),
                         'xml_tag_weight_sum':float(np.nansum(weights)) if weights else np.nan,
                         'xml_tag_count':len(weights),'xml_price_cents':missing_number(txt('best_purchase_option/final_price_in_cents')),
                         'xml_release_unix':missing_number(txt('release/steam_release_date')),
                         'xml_collected_at_utc':collected_at(path,file_bytes)})
    return pd.DataFrame(rows).drop_duplicates('appid',keep='last')

def parse_json_games(run, file_bytes=None):
    games=[]; activity=[]; rejected=[]; genres=[]
    for path in sorted((run/'details').glob('*.json')):
        if path.name.endswith('.meta.json'): continue
        appid=int(path.stem); entry=load_json(path,file_bytes).get(str(appid),{})
        if not entry.get('success') or not entry.get('data'):
            rejected.append({'appid':appid,'reason':'Store response success=false or no data'}); continue
        d=entry['data']; plat=d.get('platforms',{}); price=d.get('price_overview',{})
        genre_names=[g['description'] for g in d.get('genres',[])]
        for g in d.get('genres',[]): genres.append({'appid':appid,'genre_id':str(g['id']),'genre_name':g['description']})
        cats=[x.get('id') for x in d.get('categories',[])]
        free=bool(d.get('is_free',False))
        games.append({'appid':appid,'name':d.get('name'),'type':d.get('type'),
                      'is_free':free,'currency':price.get('currency','USD' if free else None),
                      'price_usd':0.0 if free else missing_number(price.get('final'))/100 if price.get('currency')=='USD' else np.nan,
                      'base_price_usd':0.0 if free else missing_number(price.get('initial'))/100 if price.get('currency')=='USD' else np.nan,
                      'discount_percent':missing_number(price.get('discount_percent',0 if free else None)),
                      'required_age':missing_number(d.get('required_age')),'dlc_count':len(d.get('dlc',[])),
                      'achievements_count':missing_number(d.get('achievements',{}).get('total')),
                      'genre_primary':primary_genre(genre_names),'genres':'|'.join(genre_names),
                      'multiplayer':1 in cats,'windows':bool(plat.get('windows')),'mac':bool(plat.get('mac')),'linux':bool(plat.get('linux')),
                      'os_set':','.join(x for x in ['windows','mac','linux'] if plat.get(x)) or 'unknown',
                      'release_date_text':d.get('release_date',{}).get('date'),
                      'coming_soon':bool(d.get('release_date',{}).get('coming_soon',False)),
                      'developer':'|'.join(d.get('developers',[])),'publisher':'|'.join(d.get('publishers',[])),
                      'description':clean_text(d.get('short_description','')),'json_collected_at_utc':collected_at(path,file_bytes)})
    for path in sorted((run/'players').glob('*.json')):
        if path.name.endswith('.meta.json'): continue
        d=load_json(path,file_bytes).get('response',{})
        if d.get('result')==1 and isinstance(d.get('player_count'),int) and d['player_count']>=0:
            activity.append({'appid':int(path.stem),'current_players':d['player_count'],'activity_collected_at_utc':collected_at(path,file_bytes)})
        else: rejected.append({'appid':int(path.stem),'reason':'Invalid current-player result'})
    return pd.DataFrame(games),pd.DataFrame(activity),pd.DataFrame(genres),pd.DataFrame(rejected)

def parse_reviews(run, file_bytes=None):
    rows=[]
    for path in sorted((run/'reviews').glob('*.json')):
        if path.name.endswith('.meta.json'): continue
        appid=int(path.stem.split('_')[0]); content=load_json(path,file_bytes); d=content.get('response',content)
        for r in d.get('reviews',[]):
            author=r.get('author',{})
            rows.append({'appid':appid,'recommendationid':str(r['recommendationid']),
                         'review_raw':r.get('review',''),'language':r.get('language'),
                         'voted_up':r.get('voted_up'),'steam_purchase':r.get('steam_purchase'),
                         'received_for_free':r.get('received_for_free'),
                         'written_during_early_access':r.get('written_during_early_access'),
                         'playtime_at_review_minutes':missing_number(author.get('playtime_at_review')),
                         'votes_up':missing_number(r.get('votes_up',0)), 'votes_funny':missing_number(r.get('votes_funny',0)),
                         'comment_count':missing_number(r.get('comment_count',0)),
                         'timestamp_created':r.get('timestamp_created'),'timestamp_updated':r.get('timestamp_updated'),
                         'review_collected_at_utc':collected_at(path,file_bytes)})
    df=pd.DataFrame(rows)
    before=len(df)
    df=df.sort_values('timestamp_updated').drop_duplicates('recommendationid',keep='last').copy()
    config=load_json(run/'run_config.json',file_bytes)
    valid=df.timestamp_created.between(config['review_start_unix'],config['review_end_unix']) & df.language.eq('english')
    excluded=int((~valid).sum()); df=df[valid].copy()
    df['review_clean']=df.review_raw.map(clean_text)
    df['word_count']=df.review_clean.str.findall(r"\b\w+\b").str.len()
    df['char_count']=df.review_clean.str.len()
    df['text_usable']=df.word_count.ge(3)
    # Preserve distinct review IDs: identical texts can be genuine independent votes.
    df['duplicate_text_within_game']=df.duplicated(['appid','review_clean'],keep=False)
    for aspect,pattern in ASPECTS.items():
        df['aspect_'+aspect]=df.review_clean.str.contains(pattern,case=False,regex=True).astype(int)
    df['annotation_method']='english_regex_v1_weak_labels'
    df['review_created_at_utc']=pd.to_datetime(df.timestamp_created,unit='s',utc=True)
    quality={'downloaded_rows':before,'unique_review_ids_before_filter':before-(before-len(pd.DataFrame(rows).drop_duplicates('recommendationid'))),
             'duplicate_review_ids_removed':before-len(pd.DataFrame(rows).drop_duplicates('recommendationid')),
             'excluded_language_or_date':excluded,'clean_rows':len(df),'short_or_empty':int((~df.text_usable).sum()),
             'duplicate_text_rows':int(df.duplicate_text_within_game.sum()),'personal_ids_in_processed_data':False}
    return df,quality

def quality_profile(df,label):
    rows=[]
    for col in df:
        series=df[col]; n=series.notna().sum()
        row={'dataset':label,'attribute':col,'dtype':str(series.dtype),'rows':len(df),
             'missing':int(series.isna().sum()),'missing_percent':round(float(series.isna().mean()*100),2),
             'unique_values':int(series.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            row.update(min=series.min(),median=series.median(),max=series.max())
        rows.append(row)
    return pd.DataFrame(rows)

def prepare_sources(run, file_bytes=None):
    xml=parse_xml(run,file_bytes)
    games,activity,genres,rejected=parse_json_games(run,file_bytes)
    reviews,rq=parse_reviews(run,file_bytes)
    return {'json_games':games,'xml_games':xml,'activity':activity,'reviews':reviews,'game_genres':genres}, rq, rejected

def join_games(sample, tables, runid, method='merge'):
    xml, games, activity, reviews = (tables[key] for key in ('xml_games','json_games','activity','reviews'))
    for frame in [xml,games,activity]:
        if frame.appid.duplicated().any(): raise AssertionError('Non-unique game key')

    def combine(left, right, indicator=None):
        if method == 'merge':
            return left.merge(right,on='appid',how='left',validate='one_to_one',indicator=indicator or False)
        indexed = right.set_index('appid') if 'appid' in getattr(right,'columns',()) else right
        joined = left.join(indexed,on='appid',how='left',validate='one_to_one')
        if indicator:
            found = joined.appid.isin(indexed.index)
            joined[indicator] = pd.Categorical(np.where(found,'both','left_only'),
                categories=['left_only','right_only','both'])
        return joined

    if method not in ('merge','index'):
        raise ValueError(f'Unsupported join method: {method}')
    basecols=['appid','sample_age_band','sample_volume_band','sampling_weight','hist_price_usd','hist_total_reviews','hist_peak_ccu']
    joined=combine(sample[basecols],games,'json_join')
    joined=combine(joined,xml,'xml_join')
    joined=combine(joined,activity,'activity_join')
    # Aggregation before merging prevents a game-by-review Cartesian multiplication.
    aspect_cols=['aspect_'+x for x in ASPECTS]
    agg=reviews.groupby('appid').agg(review_sample_count=('recommendationid','size'),
        sample_positive_share=('voted_up','mean'),sample_median_playtime=('playtime_at_review_minutes','median'),
        mean_word_count=('word_count','mean'),sample_first_review=('review_created_at_utc','min'),
        sample_last_review=('review_created_at_utc','max'))
    agg=agg.join(reviews.groupby('appid')[aspect_cols].mean().add_suffix('_share'))
    # For vectorisation only, avoid repeated identical text within each game.
    docs=(reviews[reviews.text_usable].drop_duplicates(['appid','review_clean'])
          .groupby('appid').review_clean.agg(' '.join).rename('review_document'))
    joined=combine(combine(joined,agg),docs)
    joined['review_sample_count']=joined.review_sample_count.fillna(0).astype(int)
    joined['review_document']=joined.review_document.fillna('')
    joined['positive_ratio']=joined.xml_percent_positive/100
    joined.loc[~joined.positive_ratio.between(0,1),'positive_ratio']=np.nan
    joined['release_date']=pd.to_datetime(joined.xml_release_unix.where(joined.xml_release_unix>0),unit='s',utc=True)
    fallback=pd.to_datetime(joined.release_date_text,format='mixed',errors='coerce',utc=True)
    joined['release_date']=joined.release_date.fillna(fallback)
    joined['age_days']=(pd.to_datetime(joined.activity_collected_at_utc,utc=True)-joined.release_date).dt.total_seconds()/86400
    joined.loc[joined.age_days<0,'age_days']=np.nan
    joined['log_players']=np.log1p(joined.current_players)
    for src,dst in [('price_usd','log_price'),('age_days','log_age'),('xml_review_count','log_review_count'),('review_sample_count','log_text_count')]:
        joined[dst]=np.log1p(joined[src].where(joined[src]>=0))
    joined['eligible_model']=joined.type.eq('game') & joined.coming_soon.eq(False) & joined.current_players.notna() & \
          joined.xml_review_count.ge(30) & joined.review_sample_count.ge(5) & joined.review_document.str.len().gt(0)
    joined['run_id']=runid
    assert len(joined)==len(sample),'Join changed the number of sampled games'
    assert not joined.appid.duplicated().any()
    assert set(reviews.appid).issubset(set(sample.appid))
    for col in aspect_cols:
        assert reviews[col].isin([0,1]).all()
    return joined

def write_prepared(catalog,sample,tables,runid,rq,rejected,out=OUT,reports=REPORTS):
    out.mkdir(parents=True,exist_ok=True); reports.mkdir(parents=True,exist_ok=True)
    joined, games, xml, activity, reviews = (tables[key] for key in ('analytics','json_games','xml_games','activity','reviews'))
    report={'run_id':runid,'sample_games':len(sample),'json_games':len(games),'xml_games':len(xml),'activity_games':len(activity),
            'reviews':rq,'eligible_games':int(joined.eligible_model.sum()),
            'missing_json':int((joined.json_join!='both').sum()),'missing_xml':int((joined.xml_join!='both').sum()),
            'missing_activity':int((joined.activity_join!='both').sum()),
            'not_game_or_unreleased':int((joined.type.ne('game')|joined.coming_soon.eq(True)).sum()),
            'activity_time_min':str(joined.activity_collected_at_utc.min()),'activity_time_max':str(joined.activity_collected_at_utc.max()),
            'review_time_min':str(reviews.review_created_at_utc.min()),'review_time_max':str(reviews.review_created_at_utc.max()),
            'xml_json_price_disagreements':int(((joined.xml_price_cents/100-joined.price_usd).abs()>.011).sum()),
            'zero_activity_games':int(joined.current_players.eq(0).sum()),'join_row_count_preserved':True}
    for name,df in tables.items(): df.to_parquet(out/(name+'.parquet'),index=False,compression='zstd')
    rejected.to_csv(reports/'rejected_responses.csv',index=False)
    profiles=pd.concat([quality_profile(frame,name) for name,frame in {'catalog':catalog,'sample':sample,**tables}.items()],ignore_index=True)
    profiles.to_csv(reports/'attribute_quality.csv',index=False,encoding='utf-8-sig')
    (reports/'preparation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    aspect_cols=['aspect_'+x for x in ASPECTS]
    manual=reviews[reviews.text_usable].sample(min(50,int(reviews.text_usable.sum())),random_state=42)[
        ['appid','recommendationid','review_clean','voted_up']+aspect_cols].copy()
    for aspect in ASPECTS: manual['manual_'+aspect]=''
    manual.to_csv(reports/'annotation_review_template.csv',index=False,encoding='utf-8-sig')
    store_sqlite(tables,runid,catalog=catalog,out=out,reports=reports)
    return report

def prepare_all():
    run=current_run()
    sample=pd.read_parquet(OUT/'sample.parquet')
    catalog=pd.read_parquet(OUT/'catalog.parquet')
    tables,rq,rejected=prepare_sources(run)
    tables['analytics']=join_games(sample,tables,run.name)
    report=write_prepared(catalog,sample,tables,run.name,rq,rejected)
    return tables,report

def sqlite_value(value):
    if value is pd.NA or value is pd.NaT or value is None: return None
    if isinstance(value,(pd.Timestamp,datetime)): return value.isoformat()
    if isinstance(value,(np.bool_,bool)): return int(value)
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(np.floating,float)): return None if np.isnan(value) else float(value)
    return value

def upsert_frame(con,name,frame,keys,fks=()):
    assert re.fullmatch(r'[a-z_]+',name)
    for col in frame.columns: assert re.fullmatch(r'[a-z_][a-z_0-9]*',col)
    definitions=[]
    for col in frame:
        st=frame[col]
        sqltype='INTEGER' if pd.api.types.is_integer_dtype(st) or pd.api.types.is_bool_dtype(st) else 'REAL' if pd.api.types.is_numeric_dtype(st) else 'TEXT'
        definitions.append(f'"{col}" {sqltype}')
    definitions+=['PRIMARY KEY ('+','.join(keys)+')']+list(fks)
    con.execute(f'CREATE TABLE IF NOT EXISTS {name} ('+','.join(definitions)+')')
    cols=','.join('"'+x+'"' for x in frame.columns); placeholders=','.join('?' for _ in frame.columns)
    updates=','.join(f'"{x}"=excluded."{x}"' for x in frame if x not in keys)
    statement=f'INSERT INTO {name} ({cols}) VALUES ({placeholders}) ON CONFLICT ({",".join(keys)}) DO '+('UPDATE SET '+updates if updates else 'NOTHING')
    values=([sqlite_value(x) for x in row] for row in frame.itertuples(index=False,name=None))
    con.executemany(statement,values)

def store_sqlite(tables,runid,*,catalog=None,out=OUT,reports=REPORTS):
    con=sqlite3.connect(out/'steam_research.sqlite'); con.execute('PRAGMA foreign_keys=ON'); con.execute('PRAGMA journal_mode=WAL')
    try:
        with con:
            if catalog is None:
                catalog=pd.read_parquet(out/'catalog.parquet')
            upsert_frame(con,'catalog_games',catalog,['appid'])
            for name,df in tables.items():
                data=df.copy()
                if 'run_id' not in data: data.insert(0,'run_id',runid)
                keys=['run_id','recommendationid'] if name=='reviews' else ['run_id','appid','genre_id'] if name=='game_genres' else ['run_id','appid']
                upsert_frame(con,name,data,keys,['FOREIGN KEY (appid) REFERENCES catalog_games(appid)'])
            con.execute('CREATE INDEX IF NOT EXISTS ix_reviews_game ON reviews(run_id,appid)')
            con.execute('CREATE INDEX IF NOT EXISTS ix_reviews_created ON reviews(review_created_at_utc)')
        fk=con.execute('PRAGMA foreign_key_check').fetchall()
        integrity=con.execute('PRAGMA integrity_check').fetchone()[0]
        assert not fk and integrity=='ok'
        (reports/'database_check.json').write_text(json.dumps({'integrity':integrity,'foreign_key_violations':fk,
            'rows':{name:con.execute('SELECT COUNT(*) FROM '+name).fetchone()[0] for name in ['catalog_games']+list(tables)}},indent=2),encoding='utf-8')
        con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally: con.close()

if __name__=='__main__':
    tables,report=prepare_all(); print(json.dumps(report,ensure_ascii=False,indent=2,default=str))
