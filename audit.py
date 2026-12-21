"""Check source coverage, cached payload integrity, joins and modelling isolation."""
import hashlib,json,sqlite3
import pandas as pd
from prepare import ROOT,OUT,REPORTS,current_run

SOURCE_FIELDS={
 'catalog':{'format':'CSV → реляционная таблица',
   'categorical':['genres','developers','publishers'],
   'numeric':['hist_price_usd','hist_peak_ccu','hist_total_reviews']},
 'xml_games':{'format':'Нативный XML Steam',
   'categorical':['xml_is_free','xml_multiplayer','xml_platform_set','xml_deck_category'],
   'numeric':['xml_review_count','xml_percent_positive','xml_tag_weight_sum','xml_price_cents']},
 'json_games':{'format':'JSON API магазина Steam',
   'categorical':['genre_primary','is_free','os_set','multiplayer'],
   'numeric':['price_usd','dlc_count','achievements_count','discount_percent']},
 'reviews':{'format':'Неструктурированные тексты и метаданные JSON',
   'categorical':['voted_up','steam_purchase','received_for_free','written_during_early_access'],
   'numeric':['playtime_at_review_minutes','votes_up','votes_funny','comment_count','word_count']}}

def audit_sources():
    rows=[]
    for name,spec in SOURCE_FIELDS.items():
        df=pd.read_parquet(OUT/(name+'.parquet'))
        for kind in ['categorical','numeric']:
            for col in spec[kind]:
                rows.append({'dataset':name,'format':spec['format'],'kind':kind,'attribute':col,
                             'rows':len(df),'non_missing':int(df[col].notna().sum()),
                             'distinct':int(df[col].nunique())})
    fields=pd.DataFrame(rows)
    counts=fields[fields.distinct>1].groupby(['dataset','kind']).size().unstack(fill_value=0)
    counts['passes_3_plus_3']=(counts.categorical>=3)&(counts.numeric>=3)
    assert counts.passes_3_plus_3.all(),counts
    fields.to_csv(REPORTS/'source_aspects.csv',index=False,encoding='utf-8-sig')
    counts.to_csv(REPORTS/'source_compliance.csv',encoding='utf-8-sig')
    return fields,counts

def validate():
    _,counts=audit_sources()
    sample=pd.read_parquet(OUT/'sample.parquet'); games=pd.read_parquet(OUT/'analytics.parquet')
    reviews=pd.read_parquet(OUT/'reviews.parquet'); config=json.loads((current_run()/'run_config.json').read_text())
    assert len(games)==len(sample) and games.appid.is_unique
    assert reviews.recommendationid.is_unique and set(reviews.appid)<=set(sample.appid)
    assert reviews.timestamp_created.between(config['review_start_unix'],config['review_end_unix']).all()
    assert reviews.language.eq('english').all()
    assert games.current_players.dropna().ge(0).all()
    assert games.price_usd.dropna().ge(0).all()
    assert games.positive_ratio.dropna().between(0,1).all()
    sha_count=0
    for meta in current_run().rglob('*.meta.json'):
        content=json.loads(meta.read_text(encoding='utf-8'))
        payload=meta.with_name(meta.name.removesuffix('.meta.json'))
        assert hashlib.sha256(payload.read_bytes()).hexdigest()==content['sha256'],payload
        sha_count+=1
    with sqlite3.connect(OUT/'steam_research.sqlite') as con:
        assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert not con.execute('PRAGMA foreign_key_check').fetchall()
        sql_count=con.execute('SELECT COUNT(*) FROM analytics WHERE run_id=?',(config['path'].split('/')[-1],)).fetchone()[0]
        assert sql_count==len(games)
    split=pd.read_csv(REPORTS/'model_split.csv')
    assert split.appid.is_unique and set(split.appid)==set(games.loc[games.eligible_model,'appid'])
    vector=json.loads((REPORTS/'vectorisation_report.json').read_text())
    assert not set(vector['train_game_ids'])&set(vector['test_game_ids'])
    assert set(vector['train_game_ids'])==set(split.loc[split.split=='train','appid'])
    features=pd.read_csv(REPORTS/'model_feature_names.csv').feature
    assert not features.str.contains(r'num__(?:log_players|current_players|hist_peak_ccu)$',regex=True).any()
    coverage=games.groupby(['sample_age_band','sample_volume_band']).agg(
        selected=('appid','size'),model_eligible=('eligible_model','sum'),
        reviews=('review_sample_count','sum'),median_players=('current_players','median')).reset_index()
    coverage.to_csv(REPORTS/'sample_coverage.csv',index=False)
    result={'all_checks_passed':True,'raw_files_sha256_checked':sha_count,
            'source_formats_passed':int(counts.passes_3_plus_3.sum()),
            'sample_games':len(games),'reviews':len(reviews),'model_games':int(games.eligible_model.sum()),
            'checks':['3 categorical + 3 numeric varying aspects per source','SHA-256 cached responses',
                      'one game per analytical row','unique review keys','review dates and language',
                      'valid numeric ranges','SQLite integrity and foreign keys',
                      'disjoint training/test games','target absent from numeric features']}
    (REPORTS/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__': print(json.dumps(validate(),ensure_ascii=False,indent=2))
