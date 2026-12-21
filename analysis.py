"""CRISP-DM 2.4: hypothesis test, leakage-safe ML, TF-IDF, themes and clustering."""
from pathlib import Path
from time import perf_counter
import json, platform
import numpy as np
import pandas as pd
from scipy import stats,sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split,KFold,cross_val_score
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score,silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
import sklearn
from prepare import ASPECTS,ROOT,OUT,REPORTS

SEED=42
NUM=['log_price','log_age','log_review_count','log_text_count','discount_percent']
CAT=['genre_primary','is_free','multiplayer','os_set']
EXTRA=['positive_ratio','sample_positive_share','mean_word_count']+['aspect_'+x+'_share' for x in ASPECTS]
FIGURES=REPORTS/'figures'

def make_pipeline(kind,extended=False):
    numeric=NUM+EXTRA if extended else NUM
    transforms=[('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),numeric),
                ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',min_frequency=5))]),CAT)]
    if extended:
        transforms.append(('text',TfidfVectorizer(stop_words='english',max_features=3000,min_df=2,max_df=.98,
                                                ngram_range=(1,2),sublinear_tf=True),'review_document'))
    prep=ColumnTransformer(transforms,sparse_threshold=1.0)
    model=Ridge(alpha=10,solver='lsqr') if kind=='Ridge' else RandomForestRegressor(
        n_estimators=200,min_samples_leaf=4,max_features=.8,random_state=SEED,n_jobs=1)
    return Pipeline([('prepare',prep),('model',model)])

def score(y,pred):
    return {'MAE_log':mean_absolute_error(y,pred),'RMSE_log':root_mean_squared_error(y,pred),'R2_log':r2_score(y,pred),
            'MAE_players':mean_absolute_error(np.expm1(y),np.maximum(0,np.expm1(pred)))}

def plot_save(name):
    plt.tight_layout(); plt.savefig(FIGURES/(name+'.png'),dpi=160,bbox_inches='tight'); plt.close()

def descriptive_plots(df):
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    plt.figure(figsize=(8,4)); plt.hist(df.log_players.dropna(),bins=25,color='#386b9d')
    plt.xlabel('log(1 + число активных игроков)'); plt.ylabel('Количество игр'); plt.title('Распределение текущей активности в выборке')
    plot_save('01_activity_distribution')
    plt.figure(figsize=(8,5)); colors=df.positive_ratio.fillna(.5)
    sc=plt.scatter(df.log_review_count,df.log_players,c=colors,cmap='viridis',s=24,alpha=.8)
    plt.colorbar(sc,label='Доля положительных оценок'); plt.xlabel('log(1 + число отзывов)'); plt.ylabel('log(1 + число игроков)')
    plt.title('Объём отзывов и активность игроков'); plot_save('02_reviews_activity')
    summary=df.groupby('genre_primary').agg(n=('appid','size'),median_players=('current_players','median')).query('n>=8').sort_values('median_players')
    summary.to_csv(REPORTS/'genre_summary.csv',encoding='utf-8-sig')
    plt.figure(figsize=(8,5)); plt.barh(summary.index,summary.median_players,color='#3d8c80')
    plt.xlabel('Медиана текущего числа игроков'); plt.title('Жанры с не менее чем 8 играми')
    plot_save('03_genres')
    grp=df.groupby(['is_free','multiplayer'],dropna=False).agg(n=('appid','size'),median_players=('current_players','median'),rating=('positive_ratio','median'))
    grp.to_csv(REPORTS/'business_segments.csv',encoding='utf-8-sig')
    plt.figure(figsize=(8,4)); plt.scatter(df.age_days/365.25,df.log_players,c=df.is_free.astype(str).map({'True':'#d49d39','False':'#386b9d'}).fillna('gray'),alpha=.6,s=23)
    plt.xlabel('Возраст игры, лет'); plt.ylabel('log(1 + число игроков)'); plt.title('Возраст и активность: синий — платные, жёлтый — бесплатные')
    plot_save('04_age_activity')
    fields=['log_players','log_review_count','positive_ratio','log_price','log_age','sample_positive_share']
    corr=df[fields].corr(method='spearman'); corr.to_csv(REPORTS/'spearman_matrix.csv')
    plt.figure(figsize=(8,6)); plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); plt.colorbar(label='Корреляция Спирмена')
    labels=['Активность (log1p)','Число оценок (log1p)','Общий рейтинг','Цена (log1p)','Возраст (log1p)','Оценки в корпусе']
    plt.xticks(range(len(fields)),labels,rotation=50,ha='right'); plt.yticks(range(len(fields)),labels)
    for i in range(len(fields)):
        for j in range(len(fields)):
            v=corr.iloc[i,j]
            plt.text(j,i,f'{v:.2f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=9)
    plt.title('Связи между показателями'); plot_save('05_correlations')

def modelling(df, model_timings=None):
    data=df[df.eligible_model].copy().sort_values('appid').reset_index(drop=True)
    if len(data)<100: raise ValueError(f'Only {len(data)} eligible games: do not claim a reliable ML hypothesis test')
    for col in CAT: data[col]=data[col].astype('string').fillna('Unknown').astype(str)
    data[NUM+EXTRA]=data[NUM+EXTRA].astype(float)
    # One row per app: no review from a held-out game can enter training.
    tr,te=train_test_split(np.arange(len(data)),test_size=.25,random_state=SEED)
    train,test=data.iloc[tr],data.iloc[te]
    assert not set(train.appid)&set(test.appid)
    split=data[['appid']].copy(); split['split']='train'; split.loc[te,'split']='test'; split.to_csv(REPORTS/'model_split.csv',index=False)
    ytr=train.log_players.to_numpy(); yte=test.log_players.to_numpy()
    cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
    cvrows=[]; fitted={}; testrows=[]; predictions={}
    # Family selection uses only baseline CV in training data, never the final test scores.
    for kind in ['Ridge','RandomForest']:
        for extended in [False,True]:
            name=kind+('_extended' if extended else '_baseline')
            pipe=make_pipeline(kind,extended)
            started=perf_counter()
            maes=-cross_val_score(pipe,train,ytr,cv=cv,scoring='neg_mean_absolute_error',n_jobs=1)
            cv_s=perf_counter()-started
            cvrows.append({'model':name,'cv_MAE_log_mean':maes.mean(),'cv_MAE_log_std':maes.std(ddof=1),
                           **{f'fold_{i+1}':float(x) for i,x in enumerate(maes)}})
            started=perf_counter()
            pipe.fit(train,ytr)
            fitted_at=perf_counter()
            pred=pipe.predict(test)
            predicted_at=perf_counter()
            fitted[name]=pipe; predictions[name]=pred
            if model_timings is not None:
                model_timings.append({'model':name,'cv_s':cv_s,'fit_s':fitted_at-started,
                    'predict_s':predicted_at-fitted_at,'fit_predict_s':predicted_at-started})
            testrows.append({'model':name,**score(yte,pred)})
    baseline_scores={x['model'].replace('_baseline',''):x['cv_MAE_log_mean'] for x in cvrows if x['model'].endswith('_baseline')}
    family=min(baseline_scores,key=baseline_scores.get)
    base=family+'_baseline'; ext=family+'_extended'
    dummy_train=np.zeros((len(train),1))
    dummy_test=np.zeros((len(test),1))
    started=perf_counter()
    dummy=DummyRegressor(strategy='median').fit(dummy_train,ytr)
    fitted_at=perf_counter()
    dpred=dummy.predict(dummy_test)
    predicted_at=perf_counter()
    predictions['Dummy_median']=dpred
    if model_timings is not None:
        model_timings.append({'model':'Dummy_median','cv_s':None,'fit_s':fitted_at-started,
            'predict_s':predicted_at-fitted_at,'fit_predict_s':predicted_at-started})
    testrows.append({'model':'Dummy_median',**score(yte,dpred)})
    pd.DataFrame(cvrows).to_csv(REPORTS/'cross_validation.csv',index=False)
    scores=pd.DataFrame(testrows); scores.to_csv(REPORTS/'model_metrics.csv',index=False)
    errors_base=np.abs(yte-predictions[base]); errors_ext=np.abs(yte-predictions[ext]); diff=errors_base-errors_ext
    rng=np.random.default_rng(SEED); bootstrap=diff[rng.integers(0,len(diff),(5000,len(diff)))].mean(axis=1)
    ci=np.quantile(bootstrap,[.025,.975]); improvement=1-errors_ext.mean()/errors_base.mean()
    supported=bool(improvement>=.05 and ci[0]>0)
    result={'hypothesis_supported':supported,'decision':'Поддержана в пределах выборки' if supported else 'Не получила достаточной поддержки в пределах выборки',
            'selected_family_by_training_baseline_cv':family,'train_games':len(train),'test_games':len(test),
            'baseline_test_MAE_log':float(errors_base.mean()),'extended_test_MAE_log':float(errors_ext.mean()),
            'relative_MAE_improvement':float(improvement),'paired_MAE_difference':float(diff.mean()),
            'paired_bootstrap_95_CI':[float(x) for x in ci],'bootstrap_repeats':5000,
            'support_rule':'relative improvement >= 0.05 and lower 95% CI of paired MAE difference > 0',
            'interpretation':'One contemporaneous snapshot and a selected sample; not a causal effect and not a forecast.',
            'CI_scope':'Conditional uncertainty over held-out games for these fitted models; does not cover resampling/retraining or the full Steam population.'}
    (REPORTS/'hypothesis_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    out=test[['appid','name','current_players','log_players']].copy()
    for name,pred in predictions.items(): out[name]=pred
    out.to_csv(REPORTS/'test_predictions.csv',index=False,encoding='utf-8-sig')
    plt.figure(figsize=(8,4)); plt.barh(scores.model,scores.MAE_log,color=['#386b9d','#3d8c80','#386b9d','#3d8c80','#969696'])
    plt.xlabel('MAE на отложенных играх, log(1 + число игроков)'); plt.title('Качество моделей на одной тестовой выборке')
    plot_save('06_model_errors')
    plt.figure(figsize=(6,5)); plt.scatter(yte,predictions[ext],alpha=.65,color='#386b9d'); lo=min(yte.min(),predictions[ext].min()); hi=max(yte.max(),predictions[ext].max())
    plt.plot([lo,hi],[lo,hi],'--',color='gray'); plt.xlabel('Наблюдаемая активность, log1p'); plt.ylabel('Оценка модели, log1p'); plt.title(ext)
    plot_save('07_predictions')
    # Persist the actual sparse matrix; fitting uses training data only.
    prep=fitted[ext].named_steps['prepare']; xtr=prep.transform(train); xte=prep.transform(test)
    sparse.save_npz(OUT/'model_train_features.npz',sparse.csr_matrix(xtr)); sparse.save_npz(OUT/'model_test_features.npz',sparse.csr_matrix(xte))
    feature_names=prep.get_feature_names_out()
    pd.DataFrame({'feature':feature_names}).to_csv(REPORTS/'model_feature_names.csv',index=False)
    (REPORTS/'vectorisation_report.json').write_text(json.dumps({'train_shape':list(xtr.shape),'test_shape':list(xte.shape),
        'train_nonzero':int(sparse.csr_matrix(xtr).nnz),'train_game_ids':train.appid.tolist(),'test_game_ids':test.appid.tolist(),
        'vocabulary_fitted_on':'training games only; refitted inside each CV fold'},indent=2),encoding='utf-8')
    return scores,result,data

def themes_and_clusters(data,reviews):
    # Descriptive topics are explicitly separate from the predictive pipelines.
    texts=reviews[reviews.text_usable].drop_duplicates(['appid','review_clean']).copy()
    vector=TfidfVectorizer(stop_words='english',min_df=3,max_df=.95,max_features=5000,ngram_range=(1,2))
    mat=vector.fit_transform(texts.review_clean)
    n=min(6,mat.shape[0]-1,mat.shape[1]-1)
    nmf=NMF(n_components=n,init='nndsvda',random_state=SEED,max_iter=500)
    weights=nmf.fit_transform(mat); vocab=vector.get_feature_names_out()
    topic_rows=[]
    for i,component in enumerate(nmf.components_):
        topic_rows.append({'topic':i,'top_terms':', '.join(vocab[component.argsort()[-12:][::-1]])})
    pd.DataFrame(topic_rows).to_csv(REPORTS/'text_topics.csv',index=False,encoding='utf-8-sig')
    texts['topic']=weights.argmax(axis=1)
    texts.loc[weights.sum(axis=1)==0,'topic']=-1
    texts[['appid','recommendationid','topic']].to_parquet(OUT/'review_topics.parquet',index=False)
    sparse.save_npz(OUT/'review_tfidf.npz',mat)
    pd.DataFrame({'term':vocab}).to_csv(REPORTS/'text_vocabulary.csv',index=False)
    prevalence=reviews.groupby('voted_up')[['aspect_'+x for x in ASPECTS]].mean().T
    prevalence.to_csv(REPORTS/'aspect_prevalence.csv')
    labels={'aspect_technical':'Техническое состояние','aspect_gameplay':'Игровые механики','aspect_story':'Сюжет',
            'aspect_price_value':'Цена и ценность','aspect_community':'Сообщество'}
    ax=prevalence.rename(index=labels,columns={False:'Не рекомендуют',True:'Рекомендуют'}).plot.barh(figsize=(8,5),color=['#c16a54','#3d8c80'])
    ax.legend(title='Рекомендация автора')
    plt.xlabel('Доля отзывов с упоминанием темы'); plt.title('Автоматическая разметка по словарям'); plot_save('08_review_aspects')
    cluster_cols=['log_price','log_age','discount_percent','positive_ratio','sample_positive_share','mean_word_count']
    prep=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    x=prep.fit_transform(data[cluster_cols])
    comparisons=[]; solutions={}
    for k in range(2,7):
        model=KMeans(n_clusters=k,random_state=SEED,n_init=20); labels=model.fit_predict(x)
        comparisons.append({'k':k,'silhouette':silhouette_score(x,labels)}); solutions[k]=labels
    compare=pd.DataFrame(comparisons); k=int(compare.loc[compare.silhouette.idxmax(),'k'])
    clustered=data[['appid','name','current_players']+cluster_cols].copy(); clustered['cluster']=solutions[k]
    clustered.to_parquet(OUT/'clusters.parquet',index=False)
    compare.to_csv(REPORTS/'cluster_selection.csv',index=False)
    clustered.groupby('cluster').agg(n=('appid','size'),median_players=('current_players','median'),median_rating=('positive_ratio','median'),median_log_price=('log_price','median')).to_csv(REPORTS/'cluster_profiles.csv')
    plt.figure(figsize=(7,4)); plt.plot(compare.k,compare.silhouette,marker='o',color='#386b9d'); plt.xlabel('Количество групп k'); plt.ylabel('Коэффициент силуэта'); plt.title('Выбор числа кластеров без использования активности как признака')
    plot_save('09_cluster_selection')
    return {'review_tfidf_shape':list(mat.shape),'topics':n,'chosen_k':k,'best_silhouette':float(compare.silhouette.max())}

def analyse(stage_timings=None, model_timings=None):
    started=perf_counter()
    df=pd.read_parquet(OUT/'analytics.parquet'); reviews=pd.read_parquet(OUT/'reviews.parquet')
    descriptive_plots(df[df.type.eq('game')])
    described_at=perf_counter()
    scores,result,data=modelling(df,model_timings)
    modelled_at=perf_counter()
    text_report=themes_and_clusters(data,reviews)
    valid=data[['positive_ratio','log_players']].dropna(); rho,p=stats.spearmanr(valid.positive_ratio,valid.log_players)
    exploratory={'n':len(valid),'spearman_rating_activity':float(rho),'p_value_exploratory':float(p),
        'note':'Unadjusted exploratory association; the prespecified hypothesis is assessed by the held-out model comparison.'}
    (REPORTS/'exploratory_statistics.json').write_text(json.dumps(exploratory,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORTS/'text_cluster_report.json').write_text(json.dumps(text_report,indent=2),encoding='utf-8')
    (REPORTS/'environment.json').write_text(json.dumps({'python':platform.python_version(),'pandas':pd.__version__,
        'numpy':np.__version__,'sklearn':sklearn.__version__,'seed':SEED},indent=2),encoding='utf-8')
    if stage_timings is not None:
        ended=perf_counter()
        stage_timings.update(descriptive=described_at-started,regression=modelled_at-described_at,
            text_and_clusters=ended-modelled_at,analysis=ended-started)
    return scores,result,text_report

if __name__=='__main__':
    scores,result,other=analyse(); print(scores.to_string(index=False)); print(json.dumps(result,ensure_ascii=False,indent=2)); print(other)
