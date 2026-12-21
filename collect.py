"""Fetch genuine XML and JSON responses. Restartable cache; no API keys required.

Default reuses an existing run. --refresh starts a new dated snapshot (old runs remain).
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse, hashlib, json, threading, time, urllib.parse, urllib.request, urllib.error
import pandas as pd
ROOT=Path(__file__).resolve().parent
LOCK=threading.Lock(); LAST={}

def utcnow(): return datetime.now(timezone.utc).isoformat()
def request(url,params,dest,refresh=False):
    meta=dest.with_suffix(dest.suffix+'.meta.json')
    if dest.exists() and meta.exists() and not refresh:
        cached=json.loads(meta.read_text(encoding='utf-8'))
        if cached['url']!=url or cached['params']!=params:
            raise ValueError('Cached request parameters changed; start a new run with --refresh')
        return dest.read_bytes()
    host=urllib.parse.urlparse(url).netloc
    full=url+'?'+urllib.parse.urlencode(params)
    last_error=None
    for attempt in range(4):
        with LOCK:
            gap=1.7 if host=='store.steampowered.com' else .55
            wait=LAST.get(host,0)+gap-time.monotonic()
            if wait>0: time.sleep(wait)
            LAST[host]=time.monotonic()
        try:
            started=utcnow()
            req=urllib.request.Request(full,headers={'User-Agent':'CourseResearch/1.0 (academic analysis)'})
            with urllib.request.urlopen(req,timeout=35) as resp:
                body=resp.read(); status=resp.status; ctype=resp.headers.get('Content-Type')
            if dest.suffix=='.json': json.loads(body)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(body)
            record={'url':url,'params':params,'request_started_at_utc':started,'collected_at_utc':utcnow(),
                    'http_status':status,'content_type':ctype,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)}
            meta.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            return body
        except urllib.error.HTTPError as e:
            last_error=f'HTTP {e.code}'
            if e.code not in [429,500,502,503,504]: break
            time.sleep(min(45,float(e.headers.get('Retry-After',5*(attempt+1)))))
        except Exception as e:
            last_error=f'{type(e).__name__}: {e}'; time.sleep(2*(attempt+1))
    raise RuntimeError(f'{url}: {last_error}')

def get_game(appid,run,cutoff,end):
    errors=[]
    calls=[('details','https://store.steampowered.com/api/appdetails',{'appids':appid,'cc':'US','l':'english'}),
           ('players','https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/',{'appid':appid})]
    for kind,url,params in calls:
        try: request(url,params,run/kind/f'{appid}.json')
        except Exception as e: errors.append({'appid':appid,'source':kind,'error':str(e)})
    cursor='*'; total=0
    for page in range(2):
        inp={'appid':appid,'filter':1,'languages':['english'],'num_per_page':50,'purchase_type':1,'review_type':0,
             'cursor':cursor,'date_range_start':cutoff,'date_range_end':end,'filter_offtopic_activity':True}
        try:
            data=json.loads(request('https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/',
                                  {'input_json':json.dumps(inp,separators=(',',':'))},run/'reviews'/f'{appid}_{page}.json'))
            payload=data.get('response',data); rev=payload.get('reviews',[]); total+=len(rev)
            new_cursor=payload.get('cursor')
            if not rev or not new_cursor or new_cursor==cursor: break
            cursor=new_cursor
        except Exception as e:
            errors.append({'appid':appid,'source':'reviews','error':str(e)}); break
    return {'appid':appid,'downloaded_reviews':total,'errors':errors}

def collect(refresh=False,limit=None,workers=3):
    plan=json.loads((ROOT/'analysis_plan.json').read_text(encoding='utf-8'))
    current=ROOT/'data'/'raw'/'current_run.json'
    if current.exists() and not refresh:
        config=json.loads(current.read_text(encoding='utf-8')); run=ROOT/config['path']
    else:
        now=datetime.now(timezone.utc); run=ROOT/'data'/'raw'/('steam_'+now.strftime('%Y%m%dT%H%M%SZ'))
        config={'path':run.relative_to(ROOT).as_posix(),'started_at_utc':now.isoformat(),
                'review_start_unix':int((now-timedelta(days=365)).timestamp()),'review_end_unix':int(now.timestamp()),
                'language':'english','region':'US','review_cap_per_game':100,'review_page_size':50}
        current.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    run.mkdir(parents=True,exist_ok=True)
    (run/'run_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    sample=pd.read_parquet(ROOT/'data'/'processed'/'sample.parquet')
    ids=sample.appid.astype(int).tolist()
    if limit: ids=ids[:limit]
    xml_errors=[]
    for i in range(0,len(ids),40):
        batch=ids[i:i+40]
        inp={'ids':[{'appid':x} for x in batch],'context':{'language':'english','country_code':'US'},
             'data_request':{'include_basic_info':True,'include_categories':True,'include_tag_count':10,
                             'include_release':True,'include_platforms':True,'include_reviews':True,'include_best_purchase_option':True}}
        try:
            request('https://api.steampowered.com/IStoreBrowseService/GetItems/v1/',
                    {'input_json':json.dumps(inp,separators=(',',':')),'format':'xml'},run/'xml'/f'batch_{i:04d}.xml')
        except Exception as e: xml_errors.append({'batch':i,'error':str(e)})
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(get_game,x,run,config['review_start_unix'],config['review_end_unix']):x for x in ids}
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%10==0 or len(results)==len(ids):
                print('Games',len(results),'/',len(ids),'reviews',sum(x['downloaded_reviews'] for x in results),
                      'errors',sum(len(x['errors']) for x in results),flush=True)
                (run/'collection_progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'completed_at_utc':utcnow(),'requested':len(ids),'results':results,'xml_errors':xml_errors}
    (run/'collection_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Run:',run,flush=True)
    return run

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--refresh',action='store_true'); parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=3); args=parser.parse_args()
    collect(args.refresh,args.limit,args.workers)
