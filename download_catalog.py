"""Download an immutable author-published Steam catalogue and record provenance."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, urllib.request
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'raw'; RAW.mkdir(parents=True,exist_ok=True)
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'CourseResearch/1.0'}),timeout=120)
if __name__=='__main__':
    revision='1f50c97c49e4e902cde59c88137708a646163b30'
    meta=json.load(get('https://huggingface.co/api/datasets/FronkonGames/steam-games-dataset/revision/'+revision))
    tree=json.load(get(f'https://huggingface.co/api/datasets/FronkonGames/steam-games-dataset/tree/{revision}?recursive=true&expand=true'))
    (RAW/'catalog_metadata.json').write_text(json.dumps({'dataset':meta,'files':tree},ensure_ascii=False,indent=2),encoding='utf-8')
    for f in tree: print(f.get('path'),f.get('size'),f.get('lastCommit'),flush=True)
    # Read the author's CSV to check its original schema, without a derived mirror.
    filename='games.csv'
    url=f'https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/{revision}/{filename}'
    dest=RAW/filename
    digest=hashlib.sha256(); size=0
    if not dest.exists():
        with get(url) as resp, dest.with_suffix('.part').open('wb') as out:
            while chunk:=resp.read(1024*1024):
                out.write(chunk); digest.update(chunk); size+=len(chunk)
                if size%(32*1024*1024)==0: print('Downloaded MB',size//1024//1024,flush=True)
        dest.with_suffix('.part').replace(dest)
    else:
        with dest.open('rb') as inp:
            while chunk:=inp.read(1024*1024): digest.update(chunk); size+=len(chunk)
    manifest_path=RAW/'catalog_manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['revision']!=revision or old['sha256']!=digest.hexdigest():
            raise ValueError('Existing catalogue does not match the frozen source manifest')
    else:
        manifest={'source':'FronkonGames Steam Games Dataset','url':url,'revision':revision,'dataset_last_modified':meta['lastModified'],'file_metadata':next(f for f in tree if f['path']==filename),'downloaded_at_utc':datetime.now(timezone.utc).isoformat(),'sha256':digest.hexdigest(),'bytes':size,'observation_time':'Not supplied per row by publisher; download and commit dates are not observation dates.'}
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',size,'bytes',flush=True)
