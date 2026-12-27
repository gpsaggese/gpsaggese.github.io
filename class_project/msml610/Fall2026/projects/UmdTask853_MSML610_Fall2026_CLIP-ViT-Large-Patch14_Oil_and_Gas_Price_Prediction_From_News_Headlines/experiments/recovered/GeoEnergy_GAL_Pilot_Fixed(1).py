"""Read-only inputs. Run with Drive mounted in the current CPU Colab.
One randomly chosen energy record per route/quarter selects a GKG batch.
All eligible energy records in the selected batches are audited. This is
a coverage pilot, not a representative population estimate or price test.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from zipfile import ZipFile
from collections import Counter
from io import BytesIO
import pandas as pd
import re, json, html, gzip, time, random, hashlib

ROOT=Path('/content/drive/MyDrive/GeoEnergy')
BASE='https://data.gdeltproject.org/'
def fetch(path):
    for i in range(3):
        try:
            with urlopen(Request(BASE+path,headers={'User-Agent':'GeoEnergy academic pilot/1.0'}),timeout=25) as r:
                return r.read()
        except HTTPError as exc:
            if exc.code==404: return None
            if exc.code in (401,403,429): raise
            if i==2: raise
        except OSError:
            if i==2: raise
        time.sleep(2**i)

def clean(s):
    s=html.unescape(str(s or ''))
    return ' '.join(re.sub(r'<[^>]*(?:>|$)|https?://\S+', ' ',s).split())

def norm(s):
    return ' '.join(re.findall(r'\w+',clean(s).casefold()))

import os
INDEX=Path("fusion_v5/extension_v1/month_index.parquet")
OLD=Path("data/processed/gdelt/direct_events_cpu_v1")
NEW=INDEX.parent/"direct_events_2024_2025"

def locate(preferred):
    def has_data(r):
        return (r/INDEX).is_file() or ((r/OLD).is_dir() and (r/NEW).is_dir())
    if has_data(preferred):
        return preferred
    home=preferred.parent
    if not home.is_dir():
        raise FileNotFoundError(f"Drive unavailable at {home}. Mount the account with GeoEnergy.")
    print("Looking for the GeoEnergy monthly folders under",home,flush=True)
    choices=[]
    for folder,dirs,files in os.walk(home):
        here=Path(folder)
        if 'fusion_v5' in dirs and has_data(here):
            choices.append(here)
            dirs.clear()
        if len(here.relative_to(home).parts)>=5:
            dirs.clear()
        dirs[:]=[s for s in dirs if not s.startswith('.') and s not in ('fusion_v6','node_modules')]
    if len(choices)==1:
        return choices[0]
    if choices:
        raise RuntimeError(f"Multiple projects: {choices}. Call main(Path('chosen project path')).")
    raise FileNotFoundError(f"No project inputs under {home} within five levels. "
        f"Expected index: {preferred/INDEX}. Filtered history visible: {(preferred/OLD).is_dir()}. "
        f"Filtered extension visible: {(preferred/NEW).is_dir()}. "
        "Check the Drive account or add a shortcut to the original GeoEnergy folder in My Drive.")

def sample(root):
    idx=root/INDEX
    paths={}
    if idx.is_file():
        table=pd.read_parquet(idx,columns=["month","path"])
        if table.month.astype(str).duplicated().any():
            raise ValueError("Duplicate months in index")
        paths=dict(zip(table.month.astype(str),table.path.astype(str)))
        print("Index loaded",idx)
    else:
        print("Index absent. Reading the two original V5 filtered data folders directly.")
    rng=random.Random(610)
    parts=[]
    for year in range(2020,2026):
        for quarter in range(4):
            month=f'{year}-{quarter*3+rng.randint(1,3):02d}'
            rel=Path(paths.get(month,""))
            path=root/rel
            if rel.is_absolute() or ".." in rel.parts or not path.is_file():
                path=root/(OLD if year<2024 else NEW)/(month+".parquet")
            if not path.is_file():
                raise FileNotFoundError(f"Required filtered month absent: {path}. Check original project access.")
            g=pd.read_parquet(path,columns=['record_id','observed','headline','oil','gas'])
            g['observed']=pd.to_datetime(g.observed,utc=True)
            g['stamp']=g.record_id.str.extract(r'^(\d{14})-',expand=False)
            if g.stamp.isna().any(): raise ValueError(f'Unexpected GKG ID in {path}')
            if not (g.oil|g.gas).all(): raise ValueError(f'Unexpected route in {path}')
            stamps=set()
            for j,route in enumerate(['oil','gas']):
                weekend=(quarter+year+j)%4==0
                group=g.loc[g[route] & ((g.observed.dt.dayofweek>=5)==weekend)]
                if group.empty: raise ValueError(f'Empty sample {month} {route}')
                stamps.add(rng.choice(sorted(group.stamp.tolist())))
            parts.append(g.loc[g.stamp.isin(stamps)])
    return pd.concat(parts,ignore_index=True).drop_duplicates('record_id').sort_values('record_id')

def recover(stamp,ids):
    data=fetch('gdeltv2/'+stamp+'.gkg.csv.zip')
    if data is None: return {}
    out={}
    with ZipFile(BytesIO(data)) as z, z.open(z.namelist()[0]) as stream:
        for line in stream:
            fields=line.decode('utf8','replace').rstrip('\r\n').split('\t')
            if len(fields)<5 or fields[0] not in ids: continue
            if fields[4].startswith(('https://','http://')):
                if fields[0] in out and out[fields[0]]!=fields[4]:
                    raise ValueError('Conflicting URLs for '+fields[0])
                out[fields[0]]=fields[4]
    return out

def search(ts,urls):
    data=fetch('gdeltv3/gal/'+ts.strftime('%Y%m%d%H%M%S')+'.gal.json.gz')
    if data is None: return '404',[]
    hits=[]
    for line in gzip.decompress(data).splitlines():
        try: a=json.loads(line)
        except (ValueError,UnicodeError): continue
        if isinstance(a,dict) and a.get('url') in urls:
            hits.append((ts,a))
    return 'ok',hits

def audit(stamp,g):
    urls=recover(stamp,set(g.record_id))
    wanted=set(urls.values())
    start=pd.to_datetime(stamp,format='%Y%m%d%H%M%S',utc=True)
    status=Counter()
    matches={}
    if wanted:
        # Chronological groups stop once each URL has appeared. Never use a
        # later revision to replace an earlier empty description.
        window=pd.date_range(start-pd.Timedelta(minutes=30),periods=61,freq='min')
        with ThreadPoolExecutor(4) as pool:
            for k in range(0,61,4):
                for state,hits in pool.map(lambda ts:search(ts,wanted),window[k:k+4]):
                    status[state]+=1
                    for ts,a in hits: matches.setdefault(a['url'],(ts,a))
                if len(matches)==len(wanted): break
    rows=[]
    for r in g.itertuples(index=False):
        url=urls.get(r.record_id,'')
        ts,a=matches.get(url,(pd.NaT,{}))
        cutoff=r.observed.normalize()+pd.Timedelta(days=1)
        # File timestamps are archive proxies, not proof of live availability.
        timely=bool(a) and max(start,ts,r.observed)<cutoff
        title=norm(r.headline)
        same=bool(title) and title==norm(a.get('title'))
        raw=str(a.get('desc') or '')
        desc=clean(raw)
        new=len(set(norm(desc).split())-set(title.split()))
        rich=(len(desc)>=40 and new>=5 and not re.search(r'<img|https?://|javascript:',raw,re.I))
        rows.append(dict(**r._asdict(),url=url,got_url=bool(url),matched=bool(a),
            domain=a.get('domain',''),language=a.get('lang',''),gal_title=a.get('title',''),
            description=desc,gal_file_utc=ts,cutoff_utc=cutoff,timely=timely,
            title_agrees=same,new_words=new,extra_text=rich,usable=bool(timely and same and rich),
            files_ok=status['ok'],files_404=status['404']))
    return pd.DataFrame(rows)

def main(root=ROOT):
    root=locate(Path(root))
    print("Project selected",root,flush=True)
    g=sample(root)
    out=root/'fusion_v6/gal_enrichment_v1/energy_pilot_v1'
    out.mkdir(parents=True,exist_ok=True)
    print('Selected',g.stamp.nunique(),'batches,',len(g),'energy records',flush=True)
    results=[]
    for i,(stamp,group) in enumerate(g.groupby('stamp'),1):
        tag=hashlib.sha256(group.to_csv(index=False).encode()).hexdigest()[:12]
        p=out/f'{stamp}_{tag}.parquet'
        if p.exists(): a=pd.read_parquet(p)
        else:
            a=audit(stamp,group)
            if not a.got_url.any() or not a.files_ok.any():
                print('No GKG URL or GAL files for',stamp,'| included as failures, retry on rerun')
            else:
                tmp=p.with_suffix('.tmp')
                a.to_parquet(tmp,index=False)
                tmp.replace(p)
        results.append(a)
        print(i,stamp,'matched',int(a.matched.sum()),'usable',int(a.usable.sum()),'of',len(a),flush=True)
    m=pd.concat(results,ignore_index=True)
    assert m.record_id.is_unique and len(m)==len(g)
    m.to_parquet(out/'audit.parquet',index=False)
    m['year']=m.observed.dt.year
    m['weekend']=m.observed.dt.dayofweek>=5
    def report(a,label):
        return dict(group=label,n=len(a),urls=a.got_url.sum(),matches=a.matched.sum(),
            timely=a.timely.sum(),title_ok=(a.timely&a.title_agrees).sum(),
            usable=a.usable.sum(),usable_pct=round(100*a.usable.mean(),2))
    rows=[report(m,'All'),report(m[m.oil],'Oil'),report(m[m.gas],'Gas')]
    for col in ('year','weekend'):
        rows.extend(report(a,f'{col}={key}') for key,a in m.groupby(col))
    table=pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(out/'coverage.csv',index=False)
    review=m[m.usable].drop_duplicates('url')
    review=review.sample(n=min(50,len(review)),random_state=610).copy()
    review['new_market_fact']=''
    review['relevant_to_asset']=''
    review.to_parquet(out/'review.parquet',index=False)
    for r in review.head(5).itertuples():
        print('\n',r.domain,clean(r.headline),'\n',r.description[:350])
    print('Saved',out)

if __name__=='__main__':
    main()
