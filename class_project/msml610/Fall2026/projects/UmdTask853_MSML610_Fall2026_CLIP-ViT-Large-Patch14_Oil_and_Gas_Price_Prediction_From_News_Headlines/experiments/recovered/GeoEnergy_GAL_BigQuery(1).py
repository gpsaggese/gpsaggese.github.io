"""GeoEnergy 6.2. Run via runpy in Colab. Dry run by default.
Only public GKG record IDs and date ranges are passed as query parameters.
Historical GAL date is a metadata date, never a verified first-seen time.
"""
from pathlib import Path
import os, hashlib, json, math
import pandas as pd

PROJECT = "msml610-energy"
GIB = 2**30
SQL = """
WITH g AS (
 SELECT GKGRECORDID AS rid, DocumentIdentifier AS url,
        V2Organizations AS organizations, Amounts AS amounts,
        Quotations AS quotations, V2Tone AS tone,
        COUNT(*) OVER (PARTITION BY GKGRECORDID) AS gkg_rows
 FROM `gdelt-bq.gdeltv2.gkg_partitioned`
 WHERE _PARTITIONTIME >= TIMESTAMP(@lo)
   AND _PARTITIONTIME < TIMESTAMP(@hi)
   AND GKGRECORDID IN UNNEST(@ids)
 QUALIFY ROW_NUMBER() OVER(PARTITION BY GKGRECORDID ORDER BY DocumentIdentifier) = 1
), a AS (
 SELECT url, title, `desc` AS description, `date` AS gal_date, domain, lang
 FROM `gdelt-bq.gdeltv2.gal`
 WHERE `date` >= TIMESTAMP(@lo) AND `date` < TIMESTAMP(@hi)
)
SELECT g.rid AS record_id, g.gkg_rows,
 IF(g.gkg_rows=1,g.url,NULL) AS url,
 IF(g.gkg_rows=1,g.organizations,NULL) AS organizations,
 IF(g.gkg_rows=1,g.amounts,NULL) AS amounts,
 IF(g.gkg_rows=1,g.quotations,NULL) AS quotations,
 IF(g.gkg_rows=1,g.tone,NULL) AS tone,
 a.gal_date, a.domain, a.lang, a.title AS gal_title, a.description
FROM g LEFT JOIN a ON g.gkg_rows=1 AND g.url=a.url
 AND DATE(a.gal_date)=PARSE_DATE('%Y%m%d',SUBSTR(g.rid,1,8))
"""

def directory():
    rel="MyDrive/GeoEnergy/fusion_v6/gal_enrichment_v2"
    base=Path("/content")
    roots=[p/rel for p in [base/"drive",*base.glob("geo_drive_*")]
           if (p/rel/"historical_manifest.parquet").is_file()]
    if len(roots)!=1:
        raise RuntimeError(f"Expected one mounted GeoEnergy manifest. Found {roots}. Pass folder=Path(...) explicitly.")
    return roots[0]

def prepare(frame):
    df=frame.copy()
    df["observed"]=pd.to_datetime(df.observed,utc=True)
    df=df.loc[df.observed.dt.year.between(2021,2025)].copy()
    if not df.record_id.str.fullmatch(r"\d{14}-T?\d+",na=False).all():
        raise ValueError("Unrecognized record ID. Inspect the manifest.")
    df["month"]=df.record_id.str[:6]
    day_ok=df.observed.dt.strftime("%Y%m%d").eq(df.record_id.str[:8])
    issue=df.record_id.duplicated(keep=False)|~day_ok
    return df.loc[~issue].copy(),df.loc[issue].copy()

def reconcile(local,rows):
    if not rows.record_id.isin(local.record_id).all():
        raise ValueError("Unexpected ID from BigQuery")
    rows=rows.drop_duplicates().copy()
    dup=rows.record_id.duplicated(keep=False)
    bad=rows.loc[dup | rows.gkg_rows.ne(1)].copy()
    ok=rows.loc[~rows.record_id.isin(bad.record_id)]
    m=local.merge(ok,how="left",on="record_id",validate="one_to_one")
    m["status"]="missing_gkg"
    m.loc[m.record_id.isin(bad.record_id),"status"]="ambiguous"
    m.loc[m.gkg_rows.eq(1),"status"]="no_same_day_gal"
    m.loc[m.gal_date.notna(),"status"]="matched"
    m["has_description"]=m.description.fillna("").str.strip().ne("")
    m["availability_verified"]=False
    if len(m)!=len(local): raise ValueError("Unexpected row expansion")
    return m,bad

def save(df,path):
    tmp=path.with_suffix(".pending")
    df.to_parquet(tmp,index=False)
    tmp.replace(path)

def main(mode="estimate",budget_gib=0,folder=None):
    from google.cloud import bigquery as bq
    if mode not in ("estimate","pilot","extract"): raise ValueError(mode)
    root=directory() if folder is None else Path(folder)
    out=root/"bq_monthly_v1"
    out.mkdir(exist_ok=True)
    df,bad=prepare(pd.read_parquet(root/"historical_manifest.parquet"))
    if len(df)+len(bad)!=623589: raise ValueError("Manifest size changed. Expected 623589 occurrences.")
    save(bad,out/"local_quarantine.parquet")
    print(f"2021–25 eligible {len(df):,} | quarantined {len(bad)} occurrences")
    client=bq.Client(project=PROJECT)
    loc=client.get_table("gdelt-bq.gdeltv2.gal").location
    def config(ids,lo,hi,dry,cap=None):
        c=bq.QueryJobConfig(dry_run=dry,use_query_cache=False,use_legacy_sql=False,
            query_parameters=[bq.ArrayQueryParameter("ids","STRING",ids),
            bq.ScalarQueryParameter("lo","DATE",lo),
            bq.ScalarQueryParameter("hi","DATE",hi)])
        if cap is not None: c.maximum_bytes_billed=cap
        return c
    plan=[]
    for key,local in df.groupby("month",sort=True):
        if mode=="pilot" and key!="202303": continue
        ids=sorted(local.record_id.tolist())
        sig=hashlib.sha256((SQL+json.dumps(ids)).encode()).hexdigest()[:16]
        dest=out/f"{key}_{sig}.parquet"
        if dest.is_file():
            prior=pd.read_parquet(dest,columns=["record_id"])
            if sorted(prior.record_id.tolist())!=ids: raise ValueError(f"Bad checkpoint {dest}")
            continue
        t=pd.Timestamp(key+"01")
        lo,hi=t.date(),(t+pd.offsets.MonthBegin(1)).date()
        dry=client.query(SQL,location=loc,job_config=config(ids,lo,hi,True))
        size=dry.total_bytes_processed
        if not size: raise RuntimeError(f"No reliable scan estimate for {key}")
        cap=math.ceil((size*1.03+32*2**20)/2**20)*2**20
        plan.append((key,local,ids,lo,hi,dest,size,cap))
    if not plan:
        print("No pending months for",mode,out)
        return
    log=pd.DataFrame([dict(month=k,records=len(ids),scan_gib=s/GIB,cap_gib=c/GIB)
                        for k,_,ids,_,_,_,s,c in plan])
    log.to_csv(out/f"{mode}_plan.csv",index=False)
    print(log.groupby(log.month.str[:4])[["records","scan_gib","cap_gib"]].sum().round(3))
    print("March 2023 pilot",log[log.month.eq("202303")].round(3).to_string(index=False))
    total=sum(p[-1] for p in plan)
    print(f"Remaining estimate {log.scan_gib.sum():.3f} GiB | sum of job caps {total/GIB:.3f} GiB")
    if mode=="estimate":
        print("Dry runs only. No extraction. Output",out)
        return
    if not math.isfinite(budget_gib) or budget_gib<=0 or total>int(budget_gib*GIB):
        raise ValueError("No extraction started. Job caps exceed the specified budget for this invocation.")
    for key,local,ids,lo,hi,dest,size,cap in plan:
        job=client.query(SQL,location=loc,job_config=config(ids,lo,hi,False,cap),job_retry=None)
        print(key,job.job_id,flush=True)
        rows=job.result().to_dataframe(create_bqstorage_client=False)
        m,amb=reconcile(local,rows)
        save(amb,dest.with_name("ambiguous_"+dest.name))
        save(m,dest)
        print(key,m.status.value_counts().to_dict(),"nonempty descriptions",int(m.has_description.sum()),flush=True)
    print("Saved",out,"Check availability and title agreement before forecasting.")

if __name__=="__main__":
    main()
