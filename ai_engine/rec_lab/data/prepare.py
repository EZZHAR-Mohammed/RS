"""Out-of-core EDA, chronological partitions and history offsets."""
import json
import shutil
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np

from ..common import config, fingerprint, read, root, save
from .acquire import RAW, digest
from .fixture import fixture
from .taxonomy import metadata


def quoted(p:Path) -> str:
    return "'"+p.as_posix().replace("'","''")+"'"


def prepare(real:bool, audit_only:bool=False) -> None:
    start=time.perf_counter()
    opts=config('data')
    if not real:
        fixture()
    src=RAW if real else RAW.parent/'fixture'
    inputs=read(src/'manifest.json') if real else {p.name:digest(p) for p in src.glob('*.csv')}
    if real:
        for file,info in inputs['inventory'].items():
            if digest(src/file)!=info['sha256']:
                raise ValueError(f'Raw altéré : {file}')
    out=root(real)
    out.mkdir(parents=True,exist_ok=True)
    titles,paths,stats=metadata(real)
    info=dict(mode=out.name,source='KuaiRec 2.0' if real else 'DÉMO SYNTHÉTIQUE',taxonomy=stats,
              data_hash=fingerprint(inputs),tables={})
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work=Path(tmp)
        db=duckdb.connect()
        db.execute("SET threads=1; SET memory_limit='320MB'; SET preserve_insertion_order=false")
        db.execute(f"SET temp_directory={quoted(work/'spill')}")
        sql=db.execute
        def one(query):
            r=sql(query)
            return dict(zip([x[0] for x in r.description],r.fetchone()))
        def copy(query,p):
            p.parent.mkdir(parents=True,exist_ok=True)
            sql(f'COPY ({query}) TO {quoted(p)} (FORMAT parquet, COMPRESSION zstd,ROW_GROUP_SIZE 32768)')
        blocks=32 if real else 1
        for key in ['big','small']:
            file=src/(key+'_matrix.csv')
            print('Audit',key,flush=True)
            header=file.open(encoding='utf-8-sig').readline().strip().split(',')
            if header!=['user_id','video_id','play_duration','video_duration','time','date','timestamp','watch_ratio']:
                raise ValueError(header)
            source=f"""SELECT user_id::int user_id,video_id::int video_id,play_duration::bigint play_duration,
                video_duration::int video_duration,timestamp::double ts,watch_ratio::double watch_ratio,
                hash("time","date") time_hash,user_id::int%{blocks} segment
                FROM read_csv({quoted(file)},header=true,auto_detect=true,all_varchar=true,parallel=false)"""
            sql(f"COPY ({source}) TO {quoted(work/key)} (FORMAT parquet, PARTITION_BY(segment),ROW_GROUP_SIZE 32768)")
            def view(table,path):
                sql(f'CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet({quoted(path)})')
            view(key,work/key/'*/*.parquet')
            info['tables'][key]=one(f"""select count(*) n,count(distinct user_id) users,count(distinct video_id) items,
                min(video_id) min_id,max(video_id) max_id,min(ts) first_ts,max(ts) last_ts,
                count(*) filter(ts is null or not isfinite(ts)) missing_time,
                count(*) filter(watch_ratio is null or not isfinite(watch_ratio)) missing_ratio,
                count(*) filter(video_duration<=0 or play_duration<0 or video_duration is null or play_duration is null) invalid_duration,
                count(*) filter(abs(watch_ratio-play_duration/video_duration)>0.0001) ratio_mismatch,
                approx_quantile(watch_ratio,[0.05,0.5,0.95,0.99]) ratio_quantiles,
                min(watch_ratio) min_ratio,max(watch_ratio) max_ratio,
                approx_quantile(video_duration,[0.05,0.5,0.95]) duration_ms
                from {key}""")
            table=info['tables'][key]
            table.update(header=header,duplicates=0,extra_pairs=0,ambiguous=0)
            if table['min_id']<0 or table['max_id']>=len(titles) or not 1e9<table['first_ts']<=table['last_ts']<2e9:
                raise ValueError(table)
            print(table,flush=True)
        info.update(pair_overlap=0)
        valid="""video_duration>0 and play_duration>=0 and watch_ratio>=0 and isfinite(watch_ratio)
              and user_id>=0 and video_id>=0"""
        for segment in range(blocks):
            for key in ['small','big']:
                view('raw_'+key,work/key/f'segment={segment}'/'*.parquet')
            info['pair_overlap']+=sql('select count(*) from (select distinct user_id,video_id from raw_big semi join raw_small using(user_id,video_id))').fetchone()[0]
            for key in ['small','big']:
                t=info['tables'][key]
                # Exclude all unresolved ties, retain true repeats at distinct times.
                sql(f"""create or replace temp table dedup as select distinct * from raw_{key}""")
                t['duplicates']+=sql(f'select (select count(*) from raw_{key}) - count(*) from dedup').fetchone()[0]
                t['extra_pairs']+=sql('select count(*)-count(distinct (user_id,video_id)) from dedup').fetchone()[0]
                group='user_id,ts' if key=='big' else 'user_id,video_id'
                clean=f"""select user_id,video_id,ts,play_duration,video_duration,watch_ratio,play_duration/video_duration recomputed,
                    count(*) over(partition by {group}) tie from dedup where {valid}"""
                if key=='big':
                    clean+=' and isfinite(ts) and ts>0'
                copy(clean,work/f'{key}_clean'/f'{segment}.parquet')
                sql('drop table dedup')
            if segment%4==0:
                print('Partition',segment+1,blocks,flush=True)
        for key in ['small','big']:
            view(key,work/f'{key}_clean'/'*.parquet')
            t=info['tables'][key]
            t['ambiguous']=sql(f'select count(*) from {key} where tie>1').fetchone()[0]
            t['kept']=sql(f'select count(*) from {key} where tie=1').fetchone()[0]
            t['density']=(t['n']-t['duplicates']-t['extra_pairs'])/(t['users']*t['items'])
        save(out/'audit.json',info)
        (out/'audit.md').write_text('# '+info['source']+'\n\n```json\n'+json.dumps(info,indent=2,ensure_ascii=False)+'\n```\n',encoding='utf8')
        if audit_only:
            db.close()
            return
        lo,hi=sql(f"select quantile_disc(ts,{opts['split']}) from big where tie=1").fetchone()[0]
        assert lo<hi
        a,b=opts['duration_ms']
        bucket=f'case when video_duration<{a} then 0 when video_duration<{b} then 1 else 2 end'
        train=f'from big where tie=1 and ts<={lo}'
        q=sql('select quantile_cont(watch_ratio,0.95) '+train).fetchone()[0]
        quantiles=[q]*3
        for k,n,x in sql(f'select {bucket},count(*),quantile_cont(watch_ratio,0.95) {train} group by 1').fetchall():
            if n>=opts['min_bucket_n']:
                quantiles[k]=x
        norm=f"least(1.0,watch_ratio/greatest(1e-8,({quantiles})[1+({bucket})]))"
        splits={}
        for part,condition in dict(train=f'ts<={lo}',val=f'ts>{lo} and ts<={hi}',test=f'ts>{hi}',small_eval='true').items():
            key='small' if part=='small_eval' else 'big'
            query=f'select * exclude(tie),{norm}::float normalized from {key} where tie=1 and {condition}'
            dest=out/'interactions'/part/'part.parquet'
            copy(query,dest)
            view('s_'+part,dest)
            splits[part]=one(f'select count(*) n,count(distinct user_id) users,count(distinct video_id) items,min(ts) first_ts,max(ts) last_ts from s_{part}')
            splits[part]['sha256']=digest(dest)
            if part=='small_eval':
                continue
            gap,h=opts['gap'],opts['horizon']
            for seg in range(blocks):
                view('chunk',work/'big_clean'/f'{seg}.parquet')
                chunk=query.replace('from big ','from chunk ')
                episodes=f"""with seq as (select *,row_number() over w-1 idx,
                    ts-lag(ts) over w prev_gap,lead(ts) over w-ts next_gap
                    from ({chunk}) window w as (partition by user_id order by ts)),
                    boundaries as (select *,max(if(prev_gap is null or prev_gap>{gap},idx,0))
                    over(partition by user_id order by idx) session_start from seq),
                    steps as (select *, (idx-session_start)%{h} step from boundaries)
                    select *,idx-step episode_start,greatest(session_start,idx-{opts['long']}) history_start,
                    (step={h-1} or next_gap is null or next_gap>{gap}) terminal,
                    next_gap is null truncated,
                    case when step={h-1} then 'horizon' when next_gap is null then 'split_end'
                    when next_gap>{gap} then 'gap' else 'continue' end stop_reason
                    from steps order by user_id,idx"""
                copy(episodes,out/'transitions'/part/f'{seg}.parquet')
            print(part,splits[part],flush=True)
            view('tr',out/'transitions'/part/'*.parquet')
            copy('select user_id,session_start,min(ts) first_ts,max(ts) last_ts,count(*) n from tr group by 1,2',out/'sessions'/f'{part}.parquet')
        counter=dict((i,(n,d)) for i,n,d in sql('select video_id,count(*),median(video_duration) from s_train group by 1').fetchall())
        rows=[]
        for i,title in titles.items():
            count,dur=counter.get(i,(0,None))
            rows.append(dict(video_id=i,title=title,category_paths=json.dumps(paths.get(i,[]),ensure_ascii=False),duration_ms=dur,popularity=count))
        save(work/'items.json',rows)
        copy(f"select * from read_json_auto({quoted(work/'items.json')},format='array',sample_size=-1) order by video_id",out/'items.parquet')
        links=[dict(video_id=i,path=json.dumps(p[:k+1],ensure_ascii=False),level=k+1,node=v) for i,ps in paths.items() for p in ps for k,v in enumerate(p)]
        save(work/'links.json',links)
        copy(f"select * from read_json_auto({quoted(work/'links.json')},format='array',sample_size=-1)",out/'item_category_paths.parquet')
        view('tbl',out/'item_category_paths.parquet')
        copy('select distinct path,level,node from tbl',out/'taxonomy.parquet')
        copy("""select user_id,n,coalesce(replay_n,0) replay_n from (select user_id,count(*) n from s_train group by 1)
            left join (select user_id,count(*) replay_n from s_small_eval group by 1) using(user_id) order by user_id""",out/'users.parquet')
        db.close()
        save(out/'split_manifest.json',dict(mode=out.name,config=opts,split=splits,train_end=lo,val_end=hi,data_hash=info['data_hash']))
        save(out/'feature_manifest.json',dict(q95=quantiles,global_q95=q,items=digest(out/'items.parquet'),taxonomy=digest(out/'taxonomy.parquet'),train_n=len(counter)))
        print('seconds',round(time.perf_counter()-start,2))


def read_items(out:Path) -> list:
    with duckdb.connect(config={'threads':1}) as db:
        r=db.execute('select * from read_parquet(?) order by video_id',[str(out/'items.parquet')])
        cols=[field[0] for field in r.description]
        return [dict(zip(cols,row)) for row in r.fetchall()]


def embed(real:bool) -> None:
    out=root(real)
    meta=read(out/'feature_manifest.json')
    items=read_items(out)
    texts=[r['title'] for r in items]
    dest=out/'text.npy'
    if real:
        from .encoder import CACHE, encode
        if (CACHE/'text.json').exists() and digest(CACHE/'text.npy')==read(CACHE/'text.json')['sha256'] and fingerprint(texts)==read(CACHE/'text.json').get('titles'):
            shutil.copyfile(CACHE/'text.npy',dest)
            meta['text']=read(CACHE/'text.json')
        else:
            meta['text']=encode(texts,dest)
    else:
        np.save(dest,np.array([list(bytes.fromhex(fingerprint(t))) for t in texts],dtype=np.float32)/255)
        meta['text']=dict(model='synthetic-sha256',sha256=digest(dest))
    save(out/'feature_manifest.json',meta)
