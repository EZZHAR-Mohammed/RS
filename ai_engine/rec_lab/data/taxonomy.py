import csv
import io
from collections import Counter, defaultdict

from .acquire import RAW


def metadata(real: bool) -> tuple[dict,dict,dict]:
    if not real:
        return ({i:f'Fixture {i}' for i in range(24)},
            {i:[[f'R{i%3}',f'P{i%6}',f'L{i%12}']]+([['R2','P5']] if i%4==0 else []) for i in range(23)},
            {'fixture':True})
    raw=(RAW/'kuairec_caption_category.csv').read_bytes()
    titles={}
    for row in csv.DictReader(io.StringIO(raw.replace(b'\r',b' ').decode('utf8'))):
        i=int(row['video_id'])
        assert i not in titles and None not in row and None not in row.values()
        titles[i]=row['caption'].strip() or row['manual_cover_text'].strip() or 'UNKNOWN'
    assert set(titles)==set(range(10728))
    paths=defaultdict(set)
    counts=Counter()
    with (RAW/'video_raw_categories_multi.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            i=int(row['video_id'])
            assert i in titles
            level=int(row['category_level'])
            counts[f'level_{level}']+=1
            if not 0<=float(row['prob'])<=1:
                counts['invalid_probability']+=1
            if level not in (1,2,3):
                counts['unsupported']+=1
                continue
            cols=['category'] if level==1 else ['root']+(['parent'] if level==3 else [])+['category']
            ids=[int(row[k+'_id']) for k in cols]
            if min(ids)<0 or len(set(ids))!=level:
                counts['invalid_path']+=1
                continue
            path=tuple(f"{n}·{row[k+'_name']}" for n,k in zip(ids,cols))
            paths[i].add(path)
    # Keep only maximal paths. Prefix keys disambiguate homonyms and multiple parents.
    result={i:[list(p) for p in sorted(ps) if not any(p==q[:len(p)] and len(q)>len(p) for q in ps)] for i,ps in paths.items()}
    counts.update({'unknown':len(titles)-len(result),'multi':sum(len(p)>1 for p in result.values()),
                   'carriage_returns':raw.count(b'\r'),'max_paths':max(map(len,result.values()))})
    return titles,result,dict(counts)
