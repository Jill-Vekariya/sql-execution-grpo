"""Regenerate the revision tables and diagnostics. Python 3.10+, standard library."""
import csv, json, sys, hashlib
from pathlib import Path
from decimal import Decimal as D
from itertools import product
from collections import Counter, defaultdict
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))
def save(out,name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def required(value,msg):
    if not value: raise ValueError(msg)
def delta(r):return D(r['EX_R'])-D(r['EX_S'])
def checked(r,mode='primary'):
    multi,human,judge,exact=(r[k]=='reported' for k in ['multi_instance','human','model_judge','exact'])
    if r['coverage'] not in ('labelled split','full','common subset'):return False
    if mode=='strict':
        return r['coverage']=='full' and r['check_independent_of_reward']=='yes apart from reference' and (multi or (human and r['human_blinding']=='yes'))
    return multi or human or (mode=='broad' and (judge or exact))
def ratio(rs,mode='primary'):
    pos=[r for r in rs if delta(r)>0]
    return str(sum(checked(r,mode) for r in pos))+'/'+str(len(pos)) if pos else 'undefined'
def groups(rs):
    d=defaultdict(list)
    for r in rs:d[r['study']].append(r)
    return d
def ever(rs):
    g=groups([r for r in rs if delta(r)>0])
    return str(sum(any(checked(r)for r in a) for a in g.values()))+'/'+str(len(g)) if g else 'undefined'
B,S,C='BIRD dev','Spider dev','CoSQL in-domain'
def priority(r,spider=False):
    splits=[S,B,C] if spider else [B,S,C]
    # Candidate lineage, pair matching, full method and final SFT stage are curator decisions.
    tier={'matched':0,'within':1,'ancestor':1,'parallel':2}[r['class_code']]
    return (tier,splits.index(r['split']),int(r['table']),int(r.get('variant_order',0)),D(r['size']),int(r.get('vote',0)),int(r.get('row_order',0)))
def focal(rs,spider=False):
    return [min(gr,key=lambda r:priority(r,spider)) for gr in groups(rs).values()]
def validate(rs):
    keys={(r['study'],r['size'],r['split'])for r in rs}
    required(len(keys)==len(rs),'duplicate selected row for study, size and split')
    for r in rs:
        for k in ['EX_S','EX_R']: required(0<=D(r[k])<=100,'invalid EX')
        for k in ['multi_instance','human','exact','model_judge']:
            required(r[k] in ['reported','U','NA','NR','EA'],'bad status')
def pairdelta(r,second=False):
    prefix='second_' if second else ''
    return D(r[prefix+'candidate'])-D(r[prefix+'baseline'])
def enumerate_rows(rs):return Counter(ratio(x) for x in product(*groups(rs).values()))
def compile_tables(out):
    out.mkdir(exist_ok=False)
    inp='inputs/'
    screen=read(inp+'screen.csv')
    hits=[x['anthology_id'] for x in screen if x['title_hit']=='1' or x['abstract_hit']=='1']
    sets=read('screening_review.csv')
    inc=[r['id']for r in sets if r['revision_group']=='Eligible']
    required(len(screen)==len({r['anthology_id'] for r in screen}),'duplicate ID')
    required(Counter(hits)==Counter(r['id'] for r in sets),'98-hit accounting mismatch')
    required(set(inc)=={r['anthology_id']for r in read(inp+'studies.csv')},'eligibility mismatch')
    frame=[]
    for vol in ['eacl-long','eacl-short','findings-eacl','acl-long','acl-short','findings-acl','emnlp-main','findings-emnlp']:
        ids=[r['anthology_id']for r in screen if r['anthology_id'].split('.')[1]==vol]
        frame.append(dict(volume=vol,records=len(ids),hits=len(set(ids)&set(hits)),eligible=len(set(ids)&set(inc)),articles=' '.join(str(i) for i in sorted(int(q.split('.')[-1]) for q in set(ids)&set(inc)))))
    save(out,'A1',frame)
    neg=read('nonhit_check.csv')
    seen={r['id']for r in neg if r['group']!='five per volume'}
    ids={r['anthology_id']for r in screen}-set(hits)-seen
    key=lambda i:(hashlib.sha256(('CL26-revision-v1|'+i).encode()).hexdigest(),i)
    expected={q for v in frame for q in sorted((i for i in ids if i.split('.')[1]==v['volume']), key=key)[:5]}
    required(expected=={r['id'] for r in neg if r['group']=='five per volume'},'sample mismatch')
    rows=read('criteria.csv')
    validate(rows)
    original=read(inp+'pairs.csv')
    primary=[r for r in rows if r['group']=='pairs']
    test=[r for r in rows if r['group']=='spider_test_extension']
    required([(r['study'],r['split'],r['size'],r['EX_S'],r['EX_R']) for r in primary]==[(r['study'],r['split'],r['size_billions'],r['sft_ex'],r['rl_ex']) for r in original],'row disagreement')
    src=read('source_pages.csv')
    for r in rows:
        matching=[s for s in src if s['id']==r['id'] and s['setting']==r['split'] and s['size_B']==r['size'] and s['table']==r['table']]
        required(len(matching)==1 and matching[0]['baseline']==r['EX_S'] and matching[0]['candidate']==r['EX_R'],'source row mismatch')
    f=focal(primary)
    required([(r['study'],r['split'],r['size']) for r in f]==[(r['study'],r['split'],r['size_billions']) for r in original if r['focal']=='1'],'focal mismatch')
    def base(r):
        return dict(study=r['study'],size_B=r['size'],split=r['split'],SFT=r['EX_S'],RL=r['EX_R'],gap=delta(r),check=int(checked(r)),source_table=r['table'],source_pdf_page=r['pdf_page'])
    t1=[dict(**base(r),tie_pct=round(100*delta(r)/D(r['EX_R']),1) if delta(r)>0 else '')for r in f]
    save(out,'T1',t1)
    save(out,'B1',[base(r) for r in primary if r['split']!=C])
    save(out,'Spider_test',[base(r)for r in test])
    t2=[]
    for r in f:
        same={x['split']:x for x in primary if (x['study'],x['size'])==(r['study'],r['size'])}
        if B in same and S in same:
            a,b=same[B],same[S]
            t2.append(dict(study=r['study'],size_B=r['size'],BIRD=delta(a),bird_check=int(checked(a)),Spider=delta(b),spider_check=int(checked(b))))
    save(out,'T2',t2)
    t3=[]
    for s in src:
        if s['study']=='ReEx-SQL' and s['second_metric']=='TS' and 'standard RL' not in s['setting']:
            t3.append(dict(setting=s['setting'],EX_S=s['baseline'],EX_R=s['candidate'],d=pairdelta(s),TS_S=s['second_baseline'],TS_R=s['second_candidate'],gap=pairdelta(s,1),loss_difference=pairdelta(s)-pairdelta(s,1)))
    save(out,'T3',t3)
    save(out,'other_scores',[dict(setting=r['setting'],d=pairdelta(r),second_gap=pairdelta(r,1) if r['second_baseline'] else '')for r in src if r['set']=='sensitivity'])
    t4=[]
    for name,rs in [('original',primary),('omit T7',[r for r in primary if not (r['study']=='SQL-Trail' and r['table']=='7')]),('add EXPO',primary+[r for r in test if r['study']=='EXPO-SQL']),('all 12',primary+test)]:
        count=enumerate_rows(rs)
        t4.append(dict(row_set=name,**{k:count[k] for k in ('0/9','1/9','0/8','1/8','0/7','1/7')},total=sum(count.values())))
    save(out,'T4',t4)
    contrasts=[]
    for name,rs in [('all',primary),('sequential',[r for r in primary if r['class_code']=='within']),('exclude released',[r for r in primary if r['class_code']!='ancestor']),('exclude released and inferred',[r for r in primary if r['class_code']!='ancestor' and r['study']!='ReEx-SQL']),('exclude ReEx and SQL-ASTRA',[r for r in primary if r['study'] not in ['ReEx-SQL','SQL-ASTRA']])]+[('exclude '+s,[r for r in primary if r['study']!=s])for s in ['ReEx-SQL','SQL-ASTRA','MTSQL-R1','Progress-SQL','Arctic-Text2SQL-R1']]:
        contrasts.append(dict(subset=name,primary=ratio(focal(rs)),strict=ratio(focal(rs),'strict'),broad=ratio(focal(rs),'broad'),spider=ratio(focal(rs,True)),any_positive_pair=ever(rs)))
    save(out,'coverage',contrasts)
    counts=dict(records=len(screen),hits=len(hits),eligible=len(inc),classes=Counter(r['revision_group'] for r in sets),rescreen=len(neg),sql_in_nonhits=[r['id'] for r in neg if r['sql_pages']!='none'],coverage=contrasts[0],matched_pairs=len(t2),matched_bird=sum(x['bird_check'] for x in t2),matched_spider=sum(x['spider_check']for x in t2),ties_at_five=[r['study']for r in f if delta(r)==5],reversals_at_five=[r['study']for r in f if delta(r)<5])
    counts['signs']={split:Counter('+' if delta(r)>0 else '-' if delta(r)<0 else '=' for r in rows if r['split']==split) for split in (B,S,C,'Spider test')}
    counts['preprint_scenarios']=[]
    for r in src:
        if r['second_metric']=='5DB':
            positive=int(pairdelta(r)>0)
            counts['preprint_scenarios'].append(dict(arm=r['setting'],first_gap=str(pairdelta(r)),verified_gap=str(pairdelta(r,1)),preprint='1/1' if positive else 'undefined',combined=f"{sum(checked(i) for i in f if delta(i)>0)+positive}/{sum(delta(i)>0 for i in f)+positive}"))
    (out/'summary.json').write_text(json.dumps(counts,indent=2,sort_keys=True)+'\n',encoding='utf-8')
if __name__=='__main__':
    compile_tables(Path(sys.argv[1]) if len(sys.argv)>1 else root/'regenerated')
