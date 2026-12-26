"""Recalculate the text-to-SQL audit from the published-score transcriptions."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal as D
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs'
EXPECTED = ROOT / 'expected'
ORDER = ['BIRD dev', 'Spider dev', 'CoSQL in-domain']


def read(name):
    with (INPUT / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, key):
    by_key = {row[key]: row for row in rows}
    require(len(rows) == len(by_key), 'Duplicate ' + key)
    return by_key


def difference(row):
    return D(row['rl_ex']) - D(row['sft_ex'])


def coverage(rows, broad=False):
    positive = [r for r in rows if difference(r) > 0]
    metrics = {'TS', 'EM'} if broad else {'TS'}
    return sum(r['second_metric'] in metrics for r in positive), len(positive)


def fraction(counts):
    k, n = counts
    return f'{k}/{n}' if n else 'undefined'


def primary_order(row):
    # The candidate file already keeps one method and decoder per size and split.
    return ORDER.index(row['split']), int(row['source_table']), D(row['size_billions'])


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def calculate():
    screen = unique(read('screen'), 'anthology_id')
    decisions = unique(read('decisions'), 'anthology_id')
    studies = unique(read('studies'), 'anthology_id')
    hits = {k for k, v in screen.items() if '1' in (v['title_hit'], v['abstract_hit'])}
    require(hits == set(decisions), 'Hit IDs differ from screening decisions')
    eligible = {k for k, r in decisions.items() if r['decision'].startswith('Generator RL')}
    require(eligible == set(studies), 'Study records do not match eligible IDs')
    groups = defaultdict(list)
    rows = read('pairs')
    seen = set()
    for r in rows:
        sid = r['source_id']
        require(studies[sid]['study'] == r['study'], 'Study name mismatch')
        key = sid, r['split'], r['size_billions']
        require(key not in seen, f'Duplicate pair {key}')
        seen.add(key)
        require(r['second_metric'] in {'NR','EM','TS'}, 'Unknown second metric')
        for arm in ('sft', 'rl'):
            ex, secondary = r[arm + '_ex'], r[arm + '_second']
            require(D(0) <= D(ex) <= D(100), 'Bad execution score')
            require(bool(secondary) == (r['second_metric'] != 'NR'), 'Incomplete second score')
            if secondary:
                require(D(0) <= D(secondary) <= D(100), 'Bad secondary score')
        groups[sid].append(r)
    require(set(groups) == {k for k in eligible if decisions[k]['decision'] == 'Generator RL with EX pair'},
            'Mismatch between eligible pairs and decisions')
    focal = []
    for group in groups.values():
        chosen = min(group, key=primary_order)
        require([r for r in group if r['focal'] == '1'] == [chosen], 'Focal selection mismatch')
        focal.append(chosen)

    counts = Counter(coverage(choice) for choice in product(*groups.values()))
    focal_report = []
    for r in focal:
        delta = difference(r)
        threshold = round(D(100) * delta / D(r['rl_ex']), 1) if delta > 0 else ''
        focal_report.append(dict(study=r['study'], comparator=studies[r['source_id']]['comparator_type'],
                                 split=r['split'], size_billions=r['size_billions'], sft_ex=r['sft_ex'],
                                 rl_ex=r['rl_ex'], difference_pp=delta, tie_percent=threshold,
                                 table=r['source_table'], link=r['source_url']))
    both = []
    spider_first = []
    for r in focal:
        spider = [q for q in groups[r['source_id']] if q['split'] == 'Spider dev']
        spider_first.append(min(spider, key=primary_order) if spider else r)
        same = [q for q in spider if q['size_billions'] == r['size_billions']]
        if r['split'] == 'BIRD dev' and same:
            both.append((r, same[0]))

    def signs(split):
        ds = [difference(r) for r in rows if r['split'] == split]
        return dict(positive=sum(d > 0 for d in ds), tied=ds.count(0), negative=sum(d < 0 for d in ds))

    supplementary = []
    for q in read('sensitivity'):
        q['difference_pp'] = D(q['candidate']) - D(q['baseline'])
        q['second_difference_pp'] = (D(q['candidate_second']) - D(q['baseline_second'])
                                     if q['candidate_second'] else '')
        supplementary.append(q)
    reex = [r for r in rows if r['second_metric'] == 'TS']
    paired_checks = [dict(study=r['study'], split=r['split'], ex_gap_pp=str(difference(r)),
                          ts_gap_pp=str(D(r['rl_second']) - D(r['sft_second']))) for r in reex]
    report = dict(
        records=len(screen), missing_abstracts=sum(r['abstract_present']=='0' for r in screen.values()),
        sql_hits=len(hits), eligible=len(eligible), decisions=Counter(v['decision'] for v in decisions.values()),
        pairs=len(rows), focal_studies=len(focal), primary=fraction(coverage(focal)),
        broad_including_exact_match=fraction(coverage(focal, broad=True)),
        spider_first=fraction(coverage(spider_first)),
        within_experiment=fraction(coverage([r for r in focal if studies[r['source_id']]['comparator_type']=='within'])),
        matched_bird=fraction(coverage([a for a,b in both])),
        matched_spider=fraction(coverage([b for a,b in both])),
        split_signs={split:signs(split) for split in ORDER}, paired_suite_checks=paired_checks,
        selections=sum(counts.values()), frequency={fraction(k):v for k,v in counts.items()},
        upper_bound=fraction(max(counts, key=lambda c: D(c[0])/c[1] if c[1] else -1)),
    )
    return {'summary.json': json.dumps(report, indent=2, sort_keys=True) + '\n',
            'focal_results.csv': csv_text(focal_report),
            'sensitivity_results.csv': csv_text(supplementary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write a new output directory after verification')
    args = parser.parse_args()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected, path = line.split('  ', 1)
        actual = hashlib.sha256((ROOT/path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        require(expected == actual, 'Input differs from the recorded snapshot: ' + path)
    outputs = calculate()
    for name, data in outputs.items():
        require((EXPECTED/name).read_text(encoding='utf-8') == data, 'Output mismatch: ' + name)

    import tempfile
    from recalculate import compile_tables, read as rows
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / 'tables'
        compile_tables(stage)
        names = {f.name for f in stage.iterdir()}
        require(names == {f.name for f in (ROOT/'tables').iterdir() if not f.name.startswith('.')}, 'Reference table list changed')
        for name in sorted(names):
            require((stage/name).read_text(encoding='utf8') == (ROOT/'tables'/name).read_text(encoding='utf8'), 'Revised output mismatch: ' + name)
        def table(name):
            with (stage/(name+'.csv')).open(encoding='utf8',newline='') as f:
                return list(csv.DictReader(f))
        hits = {r['anthology_id']:r['decision'] for r in rows('inputs/decisions.csv')}
        old = {'Other task or output':'Other task or output','Selector, memory or schema RL':'RL for supporting task','Alignment by DPO or offline distillation':'No qualifying generator update','No new reward-optimized SQL policy':'No qualifying generator update'}
        for r in rows('screening_review.csv'):
            reason = hits[r['id']]
            require(reason == r['prior_reason'] and r['revision_group']==old.get(reason,'Eligible'),'Screening decision changed for '+r['id'])
        nonhits=rows('nonhit_check.csv')
        frame={r['anthology_id']:r for r in rows('inputs/screen.csv')}
        require(len(nonhits)==len({r['id']for r in nonhits})==61,'Diagnostic records')
        require(all(r['id'] in frame and r['id'] not in hits for r in nonhits),'Unexpected diagnostic ID')
        require(Counter(r['group'] for r in nonhits)=={'missing indexed abstract':16,'synonym hit':5,'five per volume':40},'Diagnostic groups')
        require({r['id'] for r in nonhits if r['group']=='missing indexed abstract'}=={k for k,v in frame.items() if v['abstract_present']=='0'},'Missing abstract IDs')
        ext=rows('spider_test_extension.csv')
        require(len(ext)==len(table('Spider_test'))==12,'Spider test count')
        require([(r['study'],r['size_billions'],r['split'],r['sft_ex'],r['rl_ex'],r['difference_pp'])for r in ext]==[(r['study'],r['size_B'],r['split'],r['SFT'],r['RL'],r['gap'])for r in table('Spider_test')],'Spider test rows')
        focal=table('T1')
        classes={r['study']:r['class_code'] for r in rows('criteria.csv') if r['group']=='pairs'}
        report=json.loads((stage/'summary.json').read_text(encoding='utf8'))
        report.update(years=sorted({i.split('.')[0] for i in frame}),volumes=len(table('A1')), comparator_mix=Counter(classes[r['study']]for r in focal),focal_pairs=len(focal),positive_focal=sum(D(r['gap'])>0 for r in focal),diagnostic_groups=Counter(r['group'] for r in nonhits),spider_test_rows=len(ext),table4=table('T4'),paired_check=table('T3')[0])
        if args.output:
            args.output.mkdir(parents=True,exist_ok=False)
            for name, data in outputs.items():
                (args.output/name).write_bytes(data.encode('utf8'))
            target=args.output/'tables'
            target.mkdir()
            for name in names:
                (target/name).write_bytes((stage/name).read_bytes())
            (args.output/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+chr(10),encoding='utf8')
        print(json.dumps(report,indent=2,sort_keys=True))
        print('PASS. Original and revised outputs agree with the saved tables.')

if __name__ == '__main__':
    main()
