"""Validate winner ordering, reported invariance and audit protection."""
import csv
import json

from run import HERE, POLICIES, protection


def main():
    records = []
    import gzip
    with gzip.open(HERE/'benchmark_raw.json.gz','rt',encoding='utf-8') as file:
        records.extend(json.load(file))
    cases = json.loads((HERE/'cases.json').read_text())
    records.extend(cases.values())
    checks = 0
    for record in records:
        f = record['fixture']
        for p in POLICIES:
            for a in record['results'][p]['admissions']:
                cs = a['candidates']
                for c in cs:
                    j,k = c['op']
                    assert f['operations'][j][k]['buffer_out']==a['buffer']
                if p=='P0':
                    key = lambda z:z['machine']
                elif p=='P1':
                    key = lambda z:(z['completed'],*z['op'])
                else:
                    key = lambda z:z['os_rank']
                ordered=sorted(cs,key=key)
                assert {tuple(u['op']) for u in ordered[:a['free']]}=={tuple(u['op']) for u in cs if u['won']}
                checks += a['contested']
        for t in record['renames']:
            if t['policy']!='P0':
                assert all(t['same'].values())
    assert len(records)==23
    with (HERE/'paired_results.csv').open() as file:
        assert sum(1 for _ in csv.DictReader(file))==54
    saved=json.loads((HERE/'protection.json').read_text())
    assert saved['unchanged']
    actual=protection()
    assert all(saved[k]==v for k,v in actual.items())
    print('Verified',checks,'contested arbitration outcomes in original-name fixtures, P1/P2 rename checks, CSV and protection.')


if __name__=='__main__':
    main()
