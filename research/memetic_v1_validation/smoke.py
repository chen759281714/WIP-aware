"""独立正确性检查。这里的参数不是正式参数。"""
from pathlib import Path
import json
import sys
from collections import Counter
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
sys.path.insert(0,str(ROOT))
from src.algorithms.wip_dual_population_memetic import Config,run_memetic

def small():
    ops={j:[{'machines':{'m':2,'n':3},'buffer_in':None,'buffer_out':'b'},
            {'machines':{'z':4},'buffer_in':'b','buffer_out':None}] for j in 'ABCD'}
    return ops,{'b':{'capacity':1}}

def main():
    directory=H/'runs'
    directory.mkdir(exist_ok=True)
    index=[]
    for name in ['tiny','S1_P1_B1','S1_P3_B3','S4_P2_B2','S4_P3_B1','S8_P3_B2','S8_P4_B3']:
        if name=='tiny':
            ops,buf=small()
        else:
            instance=json.loads((ROOT/'data/final_benchmark/instances'/('WIPHFSP_'+name+'.json')).read_text())
            ops,buf=instance['operations'],instance['buffers']
        for seed in [5,17]:
            config=Config(6,0.9,0.3,0.1,4,1)
            result=run_memetic(ops,buf,config,FE_max=93,seed=seed,instance=name)
            assert result['fe']==result['decodes']==93 and result['failures']==0
            assert result['complete_generations']>=1
            assert sum(x['fe'] for x in result['generations'])==81
            summary=Counter()
            for g in result['generations']:
                for s in 'MS':
                    if s not in g: continue
                    r=g[s];summary[s+'Q']+=r['children'];summary[s+'L']+=r['local_fe']
                    assert r['fe']==r['children']+r['local_fe']
                    assert r['local_fe']<=r['local_objects']*4
                    summary[s+'replaced']+=g['reconstruction'].get(s,{}).get('replaced',0)
                    summary[s+'triggers']+=int(s in g['reconstruction'])
                    for n,v in r['neighborhoods'].items():
                        summary[n]+=v['evaluations']
                        summary['updates']+=v['updates']
                        summary['rejected']+=v['rejected']
            points=[x['objectives'] for x in result['final_archive']]
            assert 1<=len(points)<=config.N and all(a[0]<b[0] and a[1]>b[1] for a,b in zip(points,points[1:]))
            index.append(dict(instance=name,seed=seed,fe=result['fe'],full=result['complete_generations'],
                              last=result['generations'][-1]['fe'],seconds=result['runtime'],points=points,stats=summary))
            (directory/f'{name}_{seed}.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
            print(name,seed,summary,flush=True)
    (H/'smoke.json').write_text(json.dumps(index,indent=2))

if __name__=='__main__':main()
