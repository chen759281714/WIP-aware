from build import *
s=load('results.json')
s['mechanisms']=load('physical.json')
s['recommendation']={'N1':'暂缓','N2':'优先L2，严格筛选只具条件价值','N3':'条件备选','N4':'保留S4作候选，限制结论强度'}
plan=load('frozen_selection.json')
for n,h in plan['hashes'].items():assert h==sha(H/n)
assert s['logical']+s['extra']<=9380 and s['unique']==s['new_decodes']+s['cached']-s['checks']
for r in s['overall']:assert abs(sum(r[j] for j in ['dom','trade','loss','equal'])-1)<1e-8
out('summary.json',s)
lines=[]
for obj,names in [('M','OS comp L1 G1 MS L2 G2'),('S','OS comp L3 MS short L4 S4')]:
    lines+=['','### '+obj+' 的全父代最佳改善与 5 FE 细项','','|方案|1|3|5|10|5 中位|相对%|命中%|支配%|实际FE|等效筛选FE|总毫秒|改善/秒|','|---|'+'---:|'*12]
    for n in names.split():
        rows=[r for r in s['overall'] if r['group']==n];r=rows[2]
        values=[q[obj+'best'] for q in rows]+[r[obj+'median'],100*r[obj+'rel'],100*r[obj+'hit'],100*r['dom'],r['FE'],r['equiv'],1000*r['seconds'],r[obj+'perSec']]
        lines.append('|'+n+'|'+'|'.join('%.2f'%x for x in values)+'|')
lines+=['','### 共同可用与满额配对','','各格为最佳改善均差（左减右）及胜/平/负。最后一列仅保留双方能满 5 FE 的父代。前四列在每个父代内分别取双方实际可达到的较短前缀。','','|组对|1|3|5|10|满5|','|---|---|---|---|---|---|']
for n in dict.fromkeys(q['pair'] for q in s['pairs']):
    rows=[r for r in s['pairs'] if r['pair']==n and r['mode']=='common']+[r for r in s['pairs'] if r['pair']==n and r['mode']=='full' and r['budget']==5]
    lines.append('|'+n+'|'+'|'.join("{delta:+.1f} ({win}/{tie}/{loss})".format(**r) for r in rows)+'|')
outtext=(H/'body.md').read_text().replace('TABLES','\n'.join(lines))
(H/'report.md').write_text(outtext)
