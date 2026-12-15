from freeze_plan import *
s=get('measures.json')
s['recommendation']=dict(OS='R，若明确需要容量特化则另保留W作消融参照',MS='G，U作整合对照',boundary='固定父代一步搜索，未验证进化结果')
for r in s['groups']:
    assert abs(sum(r[x] for x in ['dom','trade','equal','loss'])-1)<1e-7
assert s['logical']<=7200 and s['new_decodes']==1161
save('summary.json',s)
tables=[]
for kind in ['OS','MS']:
    tables+=['','### '+kind+' 全调用结果','','|组|1 FE|3 FE|5 FE|10 FE|5 FE中位|相对%|命中%|支配%|权衡%|平均FE|毫秒|','|---|'+'---:|'*11]
    for n in 'RGWU':
        rows=[r for r in s['groups'] if r['group']==kind+n];r=rows[2]
        vals=[x['best'] for x in rows]+[r['median']]+[100*r[j] for j in ['relative','hit','dom','trade']]+[r['FE'],1000*r['seconds']]
        tables.append('|'+n+'|'+'|'.join('%.2f'%v for v in vals)+'|')
    tables+=['','|等量配对|1 FE|3 FE|5 FE|10 FE|满5 FE|','|---|---|---|---|---|---|']
    for pair in ['GR','GW','UG','UW','WR','UR']:
        rows=[x for x in s['pairs'] if x['kind']==kind and x['pair']==pair and (x['mode']=='common' or x['mode']=='full' and x['budget']==5)]
        rows.sort(key=lambda x:(x['mode']=='full',x['budget']))
        tables.append('|'+pair[0]+'−'+pair[1]+'|'+'|'.join('{delta:+.2f} ({win}/{tie}/{loss})'.format(**x) for x in rows)+'|')
(HOME/'report.md').write_text((HOME/'body.md').read_text().replace('TABLES','\n'.join(tables)))
