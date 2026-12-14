"""Одношаговая ретропроверка и компактные парные сценарии."""
from collections import Counter
import numpy as np
from .core import World,SCENARIOS,INDEX,PROJ,SECTOR
from .common import require


def historical_replay(d,seed):
    from .marl import history
    # Состояние восстанавливается на начало каждого перехода. Шоки не подбираются по ответу.
    rows=[]
    for yr in sorted(map(int,d['history_starts'])):
        target=str(yr+1)
        if target not in d['history']:continue
        obs=d['history'][target]
        meta=d.get('history_status',{}).get(target,{})
        metrics={}
        w=World(history(d,yr),seed+yr,'inertia')
        w.advance()
        for key in ('pop','births','deaths','net'):
            labels=meta.get(key,[])
            values=obs.get(key,[])
            groups={}
            for i,(tag,value) in enumerate(zip(labels,values)):
                if value is None or tag not in ('fact','preliminary_fact','estimate_from_rounded_rate','estimate_fixed_geography'):continue
                source='observed' if tag in ('fact','preliminary_fact') else 'reconstructed'
                groups.setdefault(source,[]).append(dict(territory=i,reference=value,status=tag,model=getattr(w,key)[i],
                        residual=getattr(w,key)[i]-value))
            for source,items in groups.items():
                metrics.setdefault(key,{})[source]=dict(mae_people=np.mean([abs(v['residual']) for v in items]),items=items)
        if metrics:rows.append(dict(origin=yr,target=yr+1,series=metrics))
    return dict(seed=seed,rows=rows,policy='fixed',units='человек',
       coverage='По годам наблюдения в доступной редакции рядов. Уточнения задним числом возможны.',
       description='Один год от исторического состояния. Оценки по округлённым коэффициентам выделены. Nowcast исключён.')


def delegation_probe(d):
    w=World(d,73)
    j=INDEX['F06']
    w.mode[:]=0
    w.mode[0,PROJ[j]]=2
    p=np.full((18,12),-1,dtype=int)
    require(not w.plan(proposal=p),'Игнорируется отказ ведомства')
    p[0,SECTOR[j]]=j
    require(w.masks()[0,j] and any(x['j']==j for x in w.plan(proposal=p)),'Отброшено предложение ведомства')
    other=w.clone()
    other.mode[0,PROJ[j]]=0
    require(not other.plan(proposal=p),'Вмешательство в ручное управление')
    other.mode[0,PROJ[j]]=2
    other.ceilings[0,PROJ[j]]=0
    require(not other.plan(proposal=p),'Обход лимита')
    w.advance(proposal=p)
    require(any(i==0 and action==j for i,action,_ in w.executed),'Предложение не дошло до исполнения')
    return dict(action='F06',region=0,accepted=True,manual_block=True,limit_block=True)


def scenarios(d,seed,net,years,technical):
    from .marl import infer
    table={}
    for name in SCENARIOS:
        w=World(d,seed,name)
        h=None
        counts=Counter()
        for _ in range(years):
            if w.s['adaptive']:
                decision,h=infer(net,w,h)
            else:decision={}
            w.advance(**decision)
            counts.update(shock for shock in w.shocks)
        table[name]=dict(year=w.year,pop=w.pop,births=w.births,deaths=w.deaths,net=w.net,
                         debt_share=w.debt/w.revenue,grp=w.grp,shocks_by_year_count=counts,
                         employment=w.jobs.sum(axis=1),regional_prices=w.regional_price,
                         score=w.score(),budget_error=w.budget_error,pop_error=w.pop_error)
    for row in table.values():
        row['difference_from_inertia']=row['pop']-table['inertia']['pop']
    return dict(seed=seed,years=years,technical_only=technical,scenarios=table,
                interpretation='Парные сценарии с общим seed. Разницы модельные. Проверка не доказывает причинность.')
