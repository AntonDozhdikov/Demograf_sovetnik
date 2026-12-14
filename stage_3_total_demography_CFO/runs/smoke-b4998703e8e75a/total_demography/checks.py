"""Короткие проверки, запускаемые также после распаковки экспорта."""
import json, tempfile,time,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .common import read,write,require,dumps
from .core import World,ACTIONS,PROJECTS,PROJ,INDEX,FED
from .population import households
from . import api
from .advisor import tool,evidence

def must_fail(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError):return True
    raise AssertionError('Валидатор пропустил недопустимое решение')

def test_api(root):
    api.bind(root)
    cid=api.initialize_world({'players':{'a':['governor:0'],'b':['governor:17']}},47)['world_id']
    role='governor:0'
    with api.as_user('a'):
        must_fail(api.get_observation,cid,'governor:17')
        must_fail(api.resolve_year,cid,2026,0)
        must_fail(api.activate_federal_executive_mode,cid,['president'])
        must_fail(api.submit_decision,cid,role,{'actions':[dict(action_id='F06',scale=10**14)]},2026,0)
        must_fail(api.submit_decision,cid,role,{'remove':[1]},2026,0)
        must_fail(api.submit_decision,cid,role,{'actions':[dict(action_id='XXX',scale=1)]},2026,0)
        item=dict(action_id='F06',scale=20)
        must_fail(api.submit_decision,cid,role,dict(actions=[item,item]),2026,0)
        api.submit_decision(cid,role,dict(actions=[item],agreements=[17]),2026,0)
    with api.as_user('b'):
        api.submit_decision(cid,'governor:17',dict(agreements=[0]),2026,0)
    with ThreadPoolExecutor(2) as ex:
        a,b=list(ex.map(lambda _:api.resolve_year(cid,2026,0),range(2)))
    require(a==b and a['year']==2027,'Неидемпотентный переход')
    obs=api.get_observation(cid,role)
    require(any(p['j']==INDEX['F06'] for p in obs['queue']),'Потерян детский сад')
    s=api.save_game(cid)
    api.forecast(cid,'automation',2030,521)
    require(api.save_game(cid)['sha256']==s['sha256'],'Прогноз изменил кампанию')
    second=api.load_game(json.loads(dumps(s)))['world_id']
    require(api.resolve_year(cid,2027,1)['regions']==api.resolve_year(second,2027,1)['regions'],'RNG или очередь не восстановлены')
    api.activate_federal_executive_mode(cid,['envoy','president'])
    must_fail(api.submit_decision,cid,'envoy',{'remove':[0]},2028,3)
    api.submit_decision(cid,'envoy',{'procedures':['coordinating_meeting']},2028,3)
    api.set_policy_mode(second,0,'F','fixed_ai')
    api.set_priority_weights(second,role,[1]*8)
    require(len(api.get_available_actions(second,role)['actions'])==170,'Реестр API')
    require(len(api.export_report(second,0,[2026,2050])['records'])==2,'Отчётность')
    return dict(year=2028,duplicate='ok',parallel='ok',rng='ok',access='ok',forecast='ok',fem='ok')

def smoke(root,checkpoint_test=True):
    from . import marl
    d=read(root/'data/initial.json')
    require(len(set(d['names']))==25 and len(PROJECTS)==21 and len(INDEX)==170,'Размерность среды')
    w=World(d,73);require(w.age.shape==(25,2,111),'Модель когорт')
    w.mode[:]=0; w.fund=30000000.
    item=dict(action_id='F06',scale=20)
    before=w.pop.copy(); w.advance({i:[item] for i in range(18)})
    require(.01<w.ledger['transfers']['subsidies'].sum()<=30000000.1,'Конкуренция за трансферт')
    require(w.od.shape==(25,25) and (w.od>0).sum()==600 and abs(w.net.sum()-w.foreign.sum())<.001,'OD')
    require(np.max(abs(before+w.births-w.deaths+w.net-w.pop))<.001,'Демографический баланс')
    unchanged=(w.debt.copy(),w.pop.copy(),len(w.queue))
    w.replace(0,'resignation')
    require(w.acting[0] and np.array_equal(unchanged[0],w.debt) and np.array_equal(unchanged[1],w.pop) and unchanged[2]==len(w.queue),'Преемственность')
    must_fail(w.replace,1,'loss_of_trust')
    w.advance();w.advance()
    require(any(row[2]=='F06' for row in w.completed),'Лаг ввода')
    w.quality[0]=.31;w._budget();must_fail(w.quote,0,int(np.flatnonzero(FED)[0]),1)
    w.free[0]=0.;must_fail(w.quote,0,0,1)
    must_fail(tool,w,0,'{json',root)
    must_fail(tool,w,0,dict(tool='get_region_state',args=dict(region=17)),root)
    require(tool(w,0,'{"tool":"get_region_state","args":{"region":0}}',root)['region']==0,'Вызов инструмента')
    result={'structure':'ok','balances':'ok','turnover':'ok','cofunding':'ok','lag':'ok','tools':'ok','api':test_api(root)}
    from .comparisons import delegation_probe
    result['delegation']=delegation_probe(d)
    if checkpoint_test:
        with tempfile.TemporaryDirectory() as td:
            cfg=dict(seed=112,gamma=.982)
            args=(d,Path(td),cfg,time.monotonic()+120,lambda *x:None,True)
            status=marl.train(*args); second=marl.train(*args)
            require(status['updates']>=3 and status['episodes']==second['episodes'] and status['reload_year']==2027,'MAPPO smoke')
            result['mappo']=status
    return result

def calibrate(root,cfg):
    d=read(root/'data/initial.json')
    w=World(d,cfg['seed'])
    tests=[]; last=None; count=10000
    for n in ([10000,20000] if cfg['mode']=='SMOKE' else [10000,100000]):
        start=time.monotonic();z=households(w,n,cfg['seed'])
        means=np.bincount(z['region'],z['weight']*z['income'])/w.pop
        shift=None if last is None else float(np.mean(abs(means/last-1)))
        took=time.monotonic()-start
        cells=(z['region']*2+z['sex'])*111+z['age']
        weights=np.bincount(cells,z['weight'],minlength=w.age.size).reshape(w.age.shape)
        margin=float(np.max(abs(weights-w.age)))
        require(margin<.001,'Ошибка взвешивания возрастно-половых групп')
        employment=np.bincount(z['region'],z['weight']*z['employee'])/w.pop
        target=(w.profiles['employee']*w.age).sum((1,2))/w.pop
        tests.append(dict(n=n,seconds=took,income_relative_shift=shift,age_sex_max_abs_error=margin,
                          employment_mae_share=np.mean(abs(employment-target)),array_bytes=sum(x.nbytes for x in z.values())))
        if took<5:count=n
        last=means
    # В аналитических переходах полное население хранится по возрасту и полу.
    # Профили воспроизводятся по seed и не занимают место в частых checkpoint.
    w=World(d,cfg['seed']);start=time.monotonic()
    years=274
    for _ in range(years):w.advance()
    result=dict(years_per_sec=years/(time.monotonic()-start),last_year=w.year,last_mass_error=w.pop_error,
         last_budget_error=w.budget_error,profiles=tests,selected=count,seed=cfg['seed'],comparison='weighted income by region',
         calibration_residual=w.calibration_error,interpretation='Дальний прогон проверяет численную устойчивость.')
    require(w.year==2300,'Неверный горизонт сценария')
    return result
if __name__=='__main__':
    root=Path(sys.argv[1])
    report=test_api(root)
    m=root/'models/marl/metrics.json'
    trained=m.exists() and read(m).get('trained')
    name='mappo' if trained else 'fixed'
    start=api.initialize_world({'policy':name},86)
    cid=start['world_id']
    require(api.resolve_year(cid,2026,0)['year']==2027,'Не загружена политика')
    advice=api.ask_advisor(cid,'governor:0','Сколько стоит детский сад F06?')
    report.update(policy=name,advisor='numeric',response_fields=sorted(advice))
    print(dumps(report))
