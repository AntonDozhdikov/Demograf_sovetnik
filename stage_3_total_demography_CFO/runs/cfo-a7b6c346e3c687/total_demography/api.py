"""API доверенного сервера. Авторизованного пользователя привязывает транспорт."""
import contextvars, contextlib, copy, json, os, threading, uuid
from datetime import datetime,timezone
from functools import wraps
from pathlib import Path
import numpy as np
from . import __version__,governance,local
from .core import World, ACTIONS, PROJECTS, PROJ, INDEX, POLICY
from .common import dumps, read, require, sha, digest
from .registry import INSTITUTIONS
FEDERAL=['president','government','presidential_administration','envoy']+[f'envoy:{i}' for i in range(1,8)]
INSTITUTIONAL=INSTITUTIONS['institutional_actions']
ROOT=None
POOL={}
LOCK=threading.RLock()
ACTOR=contextvars.ContextVar('tdc_actor',default='host')
NO_ROLE=object()
class DecisionError(ValueError):
    def __init__(self,message,code='invalid_decision'):
        self.payload=dict(status='error',code=code,message=str(message))
        super().__init__(str(message))

def _command(fn):
    @wraps(fn)
    def call(*args,**kwargs):
        try:
            return fn(*args,**kwargs)
        except DecisionError:
            raise
        except FileNotFoundError:
            raise DecisionError('Отсутствует обязательный файл данных или модели','artifact_unavailable') from None
        except (ValueError,TypeError,KeyError,IndexError,OverflowError) as exc:
            raise DecisionError(str(exc)) from None
    return call

@contextlib.contextmanager
def as_user(user):
    """Только для middleware после аутентификации. Не принимать user из тела команды."""
    token=ACTOR.set(str(user))
    try:yield
    finally:ACTOR.reset(token)
def host():
    if ACTOR.get()!='host':raise DecisionError('Требуются полномочия хоста','forbidden')
def bind(root):
    global ROOT
    host();ROOT=Path(root).resolve()
def rootpath():
    return ROOT or Path(os.environ.get('TOTAL_DEMOGRAPHY_HOME','.')).resolve()
def _world(key,role=NO_ROLE):
    if key not in POOL:raise DecisionError('Кампания не найдена','not_found')
    c=POOL[key]; user=ACTOR.get()
    if user!='host' and user not in c['players']:raise DecisionError('Нет доступа к кампании','forbidden')
    if role is not NO_ROLE and (role not in c['enabled'] or (user!='host' and role not in c['players'][user])):
        raise DecisionError('Роль недоступна','forbidden')
    return c
def _region(i):
    if type(i) is not int or i not in range(18):raise DecisionError('Субъект вне ЦФО')
    return i
def _governor(role):
    if isinstance(role,str) and role.startswith('governor:'):return _region(int(role.split(':')[1]))
    raise DecisionError('Требуется губернатор','forbidden')
def _reply(c,*,evidence_type=None,**fields):
    w=c['w']
    if evidence_type is None:
        evidence_type='scenario'
        if w.year==w.origin_year:
            evidence_type='nowcast' if w.year>=2026 else 'historical_reconstruction'
    return json.loads(dumps(dict(world_id=c['id'],revision=c['rev'],year=w.year,version=__version__,time=datetime.now(timezone.utc).isoformat(),
      status='ok',source='data/source_registry.json',evidence_type=evidence_type,
      units={'population':'чел.','births':'чел./год','deaths':'чел./год','net':'чел./год','salary':'руб./мес.',
       'life':'лет','tfr':'детей на женщину','money':f'руб. {w.origin_year} г.','unemployment':'доля',
       'prices':'индекс к начальному году','weights':'доли единицы'},**fields)))
def _guard(c,y,rev):
    if type(y) is not int or type(rev) is not int or (y,rev)!=(c['w'].year,c['rev']):
        raise DecisionError('Устаревший год или ревизия','conflict')

@_command
def initialize_world(config,seed):
    host()
    require(isinstance(config,dict),'Формат настроек кампании')
    require(type(seed) is int and seed>=0,'Seed должен быть неотрицательным целым числом')
    root=rootpath();path=root/'data/initial.json'; d=read(path)
    if 'start_year' in config:
        from .marl import history
        start=config['start_year']
        require(type(start) is int and (start==d['year'] or str(start) in d.get('history_starts',[])),'Исторический старт недоступен')
        d=history(d,start)
    w=World(d,seed,config.get('scenario','inertia'))
    governors=['governor:'+str(i) for i in range(18)]
    players=copy.deepcopy(config.get('players',{}))
    require(isinstance(players,dict) and all(isinstance(k,str) and k and isinstance(v,list)
            for k,v in players.items()),'Формат распределения ролей')
    roles=sum(players.values(),[])
    require(len(roles)==len(set(roles)) and set(roles)<=set(governors+FEDERAL) and 'host' not in players,'Конфликт распределения ролей')
    humans=config.get('human_regions',[])+[_governor(r) for r in roles if r in governors]
    for r in humans:w.mode[_region(r),:7]=0
    key=uuid.uuid4().hex
    c=dict(w=w,id=key,rev=0,players=players,enabled=governors,pending={},history=[],hidden=None,
           resolved={},data_sha=digest(path),policy=config.get('policy','auto'),events=[],ballots={})
    _attach(c)
    with LOCK:
        POOL[key]=c
    return _reply(c,policy=c['policy'],regions=w.names[:18])
def _attach(c):
    root=rootpath()
    p=root/'models/marl'
    m=read(p/'metrics.json') if (p/'metrics.json').exists() else {}
    if c['policy']=='auto':c['policy']='mappo' if m.get('trained') and m.get('validation_gain',-1)>0 else 'fixed'
    c['alternate']=None
    if c['policy'] not in ('fixed','mappo'):
        from . import baselines
        name=c['policy']
        require(name in baselines.NAMES,'Неизвестная политика')
        path=root/'experiments/compare.json'
        require(path.is_file(),'Сравнения недоступны')
        report=read(path)
        row=report['status'].get(name,{})
        require(not report['technical_smoke'] and row.get('status')=='completed' and
                name in report['returns'] and (row.get('trained') or name in ('Rule-Based','Random Feasible','MPC')),
                'Политика не прошла проверку')
        checkpoint=baselines._paths(name,root/'models/baselines')[0]
        require(checkpoint.exists() and digest(checkpoint)==row['sha256'] and
                c.get('policy_sha',row['sha256'])==row['sha256'],'Контрольная сумма политики изменилась')
        c['policy_sha']=row['sha256']
        c['alternate']=baselines.load(name,checkpoint.parent)
    c['net']=None
    if c['policy']=='mappo':
        require(m.get('trained') and (p/'best.safetensors').is_file(),'Обученные веса MAPPO недоступны')
        fingerprint=digest(p/'best.safetensors')
        require(c.get('policy_sha',fingerprint)==fingerprint,'Версия весов изменилась')
        from .marl import load
        c['net']=load(p/'best.safetensors')
        c['policy_sha']=fingerprint

@_command
def get_observation(world_id,role_id):
    with LOCK:
        return _observation(_world(world_id,role_id),role_id)

def _observation(c,role_id):
    w=c['w']
    if role_id in FEDERAL:
        scope={'observed':w.reported,'inspector_report':w.inspector_report,
               'inspector_fields':['checked','finding','appeal_pressure']}
        if role_id.startswith('envoy:'):
            i=17+int(role_id.split(':')[1])
            scope={'observed':dict(name=w.names[i],population=w.pop[i],net=w.net[i],grp=w.grp[i])}
        return _reply(c,**scope,governance=governance.observe(w,role_id),scope=role_id,mandate=INSTITUTIONS['roles'][role_id.split(':')[0]])
    r=_governor(role_id)
    rows=read(rootpath()/'data/initial.json').get('municipalities',[[]]*18)[r] if w.muni_counts[r] else []
    return _reply(c,municipalities=local.observe(w,r,rows),governance=governance.observe(w,role_id),record=w.record(r),observation=w.obs()[r],modes=[POLICY[x] for x in w.mode[r]],policy=c['policy'],
         weights=w.weights[r],queue=[p for p in w.queue if p['r']==r],age_sex=w.age[r],infrastructure=w.infra[r],load=w.load[r],
         economy=dict(production=w.gross_output[r],intermediate=w.intermediate[r],value_added=w.output[r],
                      positions=w.job_openings[r],occupied=w.jobs[r],wages=w.job_wage[r],effective_capacity=w.infrastructure_effective[r],
                      real_base=w.origin_year,regional_inflation=w.regional_inflation[r]),
         fiscal={k:v[r] for k,v in w.ledger.get('regional',{}).items() if isinstance(v,np.ndarray) and v.shape==(18,)},
         social_groups=w.social[r],plan_history=w.plan_history[r],sector_state=w.sectors[r],pending=c['pending'].get(role_id),notices=[x for x in w.notices if x['region']==r])
@_command
def get_available_actions(world_id,role_id):
    with LOCK:
        return _available_actions(_world(world_id,role_id),role_id)

def _available_actions(c,role_id):
    w=c['w'];kind=role_id.split(':')[0]
    legal={k:v for k,v in INSTITUTIONAL.items() if kind in v['actors']}
    if role_id in FEDERAL:return _reply(c,procedures=legal)
    r=_governor(role_id);rows=[]
    for j,a in enumerate(ACTIONS):
        try:q=w.quote(r,j,a['min_scale']);reason=None
        except ValueError as ex:q=None;reason=str(ex)
        rows.append(dict(**a,mode=POLICY[w.mode[r,PROJ[j]]],quote=q,reason=reason))
    return _reply(c,actions=rows,procedures=legal)
@_command
def set_policy_mode(world_id,region_id,project_id,mode):
    with LOCK:
        role='governor:'+str(_region(region_id));c=_world(world_id,role)
        require(mode in POLICY and project_id in PROJECTS,'Режим или проект')
        require(role not in c['pending'],'Сначала отзовите решение')
        c['w'].mode[region_id,PROJECTS.index(project_id)]=POLICY.index(mode)
        c['rev']+=1
        return _reply(c)
@_command
def set_priority_weights(world_id,role_id,weights):
    with LOCK:
        c=_world(world_id,role_id);r=_governor(role_id);a=np.asarray(weights,float)
        require(a.shape==(8,) and np.isfinite(a).all() and min(a)>=0 and a.max()>0,'Восемь неотрицательных весов')
        scaled=a/a.max()
        c['w'].weights[r]=scaled/scaled.sum();c['rev']+=1
        return _reply(c,weights=c['w'].weights[r])
@_command
def activate_federal_executive_mode(world_id,roles):
    host()
    with LOCK:
        c=_world(world_id)
        require(isinstance(roles,list) and len(roles)==len(set(roles)) and set(roles)<=set(FEDERAL),
                'Неподдерживаемая или повторная федеральная роль')
        c['enabled']=[r for r in c['enabled'] if r not in FEDERAL]+list(roles)
        c['pending']={k:v for k,v in c['pending'].items() if k in c['enabled']};c['rev']+=1
        return _reply(c,federal_executive_mode=list(roles))

def _check(w,role,row):
    require(isinstance(row,dict),'Формат решения')
    require(all(isinstance(row[k],list) for k in ('procedures','actions','remove','agreements') if k in row),
            'Ожидается список процедур, действий, кадровых решений или соглашений')
    require(isinstance(row.get('limits',{}),dict),'Ожидается словарь лимитов направлений')
    kind=role.split(':')[0]
    require(len(set(row.get('procedures',[])))==len(row.get('procedures',[])), 'Повтор процедуры')
    for proc in row.get('procedures',[]):
        require(proc in INSTITUTIONAL and kind in INSTITUTIONAL[proc]['actors'],'Процедура вне компетенции')
    if role in FEDERAL:
        require(set(row)<={'focus','procedures','remove','warn'} and type(row.get('focus',0)) is int and 0<=row.get('focus',0)<8,'Недопустимое федеральное решение')
        if set(row.get('procedures',[])) & {'dismissal','appoint_acting_governor'}:
            require(row.get('remove'),'Для кадрового решения укажите субъекты и основания')
        if 'warning_or_reprimand' in row.get('procedures',[]):
            require(row.get('warn'),'Для предупреждения укажите субъект')
        if 'warn' in row:
            require(role=='president' and isinstance(row['warn'],list),'Предупреждение вправе объявить Президент')
            for r in row['warn']:
                require(governance.grounds(w,_region(r),'warning'),'Нет материалов для предупреждения')
        if 'remove' in row:
            require(not set(row['remove']).intersection(row.get('warn',[])),'Два кадровых решения одновременно')
            require(role=='president','Только Президент')
            for r in row['remove']:
                require(governance.grounds(w,_region(r),'dismissal'),'Недостаточно материалов')
    else:
        r=_governor(role)
        require(set(row)<={'actions','agreements','resign','limits','procedures','appeal'},'Превышение полномочий')
        require(type(row.get('resign',False)) is bool and type(row.get('appeal',False)) is bool,'Тип кадрового заявления')
        if row.get('appeal'):require(any(n['region']==r and n.get('appeal') for n in w.notices),'Отсутствует решение для обжалования')
        for other in row.get('agreements',[]): require(_region(other)!=r,'Соглашение с самим собой')
        for k,v in row.get('limits',{}).items():
            require(k in PROJECTS and type(v) in (float,int) and 0<=v<=1,'Лимит направления')
            w.ceilings[r,PROJECTS.index(k)]=v
        for a in row.get('actions',[]):
            require(isinstance(a,dict) and {'action_id','scale'}<=set(a)<={'action_id','scale','municipality'} and a['action_id'] in INDEX,'Неизвестное действие или поля')
        w.plan({r:row.get('actions',[])},proposal=False)
@_command
def submit_decision(world_id,role_id,decision,year,revision):
    with LOCK:
        c=_world(world_id,role_id);_guard(c,year,revision)
        if decision is None:
            c['pending'].pop(role_id,None);return _reply(c,withdrawn=True)
        require(len(dumps(decision))<64000,'Размер пакета')
        _check(c['w'].clone(),role_id,decision)
        c['pending'][role_id]=copy.deepcopy(decision)
        return _reply(c,accepted=True)
def _auto(c,w,h):
    if c.get('alternate') is not None:
        from .marl import Env
        if c['policy']=='Random Feasible':
            # Детерминированный поток для года сохраняет тождество прогноза и загрузки.
            weights=np.random.default_rng([w.seed,w.year,402]).dirichlet(np.ones(8),18)
        else:
            weights=c['alternate'](Env(w))
        return dict(allocation=weights),None
    if c['net'] is None:return {},None
    from .marl import infer
    return infer(c['net'],w,h)

@_command
def resolve_year(world_id,expected_year,revision):
    host()
    with LOCK:
        c=_world(world_id);key=f'{expected_year}/{revision}'
        if key in c['resolved']:return copy.deepcopy(c['resolved'][key])
        _guard(c,expected_year,revision)
        w=c['w'].clone();require(w.year<2300,'Достигнут горизонт')
        orders=dict(federal={},resign=[],agreements=[],remove=[],warn=[],procedures=[],appeal=[],
                    president_controlled='president' in c['pending'])
        manual={};offers=[]
        for role,row in sorted(c['pending'].items()):
            _check(w,role,row)
            if role in FEDERAL:
                if 'focus' in row:orders['federal'][FEDERAL.index(role)]=row['focus']
                orders['remove']+=row.get('remove',[])
                orders['warn']+=row.get('warn',[])
            else:
                r=_governor(role);manual[r]=row.get('actions',[])
                if row.get('resign'):orders['resign'].append(r)
                if row.get('appeal'):orders['appeal'].append(r)
                for other in row.get('agreements',[]):offers.append((r,other))
            orders['procedures']+=[(role,p) for p in row.get('procedures',[])]
        for r,q in offers:
            if (r<q and (q,r) in offers) or ('governor:'+str(q) not in c['pending'] and (w.mode[q]!=0).all() and w.trust[q]>.37):
                orders['agreements'].append([r,q])
        # По истечении таймера транспорт вызывает этот же переход. Пропущенные роли ведёт ИИ.
        old=w.mode.copy()
        for i in range(18):
            if i not in manual:w.mode[i,w.mode[i]==0]=2
        kw,h=_auto(c,w,c['hidden'])
        w.advance(manual=manual,orders=orders,**kw);w.mode[:]=old
        c['w']=w;c['hidden']=h;c['rev']+=1
        c['events'].append(dict(year=w.year,orders=orders,decisions=c['pending'],shocks=w.shocks,notices=w.notices))
        c['pending']={}
        c['history'].append([w.record(r) for r in range(18)])
        result=_reply(c,regions=c['history'][-1],completed=w.completed,notices=w.notices,shocks=w.shocks,procedures=w.procedures)
        c['resolved'][key]=result
        return copy.deepcopy(result)
@_command
def forecast(world_id,scenario,horizon,seed):
    with LOCK:
        c=dict(_world(world_id))
        w=c['w'].clone(); h=c['hidden']
    require(type(horizon) is int and w.year<=horizon<=2300,'Горизонт вне кампании')
    require(type(seed) is int and seed>=0,'Seed должен быть неотрицательным целым числом')
    from .core import scenario as parse
    w.s=parse(scenario)
    w.mode[w.mode==0]=2
    w.rng=np.random.default_rng(seed);result=[]
    while w.year<horizon:
        kw,h=_auto(c,w,h) if w.s['adaptive'] else ({},None)
        w.advance(**kw)
        result.append(dict(year=w.year,pop=w.pop,births=w.births,deaths=w.deaths,net=w.net,grp=w.grp))
    return _reply(c,evidence_type='scenario',trajectory=result,policy=c['policy'] if w.s['adaptive'] else 'fixed',kind='Условный сценарий',seed=seed,scenario=w.s)
@_command
def export_report(world_id,region_id,period):
    r=_region(region_id)
    require(isinstance(period,(list,tuple)) and len(period)==2 and all(type(y) is int for y in period)
            and 2005<=period[0]<=period[1]<=2300,'Некорректный период отчёта')
    with LOCK:
        return _report(_world(world_id,'governor:'+str(r)),r,period)

def _report(c,r,period):
    w=c['w']
    return _reply(c,records=[row[r] for row in c['history'] if period[0]<=row[r]['year']<=period[1]],
        institutional_events=[n for e in c['events'] if period[0]<=e['year']<=period[1] for n in e['notices'] if n['region']==r],
        last_budget={k:v[r] for k,v in w.ledger.get('regional',{}).items()})
@_command
def ask_advisor(world_id,role_id,question):
    from .advisor import answer
    with LOCK:
        c=dict(_world(world_id,role_id))
        w=c['w'].clone()
        r=_governor(role_id)
    return _reply(c,advice=answer(w,r,question,rootpath(),c['net']))
def _pack(obj):
    if isinstance(obj,np.ndarray):return {'__array__':obj.tolist(),'dtype':obj.dtype.str}
    if isinstance(obj,dict):return {str(k):_pack(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [_pack(v) for v in obj]
    return obj
def _unpack(obj):
    if isinstance(obj,dict):
        if '__array__' in obj:
            dt=np.dtype(obj['dtype']);require(dt.kind in 'biuf','Тип массива')
            return np.array(obj['__array__'],dtype=dt)
        return {k:_unpack(v) for k,v in obj.items()}
    if isinstance(obj,list):return [_unpack(v) for v in obj]
    return obj
def _snapshot_hash(payload):
    return sha(json.dumps(payload,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode())

@_command
def save_game(world_id):
    host()
    with LOCK:
        c=_world(world_id)
        payload=_pack(dict(session={k:v for k,v in c.items() if k not in ('w','net','alternate')},
                    state={k:v for k,v in vars(c['w']).items() if k!='rng'},rng=c['w'].rng.bit_generator.state))
        payload=json.loads(dumps(payload))
        return dict(payload=payload,sha256=_snapshot_hash(payload))

@_command
def load_game(snapshot):
    host()
    payload=snapshot['payload']; checksum=snapshot['sha256']
    require(_snapshot_hash(payload)==checksum or sha(dumps(payload).encode())==checksum,'Повреждённое сохранение')
    d=_unpack(snapshot['payload']);c=d['session'];w=object.__new__(World);vars(w).update(d['state'])
    require(w.version==__version__ and c['data_sha']==digest(rootpath()/'data/initial.json'),'Версии ядра или данных несовместимы')
    w.rng=np.random.default_rng();w.rng.bit_generator.state=d['rng']
    key=uuid.uuid4().hex;c['id']=key;c['w']=w
    for result in c['resolved'].values():result['world_id']=key
    _attach(c)
    with LOCK:
        POOL[key]=c
    return _reply(c,policy=c['policy'])
