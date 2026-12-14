"""Версионированная передача игровому приложению и ограниченная ручная выгрузка."""
import inspect, io, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from . import __version__, api
from .common import atomic, digest, dumps, read, require, sha, write
from .registry import PROJECTS
from .core import INDEX,SCENARIOS
from .llm import TOOLS
METHODS='initialize_world get_observation get_available_actions set_policy_mode set_priority_weights submit_decision resolve_year forecast ask_advisor save_game load_game export_report activate_federal_executive_mode'.split()
SERVERS={'initialize_world','resolve_year','load_game','save_game','activate_federal_executive_mode'}
def schema():
    from .baselines import NAMES
    integer=dict(type='integer',minimum=0)
    region={**integer,'maximum':17}
    year={**integer,'minimum':2005,'maximum':2300}
    role={'type':'string','enum':[f'governor:{i}' for i in range(18)]+api.FEDERAL}
    portfolio=dict(type='object',additionalProperties=False,required=['action_id','scale'],properties={
        'action_id':dict(enum=list(INDEX)),'scale':dict(type='number',exclusiveMinimum=0),'municipality':integer})
    decision={'type':['object','null'],'additionalProperties':False,'properties':dict(
        focus=dict(**integer,maximum=7),procedures=dict(type='array',uniqueItems=True,items=dict(enum=list(api.INSTITUTIONAL))),
        actions=dict(type='array',maxItems=170,items=portfolio),agreements=dict(type='array',items=region),
        limits=dict(type='object',propertyNames=dict(enum=PROJECTS),additionalProperties=dict(type='number',minimum=0,maximum=1)),
        resign=dict(type='boolean'),appeal=dict(type='boolean'),remove=dict(type='array',items=region),warn=dict(type='array',items=region))}
    params=dict(config=dict(type='object',properties=dict(players=dict(type='object',additionalProperties=dict(type='array',items=role)),
            human_regions=dict(type='array',items=region),policy=dict(enum=['auto','fixed','mappo',*NAMES]),
            scenario=dict(oneOf=[dict(enum=list(SCENARIOS)),dict(type='object')]),
            start_year=dict(type='integer',minimum=2005,maximum=2026,description='Допустимые годы перечислены в data/initial.json, поле history_starts.'))),
        world_id=dict(type='string',pattern='^[0-9a-f]{32}$'),region_id=region,role_id=role,year=year,
        seed=integer,revision=integer,expected_year=year,horizon=year,decision=decision,
        mode=dict(enum=['human','fixed_ai','adaptive_ai']),project_id=dict(enum=PROJECTS),
        weights=dict(type='array',items=dict(type='number',minimum=0),minItems=8,maxItems=8),
        question=dict(type='string',minLength=1,maxLength=1200),period=dict(type='array',items=year,minItems=2,maxItems=2),
        snapshot=dict(type='object',required=['payload','sha256']),roles=dict(type='array',items=dict(enum=api.FEDERAL)),
        scenario=dict(oneOf=[dict(enum=list(SCENARIOS)),dict(type='object')]))
    ops={}
    for m in METHODS:
        names=list(inspect.signature(getattr(api,m)).parameters)
        ops[m]=dict(type='object',properties={name:params[name] for name in names},required=names,additionalProperties=False,
                    **{'x-scope':'host' if m in SERVERS else 'authorized_player'})
    return {'$schema':'https://json-schema.org/draft/2020-12/schema','$id':'urn:total-demography:commands:1',
        'title':'TOTAL DEMOGRAPHY — CFO / Python RPC','type':'object','required':['method','params'],'additionalProperties':False,
        'properties':{'method':dict(enum=METHODS),'params':dict(type='object')},'$defs':ops,
        'x-response':dict(type='object',required=['status','world_id','year','revision','version','units','time','source','evidence_type'],
                          properties=dict(status=dict(const='ok'),revision=integer,year=year,world_id=params['world_id'])),
        'x-save-game-response':params['snapshot'],
        'x-error':dict(type='object',required=['status','code','message'],properties=dict(status=dict(const='error'),
                   code=dict(type='string'),message=dict(type='string'))),
        'oneOf':[{'properties':{'method':{'const':m},'params':{'$ref':'#/$defs/'+m}}} for m in METHODS]}

def handoff(cfg,root=None,store=None,ready=False,run_id=None):
    info=dict(format='total-demography-factory/1',version=__version__,run_id=run_id,repo=cfg['repo'],ref=cfg['ref'],
      status='READY' if ready else 'PARTIAL_RESUMABLE',mode=cfg['mode'],source_commit=None,artifact_commit=None,
      pointer=None,files={},release_ids=[],initial='data/initial.json',policies=['fixed'],advisors=['numeric'],
      api=dict(module='total_demography.api',schema='game_interface/api.schema.json',methods=METHODS,server_only=sorted(SERVERS)),
      tools=sorted(TOOLS),models={},checks={},licenses=dict(code='Права автора проекта. Публичная лицензия кода отдельно не установлена.',
       data='Условия исходных наборов и ссылки в реестрах.',base='Лицензия и SHA проверяются в model_registry.json'),
      requirements={'training':'Colab CUDA L4 24 GB рекомендована, T4 с адаптацией. RAM и диск по замеру.',
        'local':'Python 3.11+, CPU для движка и MAPPO. Для NF4 требуется проверенный CUDA runtime.'},
      install=['python -m pip install -r requirements.txt','python -m pip install -e . --no-deps','python game_interface/example.py'],
      semantics={'turn':'год','campaign':[2036,2050,2070],'research':[2026,2036,2050,2070,2100,2300],
       'horizon':'Дальние исходы условны. Исторический старт задаётся start_year.',
       'auth':'Права определяет авторизованный сервер через api.as_user. Роль host недоступна клиенту.',
       'snapshot':'JSON. Целостность SHA256, доступ к выдаче и импорту только у хоста.',
       'resume':'MAPPO с границы эпизода, QLoRA с шага оптимизатора. Смена GPU может изменить округление.'})
    if root is None:
        info.update(status='PENDING_COLAB',profiles='Ревизии, веса, ссылки и метрики появятся после проверенного запуска.')
        return info
    if store:
        snap=store.pointer.get('final' if ready else 'latest') or {}
        info.update(source_commit=store.source_commit,artifact_commit=store.pointer_commit,pointer=store.pointer_path,
         files=snap.get('files',{}),snapshot=snap.get('id'),release_ids=[store.release['id']] if store.release else [],
         recovery_method='total_demography.storage.recover',
         recovery=dict(repo=cfg['repo'],ref=store.pointer_commit,
           run_id=run_id,selection='final' if ready else 'latest',destination='restored'))
    for path in ['model_registry.json','models/marl/metrics.json','experiments/compare.json','llm_status.json',
                 'experiments/smoke.json','experiments/transfer.json','data/research_registry.json']:
        if not (root/path).exists():continue
        row=read(root/path)
        if path.startswith('models/'):
            if row.get('trained'):info['policies'].append('mappo')
            info['models']['MAPPO']=row
        elif path=='llm_status.json':
            if row.get('trained'):info['advisors'].append('QLoRA')
            info['models']['SFT']={k:v for k,v in row.items() if k!='metrics'}
        elif path=='model_registry.json':info['models']['registry']=row
        elif path.endswith('compare.json'):
            info['comparators']=row['status']
            if not row['technical_smoke']:
                info['policies'].extend(name for name,v in row['status'].items()
                  if name in row['returns'] and v.get('status')=='completed' and v.get('sha256') and
                  (v.get('trained') or name in ('Rule-Based','Random Feasible','MPC')))
        elif path.endswith('research_registry.json'):info['triad']=row['research']['ML-4/TRIAD']
        else:info['checks'][path]=row
    return info

def integrate(root,src):
    # Физически отдельная распаковка без доступа к импортированным ранее объектам.
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        shutil.copytree(src/'total_demography',folder/'total_demography',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(root/'data',folder/'data')
        shutil.copytree(root/'game_interface',folder/'game_interface')
        require(read(folder/'game_interface/api.schema.json')==schema(),'Версия схемы API расходится с кодом')
        (folder/'advisor').mkdir()
        shutil.copy2(root/'advisor/index.json',folder/'advisor/index.json')
        m=root/'models/marl'
        if m.exists():
            (folder/'models/marl').mkdir(parents=True)
            for name in ('metrics.json','best.safetensors'):
                if (m/name).exists():shutil.copy2(m/name,folder/'models/marl'/name)
        env=dict(os.environ,PYTHONPATH=str(folder),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        p=subprocess.run([sys.executable,'-m','total_demography.checks',str(folder)],text=True,capture_output=True,env=env,cwd=folder,timeout=155)
        if p.returncode:raise RuntimeError('Проверка экспорта '+p.stderr[-1400:])
        report=json.loads(p.stdout.strip().splitlines()[-1])
        p=subprocess.run([sys.executable,'game_interface/example.py'],text=True,capture_output=True,env=env,cwd=folder,timeout=90)
        if p.returncode:raise RuntimeError('Пример API '+p.stderr[-1400:])
        return {**report,'standalone_example':'ok'}
def manual(root,output,contract):
    output.mkdir(exist_ok=True,parents=True)
    names=['01_ENGINE.zip','02_MARL.zip','03_LLM_ADAPTER.zip','04_EVIDENCE.zip','05_HANDOFF.zip']
    groups=[[] for _ in names]
    for f in sorted(root.rglob('*')):
        if not f.is_file():continue
        p=f.relative_to(root).as_posix()
        if 'checkpoints/' in p or (p.endswith('.pt') and not p.startswith('models/baselines/')):continue
        i=(1 if p.startswith('models/') else 2 if p.startswith('llm/') else 3 if p.startswith(('advisor/','experiments/')) else
           4 if p.startswith('game_interface/') else 0)
        groups[i].append((p,f))
    def fill(rows):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p,f in rows:
                if isinstance(f,bytes):z.writestr(p,f)
                else:z.write(f,p)
        return b.getvalue()
    # Сверхлимитный объект остаётся полностью в GitHub. Индекс указывает все его части.
    index=dumps(contract).encode()
    groups[-1].append(('game_handoff.json',index))
    packs=[]
    for name,g in zip(names,groups):
        if not g:continue
        size=sum(len(f) if isinstance(f,bytes) else f.stat().st_size for _,f in g)
        buf=fill(g) if size<140_000_000 else b''
        if not buf or len(buf)>70_000_000:
            g=[(name[:-4]+'_REMOTE.json',dumps({'paths':[k for k,_ in g],'full_manifest':'game_handoff.json'}).encode())]
            buf=fill(g)
        if packs and len(packs[-1][1])+len(buf)<50_000_000:
            prev,_,old=packs.pop()
            g=old+g;buf=fill(g);name=prev
        packs.append((name,buf,g))
    exports=[]
    for name,buf,g in packs:
        require(len(buf)<=70_000_000,'Лимит ручного архива')
        with zipfile.ZipFile(io.BytesIO(buf)) as z:require(z.testzip() is None,'Архив повреждён')
        atomic(output/name,buf)
        exports.append(dict(name=name,bytes=len(buf),sha256=sha(buf)))
    require(0<len(exports)<=5 and sum(f['bytes'] for f in exports)<=350_000_000,'Общий лимит')
    return exports
