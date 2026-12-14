"""Последовательное исполнение ячеек Colab. Граница долговременного состояния — проверенный snapshot."""
from __future__ import annotations
import html, json, os, platform, shutil, sys, tempfile, time
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
from . import __version__, storage, llm
from .common import atomic, digest, dumps, read, require, sha, write

NAMES=['Среда','GitHub и восстановление','Данные','Реестры','Проверки','Калибровка','MAPPO',
       'Сравнения','Примеры и поиск','QLoRA','Экспорт и API','Публикация']
WEIGHTS=[1,2,4,1,6,5,32,12,4,27,2,4]
MODES=('SMOKE','FULL_BUDGETED_12H','FULL_RESEARCH_EXTENDED')
NOTEBOOK='TOTAL_DEMOGRAPHY_CFO_RESEARCH.ipynb'

def clock(seconds):
    if seconds is None:return '—'
    t=max(0,int(seconds))
    return f'{t//3600:02}:{t//60%60:02}:{t%60:02}'

def profile():
    import torch
    torch.set_num_threads(1)
    return dict(python=platform.python_version(),cpu=os.cpu_count(),disk_free=shutil.disk_usage('.').free,
                packages={**llm._versions(),**{k:version(k) for k in ('numpy','pandas','pyarrow','openpyxl','safetensors','requests')}},
                **llm._hardware())

def asset_files(src):
    for name in ('total_demography','tests','game_interface'):
        for p in sorted((src/name).glob('*')):
            if p.is_file() and p.suffix in ('.py','.tsv','.json','.md','.yaml'):
                yield p.relative_to(src).as_posix(),p
    for name in ['pyproject.toml','requirements.txt','README.md','build_notebook.py']:
        yield name,src/name

class Run:
    def __init__(self,cfg,src,base=None,display=True):
        self.src=Path(src).resolve()
        self.cfg=cfg=dict(cfg)
        self.smoke=cfg['mode']=='SMOKE'
        require(cfg['mode'] in MODES and .95<=cfg['gamma']<=.995,'Режим или параметр gamma')
        require(0<cfg['hours']<=72 and .5<=cfg['memory_target']<cfg['memory_limit']<=.85,'Лимиты времени или памяти')
        require(type(cfg['seed']) is int and 0<=cfg['seed']<2**32,'Номер эксперимента seed')
        self.hw=profile()
        self.start=time.monotonic()
        self.end=self.start+cfg['hours']*3600
        self.reserve=min(2100,max(30,cfg['hours']*3600*.065))
        self.base=Path(tempfile.mkdtemp(prefix='td-cfo-',dir=base))
        self.root=self.base/'state'
        self.out=self.base/'download'
        self.code={k:digest(f) for k,f in asset_files(self.src)}
        experiment={k:v for k,v in cfg.items() if k not in ('hours','resume','run_id','memory_target','memory_limit','llm_microbatch')}
        self.identity=sha(json.dumps(dict(code=self.code,experiment=experiment),sort_keys=True).encode())
        self.run_id=storage._run_name(cfg.get('run_id') or ('smoke-' if self.smoke else 'cfo-')+self.identity[:14])
        self.finished=0
        self.stage=0
        self.blocked=False
        self.reason=''
        self.last='—'
        self.gh='ожидание'
        self.timings={}
        self.checkpoint_times=[]
        self.store=None
        self.events=[]
        self.box=None
        self.t0=self.start
        self.first_step=None
        self.last_ui=0
        self.last_save=self.start
        self.link=None
        if display:
            try:
                from IPython.display import display as show
                import ipywidgets
                self.box=ipywidgets.HTML()
                show(self.box)
            except ImportError:
                self.box=None
        self.draw(label='Подготовка',force=True)
        print(f"{self.run_id} · Python {self.hw['python']} · {self.hw['gpu'] or 'CPU'} · "
              f"RAM {self.hw['ram']['total']/2**30:.1f} ГиБ · диск {self.hw['disk_free']/2**30:.1f} ГиБ")
    def draw(self,n=0,total=0,metrics=None,label='',force=False):
        now=time.monotonic()
        if not force and now-self.last_ui<1.5:return
        self.last_ui=now
        frac=min(1,n/total) if total else 0
        progress=(sum(WEIGHTS[:self.stage])+frac*WEIGHTS[self.stage])*100/sum(WEIGHTS)
        if self.reason or self.blocked:progress=sum(WEIGHTS[:self.finished+1])*100/sum(WEIGHTS)
        ram=llm._ram()
        stats=f"RAM {1-ram['available']/ram['total']:.0%}"
        if self.hw['gpu']:
            g=llm._gpu_stats(self.hw['device'])
            stats+=f" · VRAM {g['used_bytes']/g['total_bytes']:.0%} · пик {g['peak_fraction']:.0%}"
        m=metrics or {}
        measures=' · '.join(f'{k} {m[k]:.4g}' for k in ['loss','reward','stale','tokens_per_second'] if k in m)
        if total and self.first_step is None:self.first_step=(n,now)
        eta=None
        if total and n>self.first_step[0]:eta=(now-self.first_step[1])*(total-n)/(n-self.first_step[0])
        parts=[f'{self.stage:02} {NAMES[self.stage]}',label,f'{n}/{total}' if total else '',
               f'прошло {clock(now-self.start)}',f'до конца этапа ≈ {clock(eta)}' if eta is not None else '',measures]
        line=' · '.join(x for x in parts if x)
        state=f"{self.hw['gpu'] or 'CPU'} · {stats} · GitHub {self.gh} · SHA {self.last}"
        if self.box is not None:
            self.box.value=(f'<b>{progress:.1f}%</b> <progress max="100" value="{progress}" style="width:60%"></progress>'
                            f'<br>{html.escape(line)}<br><small>{html.escape(state)}</small>')
        elif force and not total:print(line)
    def log(self,**item):
        self.events.append(dict(stage=self.stage,utc=datetime.now(timezone.utc).isoformat(),**item))
        write(self.base/'log.json',self.events)
    def _checkpoint(self,final=False,best=False):
        now=time.monotonic()
        self.gh='проверка SHA256'
        self.draw(label=self.gh,force=True)
        write(self.root/'experiments/log.json',self.events)
        meta=dict(finished=self.finished,stage=self.stage,final=final,best=best,
                  timings=self.timings,identity=self.identity,reason=self.reason,smoke=self.smoke)
        snap=self.store.checkpoint(self.root,meta)
        self.last=self.store.pointer_commit[:9]
        self.last_save=time.monotonic()
        self.checkpoint_times.append(self.last_save-now)
        self.gh='проверен'
        self.log(snapshot=snap['id'],seconds=self.checkpoint_times[-1],mode=self.store.mode)
    def hook(self,n,total,metrics,sync):
        self.draw(n,total,metrics)
        if sync:
            self._checkpoint()
            self.draw(n,total,metrics,force=True)
    def _config_files(self):
        write(self.root/'configs/run.json',dict(self.cfg,run_id=self.run_id))
        write(self.root/'manifests/environment.json',self.hw)
        write(self.root/'manifests/source.json',dict(commit=self.store.source_commit,sha256=self.code,
             inputs=self.tree,version=__version__,fingerprint=self.identity))
    def connect(self,token):
        self.stage=1
        self.t0=time.monotonic()
        self.first_step=None
        self.draw(label='Проверка прав и входных файлов',force=True)
        try:
            from . import data
            self.store=s=storage.Store(self.cfg['repo'],self.cfg['ref'],token)
            self.tree=s.discover()
            paths={x['path'] for x in self.tree}
            need={data.HANDOFF,data.DEMOGRAPHY,data.SOCIO1,data.SOCIO2,data.SOCIO3,data.SOCIAL}
            require(need<=paths,'Пропущенные файлы Stage 1/2 '+str(sorted(need-paths)))
            t=time.monotonic()
            size=sum(len(s.read(path)) for path in (data.HANDOFF,data.DEMOGRAPHY))
            rate=size/max(.001,time.monotonic()-t)
            s.start(self.run_id,self.identity,resume=self.cfg['resume'])
            meta=s.restore(self.root)
            self.gh='проверен'
            if meta:
                require(meta['identity']==self.identity,'Другая сборка или конфигурация')
                self.finished=meta['finished']
                self.last=s.pointer_commit[:9]
                self.timings=dict(meta['timings'])
                self.events=read(self.root/'experiments/log.json')
                require(read(self.root/'manifests/source.json')['sha256']==self.code,'Состав сборки изменился')
                self.log(resumed=self.last,hardware=self.hw,previous=read(self.root/'manifests/environment.json').get('gpu'))
                self.recovered_final=bool(meta['final'])
            else:
                self.recovered_final=False
                self.finished=1
                self._config_files()
                self.timings['1']=time.monotonic()-self.t0
                self.log(read_bytes_per_second=rate,store=s.mode,release_issue=s.release_issue,
                         preflight_seconds=self.timings['1'])
                self._checkpoint()
            if not self.recovered_final and meta:
                self._config_files()
            # Публикуется чистая копия без вывода ячеек и пользовательских секретов.
            published=s.pointer.get('published',{}).get('files',{})
            if 'notebooks/'+NOTEBOOK not in published:
                src_files={k:f.read_bytes() for k,f in asset_files(self.src)}
                src_files['notebooks/'+NOTEBOOK]=(self.src/NOTEBOOK).read_bytes()
                s.publish(src_files)
            print(f"GitHub {s.mode} · вход {s.source_commit[:10]} · подтверждено по этап {self.finished:02} · {len(self.tree)} файлов в индексе")
            self.stage=self.finished
            self.draw(1,1,label='Доступ проверен',force=True)
        except Exception as exc:
            self.fail(exc)
    def fail(self,exc):
        self.blocked=True
        self.gh='ошибка' if isinstance(exc,storage.StorageError) else self.gh
        self.reason=f'{type(exc).__name__} · {str(exc)[:650]}'
        self.log(error=self.reason)
        self.draw(label='FAILED',force=True)
        raise RuntimeError(f'FAILED · {self.stage:02} · {self.reason} · {self.run_id} · {self.cfg["ref"]} · '
                           f'checkpoint {self.last}. После устранения причины повторите Run all с RESUME=True.') from None
    def step(self,number):
        if self.blocked:return
        if number<=self.finished and number!=11:return
        if self.reason and number not in (10,11):return
        if self.reason and self.finished<8 and number==10:return
        if number!=11 and not self.reason:require(number==self.finished+1,'Нарушена последовательность ячеек')
        self.stage=number
        self.t0=time.monotonic()
        self.first_step=None
        self.draw(force=True)
        try:
            if number==11:return self.finish()
            if not self.reason and self.t0>=self.end-self.reserve and not self.smoke:
                self.reason=f'Время зарезервировано для записи перед этапом {number:02}'
                self._checkpoint()
                return
            require(shutil.disk_usage(self.base).free>500_000_000,'Свободно менее 500 МБ на рабочем диске')
            summary=getattr(self,'stage'+str(number))()
            self.timings[str(number)]=time.monotonic()-self.t0
            self.log(result=summary,seconds=self.timings[str(number)],reason=self.reason)
            if not self.reason:self.finished=number
            self._checkpoint(best=number==6 and not self.reason and not self.smoke)
            self.draw(1,1,label=summary,force=True)
        except Exception as exc:
            self.fail(exc)
    def stage2(self):
        from . import data,research
        p=self.root/'data'
        d=data.prepare(self.tree,self.store.read,p)
        # Проверяем дерево и blob каждой из закреплённых исторических ревизий отдельно.
        research.augment(d,self.store.read_ref,p)
        write(p/'initial.json',d)
        registry=read(p/'source_registry.json')
        for k,r in registry.items():
            if isinstance(r,dict) and 'git_blob_sha' in r:
                r['revision']=self.store.source_commit
                r['url']=r['url'].replace('/blob/main/',f'/blob/{self.store.source_commit}/')
        write(p/'source_registry.json',registry)
        report=read(p/'research_registry.json')
        issues={k:r.get('detail') for k,r in report['sources'].items() if r['status']!='read'}
        self.log(supplemental_source_issues=issues)
        if issues:print('Пропуски дополнительных источников ·',', '.join(issues),'· см. data/research_registry.json')
        return f"{len(d['names'])} территорий · {sum(map(len,d['municipalities']))} муниципалитетов · {report['research']['ML-4/TRIAD']['status']}"
    def initial(self):return read(self.root/'data/initial.json')
    def stage3(self):
        from . import registry as reg
        from .core import World,SCENARIOS
        w=World(self.initial(),self.cfg['seed'])
        require(len(reg.ACTIONS)==len({a['action_id'] for a in reg.ACTIONS})==170 and len(reg.PROJECTS)==21,'Неполный реестр')
        require(np.isfinite(w.prices).all() and (w.prices>0).all() and w.prices.shape==(18,170),'Цены')
        write(self.root/'action_registry/catalog.json',dict(projects=reg.PROJECT_REGISTRY,actions=reg.ACTIONS,
             names=w.names[:18],price_per_unit=w.prices,factors=w.factor,capacity=w.capacity,
             type='Оценки в рублях базового года. Сценарные коэффициенты описаны в price_basis.'))
        write(self.root/'institutional_environment/registry.json',dict(institutions=reg.INSTITUTIONS,sources=reg.SOURCE_REGISTRY))
        write(self.root/'configs/scenarios.json',SCENARIOS)
        return '170 мер · 21 направление · 216 отраслевых ролей'
    def stage4(self):
        from . import checks
        report=checks.smoke(self.root)
        write(self.root/'experiments/smoke.json',report)
        spec=llm.probe(self.root,self.cfg)
        if not spec['selected']:
            print('Проверка QLoRA ·',spec['reason'],'· подробности в model_registry.json')
        return 'Балансы, API и MAPPO проверены · QLoRA '+spec['status']
    def stage5(self):
        from . import checks,baselines,marl
        from .comparisons import historical_replay
        stats=checks.calibrate(self.root,self.cfg)
        replay=historical_replay(self.initial(),self.cfg['seed'])
        write(self.root/'calibration/historical_replay.json',replay)
        write(self.root/'calibration/report.json',stats)
        d=self.initial()
        for i,name in enumerate(('Rule-Based','Random Feasible')):
            baselines.run(name,lambda seed:marl.Env(marl.base_world(d,seed)),self.root/'models/baselines',
                          seed=self.cfg['seed'],steps=8 if self.smoke else 32)
            self.draw(i+1,2,label=name)
        return f"{stats['years_per_sec']:.1f} года/с · контроль до {stats['last_year']}"
    def stage6(self):
        from . import marl
        seconds=max(0,self.end-self.reserve-time.monotonic())
        deadline=time.monotonic()+(180 if self.smoke else seconds*.41)
        result=marl.train(self.initial(),self.root/'models/marl',self.cfg,deadline,self.hook,self.smoke)
        if not self.smoke and not result['trained']:
            self.reason='MAPPO · '+result['status']
        return f"{result.get('episodes',0)} эпизодов · {result['status']}"
    def stage7(self):
        from . import baselines as b,marl
        base=self.root/'models/baselines'
        d=self.initial()
        seeds=(2701,2702)
        years=6
        # Один и тот же год, сценарий и seed у всех сравниваемых стратегий.
        def evaluate(name):
            returns=[]
            for seed in seeds:
                policy=b.load(name,base)
                env=marl.Env(marl.base_world(d,seed,test=True))
                score=np.zeros(18)
                for k in range(years):
                    score+=env.step(policy(env))*self.cfg['gamma']**k
                returns.append(float(np.mean(score+env.w.terminal()*self.cfg['gamma']**years)))
            return returns
        net=marl.load(self.root/'models/marl/best.safetensors')
        from .comparisons import scenarios
        write(self.root/'experiments/scenarios.json',scenarios(d,self.cfg['seed'],net,2 if self.smoke else 10,self.smoke))
        notes={'status':{},'returns':{},'seeds':seeds,'years':years,'gamma':self.cfg['gamma'],
              'scope':'MAPPO управляет иерархией. Другие политики выбирают приоритеты губернаторов. Оценка по общим сценариям.',
              'technical_smoke':self.smoke,'split':'Исторические старты до 2018, проверка 2019–2021, контроль 2022–2024 по полным рядам.'}
        notes['returns']['fixed']=marl.evaluate(None,d,seeds,years,test=True,gamma=self.cfg['gamma'])
        notes['returns']['MAPPO']=marl.evaluate(net,d,seeds,years,test=True,gamma=self.cfg['gamma'])
        end=time.monotonic()+(240 if self.smoke else min(5400,.20*max(0,self.end-self.reserve-time.monotonic())))
        order=('Rule-Based','Random Feasible','HAPPO','MATD3','MADDPG','IPPO','Double Dueling DQN','MPC')
        for i,name in enumerate(order):
            now=time.monotonic()
            allotted=(end-now)/(len(order)-i)
            steps=(8 if name in ('Rule-Based','Random Feasible','MPC') else 24) if self.smoke else (32 if name in ('Rule-Based','Random Feasible','MPC') else 512)
            if allotted<=0:
                notes['status'][name]=dict(status='skipped',reason='Остаток времени выделен советчику')
                continue
            result=b.run(name,lambda seed:marl.Env(marl.base_world(d,seed)),base,seed=self.cfg['seed'],steps=steps,deadline=now+allotted)
            notes['status'][name]={k:v for k,v in result.items() if k!='curve'}
            if result['status']=='completed':
                notes['returns'][name]=evaluate(name)
                path=base/result['checkpoint']
                notes['status'][name]['sha256']=digest(path)
            write(self.root/'experiments/compare.json',notes)
            if time.monotonic()-self.last_save>1050:self._checkpoint()
            self.draw(i+1,len(order),label=name)
        write(self.root/'experiments/compare.json',notes)
        return f"{len(notes['returns'])-2} сравнительных стратегий"
    def stage8(self):
        from . import advisor,marl
        net=marl.load(self.root/'models/marl/best.safetensors')
        rows=advisor.corpus(self.initial(),self.root,net,self.smoke)
        split={k:Counter(r['task'] for r in rows if r['split']==k) for k in ['train','validation']}
        require(all(set(s)==set(advisor.TASKS) for s in split.values()),'Нет полного покрытия задач советчика')
        years=[{row['origin_year'] for row in rows if row['split']==part} for part in split]
        require(not years[0].intersection(years[1]),'Пересечение стартовых лет корпуса')
        routes=Counter()
        for row in rows:
            response=json.loads(row['messages'][-1]['content'])
            if 'tool' in response:routes[response['tool']]+=1
        require(set(routes)==llm.TOOLS,'Неполный набор примеров вызова инструментов')
        write(self.root/'advisor/summary.json',dict(counts=split,tools=routes,examples=len(rows),years=years,
            sha256=digest(self.root/'advisor/examples.json'),source='Вычисленные сценарии с проверенными ссылками'))
        return f'{len(rows)} примеров · {len(advisor.TASKS)} типов задач'
    def stage9(self):
        p=self.root/'model_registry.json'
        reg=read(p)
        if self.hw['gpu'] and not reg.get('selected'):
            reg=llm.probe(self.root,self.cfg)
        if reg.get('selected') and reg.get('hardware',{}).get('gpu')!=self.hw['gpu'] and self.hw['gpu']:
            spec=reg['selected']
            spec['benchmark']=llm._smoke(spec,self.hw,self.cfg['mode'])
            reg['hardware']=self.hw
            write(p,reg)
        deadline=self.end-self.reserve-max(30,2*max(self.checkpoint_times or [0]))
        result=llm.train(self.root,read(self.root/'advisor/examples.json'),self.cfg,deadline,self.hook)
        if not self.smoke and not result.get('trained'):
            self.reason='QLoRA · '+str(result.get('reason') or result['status'])
        if result.get('trained'):
            report=result['metrics']['after_reload']
            if not report.get('live_region_tool'):
                retry=llm._probe_conversation()
                retry[0]['content']+=' Формат ответа {"tool":"имя","args":{"region":номер}}. Используй данные запроса.'
                report['live_region_tool']=llm._exercise_tool(self.root,llm.generate(self.root,retry,72))
                write(self.root/'llm_status.json',result)
                registry=read(p)
                registry['adapter']['reload']=report
                write(p,registry)
            if not report['live_region_tool']:
                self.reason='Адаптер загружен, вызов get_region_state не подтверждён. Повторите этап 09 с RESUME=True.'
        return f"{result['status']} · {result.get('done',0)}/{result.get('total',0)}"
    def stage10(self):
        from . import factory
        for key,path in asset_files(self.src):
            require(digest(path)==self.code[key],'Изменение исходных файлов в ходе запуска')
            atomic(self.root/key,path.read_bytes())
        write(self.root/'game_interface/api.schema.json',factory.schema())
        result=factory.integrate(self.root,self.src)
        info=read(self.root/'llm_status.json') if (self.root/'llm_status.json').exists() else {}
        if info.get('trained'):
            report=info['metrics']['after_reload']
            result['llm_reload']=report
            result['tool_quality']='live_call_confirmed' if report.get('live_region_tool') else 'numerical_fallback_recommended'
        write(self.root/'experiments/transfer.json',result)
        return 'Отдельный процесс · '+result['policy']+' · API и пример проверены'
    def finish(self):
        from . import factory
        s=self.store
        ready=False
        if self.finished>=10 and not self.smoke and not self.reason:
            policy=read(self.root/'models/marl/metrics.json')
            model=read(self.root/'llm_status.json')
            check=read(self.root/'experiments/transfer.json')
            reg=read(self.root/'model_registry.json')
            ready=bool(policy['trained'] and policy['updates']>0 and model['trained'] and model['done']>=2 and
                model['revision']==reg['selected']['revision'] and check['policy']=='mappo' and
                check['llm_reload']['generation_examples'] and check['llm_reload'].get('live_region_tool') and check['standalone_example']=='ok' and
                (self.root/'llm/adapter/adapter_model.safetensors').stat().st_size>0)
            require(ready,'Неполный комплект, статус READY запрещён')
            if not self.recovered_final:
                self.log(result='export_checked',verification=storage.WRITE_VERIFICATION)
                self._checkpoint(final=True)
        handoff=factory.handoff(self.cfg,self.root,s,ready,self.run_id)
        handoff['reason']=self.reason or ('SMOKE · только техническая проверка' if self.smoke else None)
        handoff['finished']=self.finished
        handoff['verification']=storage.WRITE_VERIFICATION
        handoff['technical_only']=self.smoke
        if self.smoke:
            handoff['status']='PARTIAL_RESUMABLE'
            handoff['comparators_training_for_testing_only']=True
        if self.finished<8:
            handoff.update(policies=[],advisors=[],install=[],initial=None)
        published=s.pointer.get('published',{}).get('files',{}).get('game_interface/game_handoff.json')
        if published and self.recovered_final:
            payload=s.read_ref(published['commit'],published['path'])
            require(sha(payload)==published['sha256'],'Контракт повреждён')
            existing=json.loads(payload)
            if existing.get('status')=='READY' and existing.get('snapshot')==handoff['snapshot']:
                handoff=existing
        payload=dumps(handoff).encode()
        if published and sha(payload)==published['sha256']:
            rev=published['commit']
        else:
            rev=s.publish({'game_interface/game_handoff.json':payload})
        self.link=f'https://github.com/{s.repo}/blob/{rev}/{s.base}/game_interface/game_handoff.json'
        self.contract=handoff
        exports=factory.manual(self.root,self.out,handoff)
        self.draw(1,1,label=handoff['status'],force=True)
        print(f"{handoff['status']} · {clock(time.monotonic()-self.start)} · {self.run_id} · {self.last}")
        if handoff['reason']:print(handoff['reason'])
        if self.reason:print('После устранения причины повторите Run all с теми же параметрами и RESUME=True.')
        if self.smoke:print('Для обучения выберите FULL_BUDGETED_12H и оставьте RUN_ID пустым.')
        print(self.link)
        print('Дополнительные архивы ·',self.out)
        for f in exports:print(f"{f['name']} · {f['bytes']/1e6:.2f} МБ")
        return exports
