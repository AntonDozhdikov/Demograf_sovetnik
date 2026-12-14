"""Числовой советчик и корпус, построенный на воспроизводимых ветвях симуляции."""
import re,time,math,random
from collections import Counter
import numpy as np
from .common import read,write,require,dumps
from .registry import ACTIONS,INSTITUTIONS,SOURCE_REGISTRY
from .core import World, INDEX,PROJ,scenario
from .llm import TOOLS, _parse_object, _tool_valid
TASKS=['демография','прогноз','миграция','меры','бюджет','право','кризис','критика']
SYSTEM='Работай в пределах полномочий губернатора. Используй переданные расчёты. Ответь одним JSON. Укажи вид оценки и источник. Для запроса данных верни только tool и args.'
def tokenize(s):return re.findall('[а-яёa-z0-9]{3,}',s.lower())
def _documents(root):
    from pathlib import Path
    docs={k:dumps(v) for k,v in SOURCE_REGISTRY.items()}
    docs['agent_constitution']=Path(__file__).with_name('agent_constitution.yaml').read_text(encoding='utf-8')
    for a in ACTIONS:docs[a['action_id']]=' '.join([a['title_ru'],a['eligibility'],a['scale_unit']])
    for code,proc in INSTITUTIONS['institutional_actions'].items():docs[code]=dumps(proc)
    for code,name in [('stage12','source_registry'),('research','research_registry')]:
        p=root/'data'/f'{name}.json'
        if not p.exists():continue
        d=read(p)
        d=d.get('research',d)
        docs[code]=name+' '+', '.join(d)
        for k,v in d.items():docs[code+'/'+k]=dumps(v)[:2800]
    docs['scenario']='Годовые переходы движка. Сценарий зависит от предпосылок. Разность ветвей не доказывает причинность.'
    docs['marl']='Предложения и переходы иерархической политики. Проверяется бюджет, право и фактическое исполнение.'
    docs['budget']='Бюджет субъекта. Сумма доступного лимита за вычетом ранее принятых обязательств и обслуживания долга.'
    docs['law_414/procedure']=dumps(INSTITUTIONS['governor_procedure'])
    return docs

def _index(docs):
    return {k:dict(Counter(tokenize(s))) for k,s in docs.items()}

def evidence(root):
    docs=_documents(root)
    write(root/'advisor/index.json',dict(documents=docs,index=_index(docs)))
    return docs

def _citation(source_id,docs):
    record=dict(evidence_id=source_id,text=docs[source_id][:500])
    entry=SOURCE_REGISTRY.get(source_id)
    if entry:
        record.update({key:entry[key] for key in ('title','evidence_type','url','official_portal','date','revision') if key in entry})
    return record

def retrieve(root,query):
    path=root/'advisor/index.json'
    if path.exists():
        db=read(path)
    else:
        docs=_documents(root)
        db=dict(documents=docs,index=_index(docs))
    docs=db['documents']; q=set(tokenize(query))
    query_ids={key.lower() for key in re.findall(r'[\w/-]+',query)}
    df=Counter(token for item in db['index'].values() for token in item)
    weights={token:1.0 if token in q else .25 for token in df
             if token in q or len(token)>=6 and any(token[:5]==t[:5] for t in q if len(t)>=6)}
    scored=[]
    for k,item in db['index'].items():
        val=sum(weights[t]*math.log((len(docs)+1)/(df[t]+1))*min(v,3)
                for t,v in item.items() if t in weights)/(1+.01*len(item))
        if k.lower() in query_ids:val+=100
        if val:scored.append((val,k))
    return [_citation(k,docs) for _,k in sorted(scored,reverse=True)[:4]]

def quote(w,r,j,scale):
    a=ACTIONS[j];q=w.quote(r,j,scale)
    require(all(math.isfinite(q[key]) and q[key]>=0 for key in ('capex','opex','reserved','nominal')),
            'Некорректная сценарная стоимость')
    return dict(action_id=a['action_id'],title=a['title_ru'],scale=scale,unit=a['scale_unit'],
        capex_rub=round(q['capex']),opex_annual_rub=round(q['opex']),reserved_rub=round(q['reserved']),
        nominal_rub=round(q['nominal']),lag=[a['lead_time'],a['lag_max']],eligibility=a['eligibility'],
        cost_range=[round(q['reserved']*z) for z in a['uncertainty']['cost_multiplier_range']],
        evidence_id='wage_proxy_v1',legal_evidence_ids=a['eligibility_source_ids'],
        type='Сценарная оценка стоимости')
def branch(w,r,actions,years,sc,seed,end):
    z=w.clone(); z.rng=np.random.default_rng(seed)
    z.s=scenario(sc)
    for row in actions:z.mode[r,PROJ[INDEX[row['action_id']]]]=0
    applied=[]
    for i in range(years):
        if time.monotonic()>end:raise TimeoutError('Превышено время расчёта советчика')
        z.advance(manual={r:actions} if i==0 else {})
        if not i:applied=[ACTIONS[j]['action_id'] for reg,j,_ in z.executed if reg==r]
    return z.record(r),applied

def tool(w,r,call,root,net=None,seconds=15):
    if isinstance(call,str):
        require(len(call)<=8000,'Объём JSON')
        call=_parse_object(call)
    require(_tool_valid(call),'Неизвестный инструмент или неверные аргументы')
    name=call['tool'];a=call['args']
    require(type(r) is int and a['region']==r,'Доступ только к своему субъекту')
    years=a.get('years',min(3,2300-w.year))
    if name in ('get_demographic_forecast','simulate_scenario','compare_policy_packages','estimate_action_effect'):
        require(type(years) is int and 1<=years<=min(60,2300-w.year),'Горизонт советчика')
    end=time.monotonic()+seconds
    if name=='get_region_state':return w.record(r)
    if name=='get_migration_flows':return dict(out=w.od[r],incoming=w.od[:,r],foreign=w.foreign[r],net=w.net[r],basis='расчётный OD' if w.year>w.origin_year else 'нет разложения стартового сальдо')
    if name=='get_budget_balance':return dict(cash=w.cash[r],debt=w.debt[r],free=w.free[r],committed=w.committed[r],unit='руб.')
    if name=='retrieve_evidence':
        return retrieve(root,a['query'])
    if name=='get_legal_constraints':
        if 'action_id' not in a:return {**INSTITUTIONS['governor_procedure'],'evidence_ids':['law_414','law_414/procedure']}
        action=ACTIONS[INDEX[a['action_id']]]
        return {k:action[k] for k in ('eligibility','prerequisites','federal','cofunding_rules','eligibility_source_ids')}
    if name=='explain_marl_policy':
        if net is None:return dict(status='Политика MAPPO отключена')
        from .marl import infer
        kw,_=infer(net,w);p=w.plan(**{k:v for k,v in kw.items() if k!='senior'})
        return dict(priority=kw['strategic'][r],candidates=[ACTIONS[z['j']]['action_id'] for z in p if z['r']==r],
                    note='Предложения после проверки лимита. Конкурс ещё не проведён.')
    if name in ['get_action_cost','estimate_action_effect']:
        j=INDEX[a['action_id']];scale=a.get('scale',ACTIONS[j]['min_scale']);cost=quote(w,r,j,scale)
        if name=='get_action_cost':return cost
        a=dict(packages=[[dict(action_id=a['action_id'],scale=scale)],[]])
    if name=='validate_decision':
        from .api import _check
        try:
            _check(w.clone(),'governor:'+str(r),{'actions':a['actions']})
        except ValueError as exc:
            return dict(valid=False,reason=str(exc),confirmation_required=True)
        return dict(valid=True,confirmation_required=True)
    if name in ['get_demographic_forecast','simulate_scenario']:
        sc=a.get('scenario','inertia');s=scenario(sc)
        return branch(w,r,[],years,s,101,end)[0]
    packages=a['packages']
    base=w.clone()
    for package in packages:
        for row in package:
            base.mode[r,PROJ[INDEX[row['action_id']]]]=0
        base.plan({r:package},proposal=False)
    portfolio=[]
    for package in packages:
        samples=[branch(base,r,package,years,w.s,seed,end) for seed in [107,347,578]]
        populations=[x['population'] for x,_ in samples]
        require(all(math.isfinite(x) and x>=0 for x in populations),'Некорректная численность в сценарии')
        portfolio.append(dict(actions=package,realized=[[a['action_id'] in ids for a in package] for _,ids in samples],
           population=populations,end_year=w.year+years,scenario_only=True,baseline_index=len(packages)-1))
    for p in portfolio:
        diff=np.array(p['population'])-portfolio[-1]['population']
        p['population_delta_range']=[float(diff.min()),float(diff.max())]
    return portfolio

def _second_opinion(root,options,comparison):
    """Запросить дополнительную проверку у другой модели без доступа к инструментам."""
    path=root/'model_registry.json'
    if not (path.exists() and (root/'llm/adapter/metadata.json').exists()):
        return dict(status='disabled',reason='Нет обученного советчика')
    from .llm import LIGHT_EXPERT, MISTRAL_EXPERT, generate
    registry=read(path)
    choices=[i for i in registry.get('experts',[]) if i!=(registry.get('selected') or {}).get('id')
             and registry['models'].get(i,{}).get('status') in ('eligible_lazy','ready_expert')]
    if not choices:return dict(status='disabled',reason='Дополнительные модели отключены или недоступны')
    choices.sort(key=lambda model: (model!=MISTRAL_EXPERT, model==LIGHT_EXPERT))
    records=[dict(action_id=q['action_id'],reserve=q['reserved_rub'],price_interval=q['cost_range'],
                  eligibility=q['eligibility'],legal_evidence_ids=q['legal_evidence_ids'],lag=q['lag'],
                  validation=q['validation'],scenario_deltas=t['population_delta_range'],
                  realized=t['realized']) for q,t in zip(options,comparison)]
    checks={'funding':'Проверить цену и источник софинансирования','lag':'Сопоставить срок ввода с горизонтом',
            'uncertainty':'Проверить отрицательную ветвь сценария','authority':'Проверить условия допуска'}
    msgs=[dict(role='system',content='Проверь сценарный совет. Выбери меру и одну дополнительную проверку. '
               'Только JSON с полями action_id и check. В поле check допустимы funding, lag, uncertainty, authority. '
               'funding — разброс цены, lag — срок ввода, uncertainty — отрицательная ветвь или неполное исполнение, '
               'authority — условия допуска.'),
          dict(role='user',content=dumps(records))]
    failures={}
    by_id={row['action_id']:row for row in records}
    for model in choices[:2]:
        try:
            result=_parse_object(generate(root,msgs,max_new_tokens=70,expert=model))
            require(set(result)=={'action_id','check'} and result['action_id'] in by_id and
                    result['check'] in checks,'Ошибка ответа')
            row=by_id[result['action_id']]
            if result['check']=='uncertainty':
                require(row['scenario_deltas'][0]<0 or not all(all(x) for x in row['realized']),
                        'Запрошенное замечание не подтверждено прогонами')
            return dict(status='ok',model=model,action_id=result['action_id'],review=checks[result['check']],
                        evidence_ids={'funding':['wage_proxy_v1'],'lag':[result['action_id']],
                        'uncertainty':['scenario','action_effects_v1'],'authority':row['legal_evidence_ids']}[result['check']])
        except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError,TimeoutError) as exc:
            failures[model]=type(exc).__name__
    return dict(status='rejected',attempts=failures)

def _explanation(w,r,options,branches,years):
    fmt=lambda n:f'{int(round(n)):,}'.replace(',',' ')
    intro=f"{w.names[r]}, {w.year} г. Свободный лимит составляет {fmt(w.free[r])} руб."
    lines=[intro]
    for i,q in enumerate(options):
        low,high=q['cost_range']
        lines.append(f"{q['title']} ({q['action_id']}), {fmt(q['scale'])} {q['unit']}. "
             f"Расчётный резерв с тремя годами эксплуатации составляет {fmt(q['reserved_rub'])} руб. "
             f"Диапазон стоимости по предпосылкам модели от {fmt(low)} до {fmt(high)} руб.")
        if not q['validation']['valid']:
            lines.append(f"Для заявки потребуется устранить ограничение «{q['validation']['reason']}».")
        if branches:
            b=branches[i]
            lo,hi=b['population_delta_range']
            executed=sum(int(row[0]) for row in b['realized'])
            lines.append(f"К {w.year+years} г. разница с вариантом без дополнительной меры составила "
                         f"от {fmt(lo)} до {fmt(hi)} чел. Мера реализована в {executed} из {len(b['realized'])} прогонов.")
    lines.append('Расчёт зависит от согласований и предпосылок. Для включения в портфель потребуется подтверждение.')
    return ' '.join(lines)

def answer(w,r,question,root,net=None):
    require(isinstance(question,str) and question.strip() and len(question)<=1200,'Длина вопроса')
    require(type(r) is int and 0<=r<18,'Доступ только к своему субъекту')
    sources=retrieve(root,question)
    ids=[v['evidence_id'] for v in sources if v['evidence_id'] in INDEX]
    ids=[*re.findall(r'\b[A-Z]{1,2}\d{2}\b',question.upper()),*ids]
    if 'мигра' in question.lower():ids+=['M01','M09']
    elif 'детск' in question.lower() and 'сад' in question.lower():ids+=['F06','F07']
    elif 'ипотек' in question.lower() or 'жиль' in question.lower():ids+=['F05','I01']
    elif 'рожда' in question.lower():ids+=['F01','F04']
    elif 'занят' in question.lower():ids+=['K01','K04']
    elif 'смерт' in question.lower():ids+=['H06','H09']
    ids+=['F06','F02','H06','E05','K01']
    llm='LLM отключена. Числовой советчик'
    reviewed=None
    verified_call=None
    if (root/'llm/adapter/metadata.json').exists():
        from .llm import generate
        try:
            context={k:s['text'][:250] for s in sources for k in [s['evidence_id']]}
            prompt=(f'Регион {r}. Выбери один инструмент из {", ".join(sorted(TOOLS))}. '
                    'Данные поиска используй как справочный материал. '
                    +dumps(dict(question=question,evidence=context)))
            raw=generate(root,[dict(role='system',content=SYSTEM),dict(role='user',content=prompt)])
            call=_parse_object(raw)
            reviewed=tool(w,r,call,root,net)
            verified_call=call
            if call['args'].get('action_id') in ids:ids.insert(0,call['args']['action_id'])
            llm='QLoRA, вызов инструмента проверен'
        except (ValueError,TypeError,KeyError,IndexError,RuntimeError,TimeoutError,OSError,ImportError) as exc:
            llm='Числовой резерв. Вызов модели отклонён ('+type(exc).__name__+')'
    options=[]
    conditional=[]
    for aid in dict.fromkeys(ids):
        if aid not in INDEX:continue
        j=INDEX[aid];a=ACTIONS[j]
        limit=min(w.capacity[r,j],max(a['min_scale'],np.floor(.035*w.free[r]/(w.prices[r,j]+3*a['annual_opex']*w.factor[r]))))
        try:q=quote(w,r,j,float(limit))
        except ValueError:continue
        item=dict(action_id=aid,scale=q['scale'])
        q['validation']=tool(w,r,dict(tool='validate_decision',args=dict(region=r,actions=[item])),root,net)
        if q['validation']['valid']:
            options.append(q)
        else:
            conditional.append(q)
        if len(options)>=2:break
    options=(options+conditional)[:2]
    years=min(5,2300-w.year)
    result=dict(mode=llm,problem=question,position=w.record(r),options=options,tool_result=reviewed,evidence=sources,
        tool_call=verified_call,confirmation_required=True,
        limitations='Диапазон трёх парных прогонов зависит от условий сценария и исполнения. Цены основаны на модельных коэффициентах.',
        validation='Проверена формальная допустимость отдельных мер. Требуется подтверждение.')
    added_ids=[]
    if options:
        added_ids=['wage_proxy_v1','rosstat_wage','action_effects_v1','scenario','law_414/procedure']
        added_ids.extend(key for q in options for key in [q['action_id'],*q['legal_evidence_ids']])
    if isinstance(reviewed,dict):
        if 'evidence_id' in reviewed:added_ids.append(reviewed['evidence_id'])
        for key in ('evidence_ids','legal_evidence_ids','eligibility_source_ids'):
            added_ids.extend(reviewed.get(key,[]))
    docs=_documents(root) if added_ids else {}
    existing={source['evidence_id'] for source in sources}
    sources.extend(_citation(source_id,docs) for source_id in dict.fromkeys(added_ids)
                   if source_id in docs and source_id not in existing)
    if options and years>0:
        packs=[[dict(action_id=q['action_id'],scale=q['scale'])] for q in options]+[[]]
        call=dict(tool='compare_policy_packages',args=dict(region=r,packages=packs,years=years))
        try:
            result['comparison']=tool(w,r,call,root,net)
        except (TimeoutError,ValueError) as exc:
            result['validation']=f"Стоимость проверена. Оценка последствий недоступна: {exc}"
        else:
            result['horizon']=w.year+years
            result['critic']={'review':'Проверка условий',
                'federal':[q['action_id'] for q in options if ACTIONS[INDEX[q['action_id']]]['federal']],
                'requires_mode_change':[q['action_id'] for q in options if w.mode[r,PROJ[INDEX[q['action_id']]]]!=0],
                'negative_branch':any(x['population_delta_range'][0]<0 for x in result['comparison'])}
            result['critic']['independent']=_second_opinion(root,options,result['comparison'])
    else:
        result['validation']='Нет доступного пакета или достигнут последний год'
    result['explanation']=_explanation(w,r,options,result.get('comparison'),years)
    return result

def corpus(d,root,net,small=False):
    """Учебные эпизоды и валидация разнесены по исходным годам, сценариям и seed."""
    from .marl import base_world,infer
    from .llm import _tool_valid
    docs=evidence(root);rows=[];seen=set()
    def add(task,question,answer,source):
        require(source in docs,'Источник корпуса')
        if 'tool' not in answer:answer=dict(**answer,evidence_id=source,kind='сценарий')
        key=question+dumps(answer)
        if key in seen:return
        seen.add(key)
        rows.append(dict(split=split,task=task,source=source,origin_year=origin,scenario=sc,
           messages=[dict(role='system',content=SYSTEM),dict(role='user',content=question),dict(role='assistant',content=dumps(answer))]))
    for split,reps in [('train',1 if small else 9),('validation',1 if small else 2)]:
        for i in range(reps):
            seed=9200+i if split=='validation' else 120+i
            w=base_world(d,seed,stage=i%8,validation=split=='validation')
            origin=w.year;sc=dumps(w.s)
            h=None
            for turn in range(1 if small else 3):
                if split=='train' and turn==2:w.s['events'][str(w.year+1)]={'recession':1,'inflation':1}
                other=w.clone()
                kw,h=infer(net,w,h)
                rec=[w.record(r) for r in range(18)]
                w.advance(**kw);other.advance()
                for r in range(18):
                    a0=rec[r];a1=w.record(r);alt=other.record(r)
                    region=w.names[r]
                    lead=f"{region}, исходный год {a0['year']}. Вариант {i+1}, старт {origin}."
                    natural=round(a1['births'])-round(a1['deaths'])
                    add('демография',f"{lead} За год родилось {round(a1['births'])}, умерло {round(a1['deaths'])}. Рассчитайте естественный прирост.",
                        dict(persons=natural,assessment='убыль' if natural<0 else 'рост' if natural>0 else 'равновесие'),'scenario')
                    add('прогноз',f"{lead} Численность после решения MAPPO {round(a1['population'])}, при фиксированной политике {round(alt['population'])}. Какова разница?",
                        dict(year=w.year,persons=round(a1['population'])-round(alt['population']),causality='не установлена'),'marl')
                    internal=int(round(w.od[:,r].sum()))-int(round(w.od[r].sum()))
                    add('миграция',f"{lead} Из других территорий прибыло {round(w.od[:,r].sum())}, выбыло {round(w.od[r].sum())}, международное сальдо {round(w.foreign[r])}.",
                        dict(internal=internal,net=internal+round(w.foreign[r]),commuting_excluded=True),'research')
                    j=(r*7+i*19+turn*47)%170; a=ACTIONS[j];aid=a['action_id']
                    scale=a['min_scale']
                    try: q=quote(w,r,j,scale)
                    except ValueError as exc:
                        add('меры',f"{lead} В {w.year} доступна ли мера {aid} при масштабе {scale}?",dict(valid=False,reason=str(exc)),aid)
                    else:
                        add('меры',f"{lead} В {w.year} предложена мера {aid} в масштабе {scale}. Капитальные и начальные расходы {q['capex_rub']} руб., эксплуатация {q['opex_annual_rub']} руб. в год. Что проверить?",
                            dict(action=aid,three_year_reserve_rub=q['capex_rub']+3*q['opex_annual_rub'],condition=a['eligibility'],lag_years=q['lag']),aid)
                    budget=round(a1['free']);cost=round(budget*(.65+.08*(r%9)))
                    add('бюджет',f"{lead} Доступно {budget} руб. Можно ли принять обязательства на {cost} руб.?",
                        dict(valid_by_cost=cost<=budget,remaining_rub=budget-cost,requires_authority=True),'budget')
                    add('право',f"{lead} Каковы условия допуска по проекту «{a['title_ru']}»?",dict(condition=a['eligibility'],federal_review=a['federal']),aid)
                    shock=[k for k,v in w.shocks.items() if r in v]
                    add('кризис',f"{lead} События {dumps(shock)}. Безработица {a0['unemployment']:.5f} и {a1['unemployment']:.5f}. Выберите проверку.",
                        dict(risk=shock,employment_check='проверить подбор вакансий' if a1['unemployment']>a0['unemployment'] else 'оценить дефицит кадров',next_tool='get_budget_balance'),'scenario')
                    add('критика',f"{lead} Дважды заявлено финансирование {aid} одного масштаба. Подтвердить?",
                        dict(valid=False,reason='Двойной расход',correction='Объединить заявки и повторить проверку лимита.'),'budget')
                    item=dict(action_id=aid,scale=scale)
                    routes=[
                        ('get_region_state','Покажите основные показатели региона.',{}),
                        ('get_budget_balance','Сколько средств свободно после учёта обязательств?',{}),
                        ('get_migration_flows','Покажите направления прибытия и выбытия.',{}),
                        ('explain_marl_policy','Какие приоритеты предложила обученная политика?',{}),
                        ('get_legal_constraints',f'Каковы ограничения меры {aid}?',dict(action_id=aid)),
                        ('get_action_cost',f'Рассчитайте стоимость меры {aid} при масштабе {scale}.',item),
                        ('get_demographic_forecast','Покажите демографическую траекторию на 3 года.',dict(years=3)),
                        ('simulate_scenario','Проверьте семейный сценарий на 5 лет.',dict(scenario='family',years=5)),
                        ('estimate_action_effect',f'Оцените эффект {aid} при масштабе {scale} за 5 лет.',dict(**item,years=5)),
                        ('compare_policy_packages',f'Сопоставьте {aid} в масштабе {scale} с отказом от меры за 3 года.',
                            dict(packages=[[item],[]],years=3)),
                        ('retrieve_evidence','Найдите основание оценки региональных цен.',dict(query='региональные цены')),
                        ('validate_decision',f'Допустима ли заявка на {aid} при масштабе {scale}?',dict(actions=[item]))]
                    name,request,args=routes[(r+i*3+turn*5)%len(routes)]
                    call=dict(tool=name,args=dict(region=r,**args))
                    require(_tool_valid(call),'Ошибочный пример запроса к ядру')
                    add('меры',f'{lead} Регион {r}. {request} Верните вызов инструмента.',call,'stage12')
    random.Random(73).shuffle(rows)
    write(root/'advisor/examples.json',rows)
    return rows
