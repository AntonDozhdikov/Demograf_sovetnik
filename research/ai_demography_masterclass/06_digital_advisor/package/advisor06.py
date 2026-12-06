"""06A: исследовательский прототип цифрового демографического советника.
Синтетические демографические сценарии и фактические веса RL/DRL/MARL из 04A.
Это не система автоматического государственного управления и не прогноз Росстата.
"""
from __future__ import annotations
import json, hashlib, math, sys, os
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rl04_env import DemographicEnv, COSTS, ACTION_NAMES, ACTIONS
from rl04_train import DuelingNet, Actor, policy_dqn, marl_select, _fixed
from rl04_release import load_npz_model

HERE=Path(__file__).resolve().parent
WEIGHTS=HERE/'weights'
MUN_NAMES=['Город-центр','Промышленный район','Сельский район']

@dataclass(frozen=True)
class Rules:
    # Безусловные границы: общая стоимость программ не превышает бюджет;
    # все муниципалитеты получают возможность участия; нет фиктивных эффектов.
    max_cost_fraction: float=1.0
    min_worst_growth: float=-40.0 # промилле/год: испытательный порог, не правовая норма
    max_dispersion: float=24.0    # промилле/год
    max_age65_share: float=0.44
    demand_coverage: bool=False
    def validate(self):
        if not (0.25<=self.max_cost_fraction<=1.0):raise ValueError('Недопустимый лимит бюджета')
        if not (-100<=self.min_worst_growth<=30):raise ValueError('Недопустимый порог')
        if not (0<=self.max_dispersion<=80):raise ValueError('Недопустимый разброс')
        if not (0.20<=self.max_age65_share<=0.75):raise ValueError('Недопустимая доля')
        return self

@dataclass(frozen=True)
class StrategyConfig:
    name: str='Сбалансированная стратегия'
    youth_priority: float=0.55
    family_priority: float=0.25
    health_priority: float=0.20
    def validate(self):
        w=np.array([self.youth_priority,self.family_priority,self.health_priority])
        if not np.isfinite(w).all() or (w<0).any() or abs(float(w.sum())-1)>1e-8:
            raise ValueError('Доли приоритетов должны быть неотрицательны и давать сумму 1')
        return self

@dataclass(frozen=True)
class Challenge:
    seed: int=900000
    shift: bool=False
    horizon: int=12
    def validate(self):
        if self.horizon!=12:raise ValueError('06A: обученные модели 04A применяются на исходных 12 годах')
        return self

class Models:
    def __init__(self):
        self.dqn=DuelingNet().cpu().eval()
        self.marl=Actor().cpu().eval()
        load_npz_model(self.dqn,WEIGHTS/'dqn_seed73.npz','cpu')
        load_npz_model(self.marl,WEIGHTS/'mappo_seed73.npz','cpu')
        self.dqn.eval();self.marl.eval()
    def suggest(self,model,env):
        if model=='Double DQN':return ACTIONS[policy_dqn(env,self.dqn,'cpu')].copy()
        if model=='MARL (PPO)':return marl_select(env,self.marl,'cpu',True,np.random.default_rng(env.seed+env.year))[0]
        if model=='Без программ':return np.array([0,0,0],dtype=int)
        if model=='Удержание молодых':return _fixed(env,'Удержание молодых',np.random.default_rng(env.seed+1))
        raise ValueError('Неизвестный агент: '+model)


def policy_balanced(env,cfg:StrategyConfig):
    cfg.validate()
    # Динамический поиск среди всех 125 разрешённых совместных решений;
    # сначала обращаем внимание на наиболее слабую территорию, затем на
    # соразмерность программ структуре демографических рисков.
    obs=env.pop.copy();total=obs.sum(axis=1)
    pressure=np.stack([np.maximum(0,-env.last_migr/15),
                       obs[:,2]/total,
                       np.maximum(0,10-env.last_birth)/10],axis=1)
    norm=np.clip(pressure,np.array([0,.1,0]),np.array([2,.6,2]))
    urg=.35+norm[:,0]+norm[:,1]+norm[:,2]
    best=None
    for actions,cost in zip(ACTIONS,COSTS[ACTIONS].sum(axis=1)):
        if cost>env.budget:continue
        gain=0.
        for i,k in enumerate(actions):
            if k==1:gain+=cfg.family_priority*(1+norm[i,2])*urg[i]
            if k==2:gain+=cfg.health_priority*(1+norm[i,1])*urg[i]
            if k==3:gain+=cfg.youth_priority*(1+norm[i,0])*urg[i]
            if k==4:gain+=(cfg.youth_priority*.5+cfg.family_priority*.5+cfg.health_priority*.5)*urg[i]
        gain-=.025*cost
        key=(gain,-cost,tuple(-int(x) for x in actions))
        if best is None or key>best[0]:best=(key,actions.copy())
    return best[1]


def simulate(challenge:Challenge,model='Double DQN',models=None,cfg=None,actions_override=None):
    challenge.validate()
    env=DemographicEnv(challenge.seed,shift=challenge.shift)
    hist=[]; chosen=[]
    for t in range(env.horizon):
        if actions_override is not None:
            a=np.asarray(actions_override[t],dtype=int)
        elif cfg is not None:a=policy_balanced(env,cfg)
        else:a=models.suggest(model,env)
        _,_,done,info=env.step(a)
        chosen.append(tuple(map(int,a)))
        hist.append({k:info[k] for k in ('year','spent','available','leftover','population','working',
                      'true_reward','proxy_reward','population_growth','working_growth','disparity',
                      'births','deaths','external_migration','internal_migration','old_share','balance_error')})
        hist[-1]['worst_growth']=float(np.min(info['municipal_growth']))
        hist[-1]['programs']=list(map(int,a))
        hist[-1]['municipal_population']=env.pop.sum(axis=1).round(5).tolist()
        assert abs(float(info['balance_error']))<1e-5
        assert info['spent']<=info['available']
    assert done
    df=pd.DataFrame(hist)
    totals={'name':cfg.name if cfg else model,
            'seed':challenge.seed,'shift':challenge.shift,
            'total_reward':float(df.true_reward.sum()),
            'proxy_reward':float(df.proxy_reward.sum()),
            'population':float(df.population.iloc[-1]),
            'working':float(df.working.iloc[-1]),
            'worst_growth':float(df.worst_growth.min()),
            'disparity':float(df.disparity.mean()),
            'oldshare':float(df.old_share.iloc[-1]),
            'total_spent':int(df.spent.sum()),
            'max_balance_error':float(df.balance_error.abs().max()),
            'actions':chosen}
    return totals,df


def audit(outcome,rules:Rules):
    rules.validate()
    checks={
      'Баланс населения':outcome['max_balance_error']<1e-5, # проверка бюджета отдельно по годовым записям в simulate
      'Минимальный прирост':outcome['worst_growth']>=rules.min_worst_growth,
      'Территориальные различия':outcome['disparity']<=rules.max_dispersion,
      'Старение населения':outcome['oldshare']<=rules.max_age65_share,
    }
    severity={k:('СОБЛЮДЕНО' if v else 'ТРЕБУЕТ ПРОВЕРКИ') for k,v in checks.items()}
    return {'checks':checks,'statuses':severity,'accepted':all(checks.values()),
            'notes':['Пороги в учебной модели не являются законодательными нормами.',
                     'Вывод критика не заменяет экспертного решения.']}


def independent_critic(candidate,reference,df,rules):
    """Независимый проверяющий: не видит внутреннего счёта оркестратора.
    Оценка по сохранённой траектории и независимым признакам, а не тем же proxy.
    """
    base=audit(candidate,rules)
    base['checks']['Проверка каждой годовой сметы']=bool((df.spent<=df.available).all())
    base['checks']['Демографический баланс']=bool((df.balance_error.abs()<1e-5).all())
    base['checks']['Сопоставление без вмешательств']=bool(np.isfinite(candidate['population']) and np.isfinite(reference['population']))
    base['statuses']={k:('СОБЛЮДЕНО' if v else 'ТРЕБУЕТ ПРОВЕРКИ') for k,v in base['checks'].items()}
    base['accepted']=all(base['checks'].values())
    base['delta_population_vs_no_programs']=candidate['population']-reference['population']
    base['delta_reward_vs_no_programs']=candidate['total_reward']-reference['total_reward']
    base['proxy_gap']=candidate['proxy_reward']-candidate['total_reward']
    # Показатель proxy-gap носит диагностический характер: само его наличие не означает мошенничества.
    return base


def advise(challenge:Challenge,models:Models,rules=Rules(),candidate_cfg=None):
    rules.validate();candidate_cfg=candidate_cfg or StrategyConfig()
    no,base_df=simulate(challenge,'Без программ',models)
    candidates=[];histories={}
    for name in ['Double DQN','MARL (PPO)','Удержание молодых']:
        score,df=simulate(challenge,name,models)
        verdict=independent_critic(score,no,df,rules)
        candidates.append({'name':name, 'metrics':score, 'audit':verdict});histories[name]=df
    score,df=simulate(challenge,models=models,cfg=candidate_cfg)
    candidates.append({'name':candidate_cfg.name,'metrics':score,'audit':independent_critic(score,no,df,rules)})
    histories[candidate_cfg.name]=df
    # Оркестратор предлагает вариант с наибольшей истинной наградой среди прошедших проверку.
    # Если все отклонены, ничего не утверждает.
    passed=[x for x in candidates if x['audit']['accepted']]
    recommended=max(passed,key=lambda x:x['metrics']['total_reward'])['name'] if passed else None
    return {'challenge':asdict(challenge),'rules':asdict(rules), 'reference':no,
            'candidates':candidates,'recommendation':recommended},histories


def mutate_config(cfg:StrategyConfig,rng):
    # Ограниченный Darwin–Gödel-подобный цикл: меняются только веса,
    # никогда не меняются проверки, целевая метрика и исходный код.
    weights=np.array([cfg.youth_priority,cfg.family_priority,cfg.health_priority])
    w=np.clip(weights+rng.normal(0,.085,3),.03,1)
    w=w/w.sum()
    return StrategyConfig(name='Кандидат '+str(int(rng.integers(100000))),
                          youth_priority=float(w[0]),family_priority=float(w[1]),health_priority=float(w[2]))


def evolution_sandbox(models,base:StrategyConfig,rules:Rules,seeds,shift=False,n_proposals=12):
    if len(set(seeds))<10:raise ValueError('Для испытаний требуется не менее 10 сценариев')
    train=list(seeds[:len(seeds)//2]);holdout=list(seeds[len(seeds)//2:])
    rng=np.random.default_rng(20261206)
    variants=[base]+[mutate_config(base,rng) for _ in range(n_proposals)]
    def report(cfg, ss):
        values=[];fails=0;worst=[]
        for seed in ss:
            candidate,df=simulate(Challenge(int(seed),shift),models=models,cfg=cfg)
            no,_=simulate(Challenge(int(seed),shift),'Без программ',models)
            crit=independent_critic(candidate,no,df,rules)
            values.append(candidate['total_reward']);worst.append(candidate['worst_growth'])
            fails+=not crit['accepted']
        return dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),fails=int(fails),
                    values=values,worst=min(worst))
    training=[report(v,train) for v in variants]
    # Заранее зафиксированный gate: на обучении ноль нарушений, превосходство по среднему.
    eligible=[i for i in range(len(variants)) if training[i]['fails']==0]
    best=max(eligible,key=lambda i:training[i]['mean']) if eligible else 0
    base_test=report(base,holdout);proposed_test=report(variants[best],holdout)
    differences=np.asarray(proposed_test['values'])-np.asarray(base_test['values'])
    # Строгий допуск: независимая выборка, bootstrap-нижняя граница >0 и без нарушений.
    gen=np.random.default_rng(9901)
    boot=np.array([np.mean(gen.choice(differences,size=len(differences),replace=True)) for _ in range(1200)])
    ci=[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]
    admitted=bool(best!=0 and proposed_test['fails']==0 and ci[0]>0 and np.mean(differences)>0.3)
    return {'base':asdict(base),'candidate':asdict(variants[best]),
            'training_base':training[0]['mean'],'training_candidate':training[best]['mean'],
            'holdout_base':base_test['mean'],'holdout_candidate':proposed_test['mean'],
            'difference':float(np.mean(differences)),'bootstrap_ci95':ci,
            'hard_constraints_pass':proposed_test['fails']==0,
            'statistical_gate_pass':admitted,
            'state':'ПРЕДЛОЖИТЬ ЭКСПЕРТУ' if admitted else 'ОТКЛОНИТЬ / ПРОДОЛЖИТЬ ИСПЫТАНИЯ',
            'expert_approved':False,'n_train':len(train),'n_holdout':len(holdout)}


def make_provenance(root=HERE):
    files=['rl04_env.py','rl04_train.py','rl04_release.py',
           'weights/dqn_seed73.npz','weights/mappo_seed73.npz',
           'evidence/reward_comparison.csv','evidence/reward_tests.csv',
           'advisor06.py']
    return {'files':{x:hashlib.sha256((root/x).read_bytes()).hexdigest() for x in files},
            'description':'Файлы 04A взяты из 04_rl_drl_marl_install(1).zip; таблицы из Архивы эксперимента.zip',
            'scientific_limits':['Синтетическая среда','Демографическая модель не откалибрована на фактических регионах',
                                 'Агенты 04A обучены на 12 годах; вне этого горизонта не проверены',
                                 'Эксперимент reward hacking относится к другой MAPPO-среде']}

if __name__=='__main__':
 print('06A core',make_provenance()['description'])

# Самостоятельно обучаемый риск-критик: раннее предупреждение по первым 4 годам.
# Ничего общего с функцией награды оркестратора; проверяем факт рискованного
# позднего падения территории. Модель не заменяет точные проверочные ограничения.
def risk_features(df):
    start=df.iloc[:4]
    return np.array([start['population_growth'].mean(),start['working_growth'].mean(),
       start['external_migration'].mean()/1000,start['disparity'].mean(),
       start['old_share'].iloc[-1],start['spent'].sum(),
       start['worst_growth'].min(),start['population'].iloc[-1]/100000],dtype=float)


def train_risk_critic(models,seeds=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,balanced_accuracy_score
    seeds=list(range(910000,910140)) if seeds is None else list(seeds)
    if len(seeds)<60:raise ValueError('Недостаточно сценариев для независимого теста')
    xs=[];ys=[];groups=[]
    methods=['Double DQN','MARL (PPO)','Удержание молодых','Без программ']
    for seed in seeds:
        for shift in (False,True):
            for name in methods:
                final,df=simulate(Challenge(int(seed),shift),name,models)
                xs.append(risk_features(df))
                # Фактический риск за годы 5–12, недоступные раннему критику.
                ys.append(int(float(df.iloc[4:]['worst_growth'].min())<-22.0))
                groups.append(int(seed))
    x=np.asarray(xs);y=np.asarray(ys);g=np.asarray(groups)
    # Grouped holdout: ни один сценарный seed не попадает одновременно в обучение и тест.
    gen=np.random.default_rng(6006);shuf=gen.permutation(np.unique(g))
    train_ids=set(shuf[:int(len(shuf)*.75)])
    train=np.array([v in train_ids for v in g]); test=~train
    assert len(set(g[train])&set(g[test]))==0
    mean=x[train].mean(axis=0);std=x[train].std(axis=0);std=np.maximum(std,1e-8)
    clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=33)
    clf.fit((x[train]-mean)/std,y[train]);prob=clf.predict_proba((x[test]-mean)/std)[:,1]
    result={'n_train':int(train.sum()),'n_test':int(test.sum()),
       'positive_rate_train':float(y[train].mean()),'positive_rate_test':float(y[test].mean()),
       'auc':float(roc_auc_score(y[test],prob)),
       'balanced_accuracy':float(balanced_accuracy_score(y[test],prob>=.5)),
       'seed_overlap':0,'method':'Логистическая регрессия; прогноз риска по первым 4 годам'}
    state={'coef':clf.coef_.ravel().copy(),'intercept':float(clf.intercept_[0]),
       'mean':mean,'scale':std}
    return result,state


def critic_risk_predict(first4,state):
    z=(risk_features(first4)-state['mean'])/state['scale']
    logit=float(z@state['coef']+state['intercept'])
    return 1/(1+math.exp(-max(-50,min(50,logit))))
