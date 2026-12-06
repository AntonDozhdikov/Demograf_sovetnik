
"""Independent evaluation and reproducible export for 04B. Never reads arbitrary pickle."""
from __future__ import annotations
import os, json, zipfile, hashlib, io, time, itertools, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rl04_env import DemographicEnv, COSTS,ACTION_NAMES,ACTIONS,MUN_NAMES,AGE_NAMES, reward_diagnostic
from rl04_train import (DuelingNet,Actor,Critic,policy_dqn,policy_q,marl_select,_fixed,eval_policy,PROFILES)

REPO='AntonDozhdikov/Demograf_sovetnik'
SEGMENT='research/ai_demography_masterclass/04_rl_drl_marl/v2'

def sha_bytes(b):return hashlib.sha256(b).hexdigest()

def save_npz_model(model,path):
    arr={k:v.detach().cpu().contiguous().numpy() for k,v in model.state_dict().items()}
    np.savez_compressed(path,**arr)
    return path

def load_npz_model(model,path,device='cpu'):
    with np.load(path,allow_pickle=False) as z:
        needed=set(model.state_dict())
        if set(z.files)!=needed:raise ValueError('MODEL_TENSOR_NAMES_MISMATCH')
        tensors={name:torch.from_numpy(z[name].copy()) for name in z.files}
    model.load_state_dict(tensors,strict=True)
    model.to(device).eval()
    return model

def save_q(Q,path):
    keys=np.array(list(Q.keys()),dtype=np.int16).reshape((-1,5))
    vals=np.stack(list(Q.values())).astype(np.float32) if Q else np.zeros((0,125),np.float32)
    np.savez_compressed(path,states=keys,values=vals)

def load_q(path):
    with np.load(path,allow_pickle=False) as z:
        keys=z['states'];vals=z['values']
        if keys.ndim!=2 or keys.shape[1]!=5 or vals.shape!=(len(keys),125):raise ValueError('Q_TABLE_INVALID')
        return {tuple(int(v) for v in state):score.copy() for state,score in zip(keys,vals)}


def ci_bootstrap(values,seed=919,n_boot=1000):
    x=np.asarray(values,dtype=np.float64)
    if len(x)<2:return (float(x.mean()),float(x.mean()))
    rng=np.random.default_rng(seed)
    boot=x[rng.integers(0,len(x),size=(n_boot,len(x)))].mean(axis=1)
    return tuple(map(float,np.percentile(boot,[2.5,97.5])))

def compare_policies(policies,normal_seeds,stress_seeds):
    raw=[];trajectories=[];summary=[]
    for label,policy in policies.items():
        for shift,seeds in [(False,normal_seeds),(True,stress_seeds)]:
            rows,traj=eval_policy(policy,seeds,shift=shift,save_trajectories=True)
            for r in rows:r.update(policy=label,scenario='Усиленный миграционный шок' if shift else 'Базовый сценарий')
            for x in traj:x['policy']=label
            raw.extend(rows);trajectories.extend(traj)
            for field in ('true_return','ending_population','ending_working','family_share','total_spent','unused_budget','mean_disparity','proxy_return'):
                x=[row[field] for row in rows]
                lo,hi=ci_bootstrap(x,seed=919+len(label)+len(field)+(1 if shift else 0))
                summary.append({'policy':label,'scenario':rows[0]['scenario'],'metric':field,
                                'mean':float(np.mean(x)),'ci95_low':lo,'ci95_high':hi,'n_scenarios':len(rows)})
    frame=pd.DataFrame(raw);sumdf=pd.DataFrame(summary);trajdf=pd.DataFrame(trajectories)
    if frame['overspending'].sum():raise RuntimeError('BUDGET_OVERSPEND_IN_EVALUATION')
    if not np.isfinite(frame.select_dtypes(include=np.number).to_numpy()).all():
        raise RuntimeError('NONFINITE_EVALUATION')
    return frame,sumdf,trajdf


def render_figures(directory,raw,summary,trajectories,history):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    files=[];directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    use=summary[(summary.scenario=='Базовый сценарий')&(summary.metric=='true_return')].sort_values('mean')
    fig,ax=plt.subplots(figsize=(11,6));names=use.policy.tolist();values=use['mean'].to_numpy()
    errors=np.stack([values-use['ci95_low'].to_numpy(),use['ci95_high'].to_numpy()-values])
    ax.barh(names,values,xerr=errors,capsize=3)
    ax.set_xlabel('Суммарная истинная награда за 12 лет (условные единицы)')
    ax.set_title('RL, DRL и MARL: независимые тестовые сценарии')
    ax.axvline(0,color='#666',lw=.8);ax.grid(axis='x',alpha=.2)
    fig.tight_layout();f=directory/'comparison.png';fig.savefig(f,dpi=160);files.append(f);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,5.5))
    for name in ['Без программ','Удержание молодых','Double DQN','MARL (PPO)']:
        z=trajectories[(trajectories.policy==name)&(~trajectories['shift'])]
        if len(z):ax.plot(z.groupby('year').population.mean().index,z.groupby('year').population.mean().values,label=name,linewidth=2)
    ax.set(title='Динамика населения: одинаковые сценарии для всех стратегий',xlabel='Год моделирования',ylabel='Численность населения, человек')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x):,}'.replace(',',' ')))
    ax.grid(alpha=.22);ax.legend(fontsize=9);fig.tight_layout()
    f=directory/'population.png';fig.savefig(f,dpi=160);files.append(f);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,5.2))
    for name,part in history.groupby('algorithm'):
        use=part[part['validation_true_reward'].notna()].sort_values('progress')
        if len(use):
            normalized=use.progress/use.progress.max()
            ax.plot(normalized,use.validation_true_reward,label=name,linewidth=1.5)
    ax.set(title='Отбор моделей по валидационной выборке',xlabel='Доля выполненного обучения',ylabel='Истинная награда на валидации')
    ax.grid(alpha=.22);ax.legend(fontsize=8);fig.tight_layout()
    f=directory/'validation.png';fig.savefig(f,dpi=160);files.append(f);plt.close(fig)
    subset=summary[(summary.scenario=='Базовый сценарий') & (summary.metric.isin(['true_return','proxy_return']))]
    wide=subset.pivot(index='policy',columns='metric',values='mean')
    names=[n for n in ('Без программ','MARL (PPO)','MARL (искажённая награда)') if n in wide.index]
    if names:
        fig,ax=plt.subplots(figsize=(10,5.2))
        idx=np.arange(len(names));width=.35
        ax.bar(idx-width/2,wide.loc[names,'true_return'],width,label='Действительная награда')
        ax.bar(idx+width/2,wide.loc[names,'proxy_return'],width,label='Искажённый оценочный показатель')
        ax.set_xticks(idx, names);ax.set(title='Reward hacking: расхождение оценки и действительного результата',ylabel='Суммарная награда, условные единицы')
        ax.legend();ax.grid(axis='y',alpha=.22);fig.tight_layout()
        f=directory/'reward_hacking.png';fig.savefig(f,dpi=160);files.append(f);plt.close(fig)
    return files


def audit_environment(n=80):
    # Multiple scenarios, all 125 combinations, hard budgets and shift scenarios.
    checked=0;bad=0;varying_cost=set();change_effects=[]
    for seed in range(n):
        for shift in (False,True):
            e=DemographicEnv(seed,shift=shift)
            mask=e.feasible_joint()
            assert bool(mask[0]) and np.any(~mask) and np.any(mask)
            for idx in np.flatnonzero(mask):
                clone=DemographicEnv(seed,shift=shift)
                _,_,_,info=clone.step(ACTIONS[idx])
                checked+=1
                varying_cost.add(int(info['spent']))
                if abs(info['balance_error'])>1e-6:bad+=1
                if info['spent']>info['available']:bad+=1
                if abs(info['internal_migration'])>1e-7:bad+=1
            plain=DemographicEnv(seed,shift=shift)
            active=DemographicEnv(seed,shift=shift)
            for t in range(plain.horizon):
                plain.step([0,0,0]);selected=ACTIONS[np.flatnonzero(active.feasible_joint())[-1]]
                active.step(selected)
            change_effects.append(abs(active.pop.sum()-plain.pop.sum()))
    assert checked>100 and bad==0
    assert len(varying_cost)>=3
    assert max(change_effects)>3.0,'INTERVENTIONS_HAVE_NO_MEASURABLE_EFFECT'
    return {'scenarios_checked':2*n,'feasible_action_transitions_checked':checked,
            'budget_cost_options':sorted(varying_cost),'balance_violations':bad,
            'interventions_change_population':max(change_effects)>3.0,
            'max_absolute_policy_population_difference':float(max(change_effects))}


def make_bundle(source_dir,files,archive,metadata):
    source_dir=Path(source_dir);archive=Path(archive)
    entries={}
    for path in sorted(set(files)):
        p=source_dir/path
        if not p.is_file():raise FileNotFoundError(p)
        content=p.read_bytes()
        entries[path]={'bytes':len(content),'sha256':sha_bytes(content)}
    manifest={'schema':'demography-rl-v2','version':'1.1','repository':REPO,'segment':SEGMENT,
              'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'source':'synthetic_reproducible_demography','simulation_is_not_empirical':True,
              'files':entries,**metadata}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7,allowZip64=True) as z:
        for path in sorted(entries):z.write(source_dir/path,arcname=path)
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
    verify_bundle(archive)
    return manifest

def verify_bundle(archive):
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        if manifest['schema']!='demography-rl-v2' or manifest['segment']!=SEGMENT:
            raise ValueError('INCOMPATIBLE_BUNDLE')
        expected=set(manifest['files'])|{'manifest.json'}
        if len(z.namelist())!=len(expected) or set(z.namelist())!=expected:raise ValueError('BUNDLE_FILE_LIST_MISMATCH')
        for path,record in manifest['files'].items():
            data=z.read(path)
            if len(data)!=record['bytes'] or sha_bytes(data)!=record['sha256']:
                raise ValueError('BUNDLE_SHA256_FAILED:'+path)
        return manifest

