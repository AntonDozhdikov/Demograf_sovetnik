
"""RL, Double Dueling DQN и PPO с централизованным критиком и общим актором.
Совместим с CPU/T4/L4, без gym/rl-фреймворков и без небезопасного pickle.
"""
from __future__ import annotations
import math,time,copy,random,collections
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rl04_env import (DemographicEnv,ACTIONS,ACTION_NAMES,COSTS,N_ACTIONS,
                      ACTION_COSTS,joint_mask,action_index,safe_joint)

OBS_DIM=42
LOCAL_DIM=17

PROFILES={
 'SMOKE': {'q_episodes':45,'dqn_steps':480,'ppo_updates':3,'ppo_episodes':4,'ppo_epochs':2,
           'dqn_batch':32,'dqn_start':64,'dqn_interval':3,'eval_interval':2,'eval_n':5,'test_n':12,'shift_n':8,'train_seeds':[73]},
 'T4': {'q_episodes':6000,'dqn_steps':65000,'ppo_updates':420,'ppo_episodes':40,'ppo_epochs':4,
        'dqn_batch':128,'dqn_start':1200,'dqn_interval':4,'eval_interval':35,'eval_n':24,'test_n':80,'shift_n':48,'train_seeds':[73,157]},
 'L4': {'q_episodes':7800,'dqn_steps':85000,'ppo_updates':420,'ppo_episodes':40,'ppo_epochs':4,
        'dqn_batch':128,'dqn_start':1600,'dqn_interval':4,'eval_interval':35,'eval_n':32,'test_n':100,'shift_n':60,'train_seeds':[73,157,251]},
}

class DuelingNet(nn.Module):
 def __init__(self):
    super().__init__();self.body=nn.Sequential(nn.Linear(OBS_DIM,128),nn.LayerNorm(128),nn.ReLU(),
                                                nn.Linear(128,128),nn.ReLU())
    self.value=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
    self.adv=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,N_ACTIONS))
 def forward(self,x):
    h=self.body(x);a=self.adv(h)
    return self.value(h)+(a-a.mean(dim=-1,keepdim=True))

class Actor(nn.Module):
 def __init__(self):
    super().__init__();self.layers=nn.Sequential(nn.Linear(LOCAL_DIM,128),nn.Tanh(),
                    nn.Linear(128,96),nn.Tanh(),nn.Linear(96,len(COSTS)))
 def forward(self,x):return self.layers(x)

class Critic(nn.Module):
 def __init__(self):
    super().__init__();self.layers=nn.Sequential(nn.Linear(OBS_DIM,128),nn.Tanh(),
                    nn.Linear(128,96),nn.Tanh(),nn.Linear(96,1))
 def forward(self,x):return self.layers(x).squeeze(-1)

def fix_seed(s):
 random.seed(int(s));np.random.seed(int(s)%2**32);torch.manual_seed(int(s))
 if torch.cuda.is_available():torch.cuda.manual_seed_all(int(s))

def state_bucket(env):
    # Finite abstraction: remaining budget, temporal phase, migration pressure,
    # population decline and oldest-age share (5 dimensions).
    m=float(np.mean(env.last_migr));t=float(env.pop[:,2].sum()/env.pop.sum())
    delta=float((env.pop.sum()/env.initial_total-1)*100)
    return (int(min(8,env.budget)),min(3,env.year//3),int(np.clip(np.floor((m+13)/4),0,4)),
            int(np.clip(np.floor((delta+18)/6),0,4)),int(np.clip(np.floor((t-.18)*25),0,4)))

def _get(q,key):
    if key not in q:q[key]=np.zeros(N_ACTIONS,dtype=np.float32)
    return q[key]

def policy_q(env,q):
    qs=_get(q,state_bucket(env));feas=env.feasible_joint()
    return int(np.argmax(np.where(feas,qs,-1e20)))

def policy_dqn(env,net,device):
    with torch.inference_mode():
        x=torch.tensor(env.observe(),dtype=torch.float32,device=device).unsqueeze(0)
        q=net(x).squeeze(0).cpu().numpy()
    return int(np.argmax(np.where(env.feasible_joint(),q,-1e20)))

def _fixed(env,name,rng):
    if name=='Без программ':return np.array([0,0,0],dtype=int)
    feas=np.flatnonzero(env.feasible_joint())
    if name=='Случайная':return ACTIONS[int(rng.choice(feas))].copy()
    if name=='Семьи':candidate=1
    elif name=='Здоровье':candidate=2
    elif name=='Удержание молодых':candidate=3
    elif name=='Комплексная программа':candidate=4
    elif name=='Пропорционально потребности':
        # Budget-aware heuristic: prioritizes most severe needs across territories.
        needs=np.column_stack([-env.last_migr/10,env.last_death/20,env.last_birth.max()/15-env.last_birth/15])
        choices=np.zeros(3,dtype=int)
        remaining=env.budget
        for i,k in sorted(list(np.ndindex(needs.shape)),key=lambda t:-needs[t]):
            action=(3,2,1)[k]
            if choices[i]==0 and COSTS[action]<=remaining:
                choices[i]=action;remaining-=int(COSTS[action])
        return choices
    else:raise KeyError(name)
    # Explicitly rotate priority each year to avoid structural favoritism.
    a=np.zeros(3,dtype=int);remaining=env.budget
    order=np.roll(np.arange(3),env.year%3)
    for i in order:
        if COSTS[candidate]<=remaining:a[i]=candidate;remaining-=int(COSTS[candidate])
    return a

def eval_policy(policy,seeds,shift=False,save_trajectories=False):
    rows=[];trajectories=[]
    for seed in seeds:
        env=DemographicEnv(int(seed),shift=shift)
        rng=np.random.default_rng(int(seed)+987654)
        for t in range(env.horizon):
            act=policy(env,rng)
            if int(COSTS[act].sum())>env.budget:raise RuntimeError('POLICY_BUDGET_VIOLATION')
            _,_,done,info=env.step(act)
            if save_trajectories:
                trajectories.append({'seed':int(seed),'shift':bool(shift),'year':t+1,
                                     'population':info['population'],'working':info['working'],
                                     'reward':info['true_reward'],'spent':info['spent'],
                                     'available':info['available'],'municipal_actions':','.join(map(str,act)),
                                     'births':info['births'],'deaths':info['deaths'],
                                     'external_migration':info['external_migration'],
                                     'internal_migration':info['internal_migration']})
        from rl04_env import reward_diagnostic
        row=reward_diagnostic(env.hist)
        row.update(seed=int(seed),shift=bool(shift),
                   mean_disparity=float(np.mean([x['disparity'] for x in env.hist])))
        rows.append(row)
    return rows,trajectories

def score(rows):return float(np.mean([r['true_return'] for r in rows]))



def _write_checkpoint(model,path):
    """Best inference-state checkpoint, without pickle or optimizer-state claims."""
    from pathlib import Path
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,**{k:v.detach().cpu().contiguous().numpy() for k,v in model.state_dict().items()})

def _write_q_checkpoint(Q,path):
    from pathlib import Path
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    keys=np.asarray(list(Q.keys()),dtype=np.int16).reshape((-1,5))
    vals=np.stack(list(Q.values())) if Q else np.zeros((0,125),np.float32)
    np.savez_compressed(p,states=keys,values=vals)

def train_q(profile, seed, val_seeds,progress=None,checkpoint_dir=None):
    fix_seed(seed);rng=np.random.default_rng(seed)
    Q={}; cfg=PROFILES[profile];episodes=int(cfg['q_episodes']);best=-float('inf');bestq=None
    history=[];patience=0
    interval=max(6,episodes//10)
    for ep in range(episodes):
        env=DemographicEnv(100000000+seed*1000000+ep*13)
        eps=.06+.94*max(0.,1-ep/max(1,episodes*.8))
        total=0.
        for step in range(env.horizon):
            state=state_bucket(env)
            feasible=np.flatnonzero(env.feasible_joint())
            if rng.random()<eps:choice=int(rng.choice(feasible))
            else:choice=policy_q(env,Q)
            _,reward,done,_=env.step(ACTIONS[choice])
            total+=reward
            q=_get(Q,state);lr=max(.075,.35*(1-ep/episodes))
            future=0.0 if done else float(np.max(_get(Q,state_bucket(env))[env.feasible_joint()]))
            q[choice]+=lr*(reward+.98*future-q[choice])
        if ep==0 or (ep+1)%interval==0 or ep+1==episodes:
            vals,_=eval_policy(lambda e,r: ACTIONS[policy_q(e,Q)],val_seeds)
            vs=score(vals)
            history.append({'step':ep+1,'train_return':total,'validation_true_reward':vs})
            if vs>best+0.02:
                best=vs;bestq={k:v.copy() for k,v in Q.items()};patience=0
                if checkpoint_dir:_write_q_checkpoint(bestq,str(checkpoint_dir)+'/best_q.npz')
            else:patience+=1
            if progress:progress(episodes=ep+1,score=vs)
            if patience>=6 and ep>episodes*.45:break
    assert bestq is not None
    return bestq,history,{'best_validation':best,'episodes':ep+1,'early_stopped':ep+1<episodes}

class Replay:
 def __init__(self,capacity=60000):
    self.max=int(capacity);self.size=0;self.pointer=0
    self.s=np.zeros((capacity,OBS_DIM),np.float32);self.ns=np.zeros_like(self.s)
    self.a=np.zeros(capacity,np.int16);self.r=np.zeros(capacity,np.float32);self.done=np.zeros(capacity,np.float32)
    self.mask=np.zeros((capacity,N_ACTIONS),np.bool_);self.prior=np.ones(capacity,np.float32)
 def add(self,s,a,r,ns,done,mask):
    i=self.pointer;self.s[i]=s;self.a[i]=a;self.r[i]=r;self.ns[i]=ns
    self.done[i]=done;self.mask[i]=mask
    self.prior[i]=max(1.,float(self.prior[:self.size].max()) if self.size else 1.)
    self.pointer=(self.pointer+1)%self.max;self.size=min(self.size+1,self.max)
 def sample(self,batch,rng,beta=.6):
    p=np.asarray(self.prior[:self.size],dtype=np.float64)
    p=np.power(np.maximum(p,1e-4),.6);p/=p.sum()
    indices=rng.choice(self.size,size=batch,replace=True,p=p)
    weights=np.power(self.size*p[indices],-beta);weights/=weights.max()
    return indices,weights.astype(np.float32)

def train_dqn(profile, seed, val_seeds,device,progress=None,checkpoint_dir=None):
    fix_seed(seed);rng=np.random.default_rng(seed);cfg=PROFILES[profile]
    total_steps=cfg['dqn_steps'];start=cfg['dqn_start'];interval=cfg['dqn_interval'];batch=cfg['dqn_batch']
    online=DuelingNet().to(device);target=copy.deepcopy(online).to(device)
    optimizer=torch.optim.AdamW(online.parameters(),lr=2.2e-4,weight_decay=1e-5)
    replay=Replay(capacity=30000 if profile=='SMOKE' else 60000)
    losses=[];history=[];best=-float('inf');beststate=None;patience=0
    env=DemographicEnv(100000000+seed*1000000);episode=0
    window=[];val_interval=max(100,int(total_steps/10))
    for step in range(1,total_steps+1):
        epsilon=.07+.93*max(0.,1-step/(total_steps*.72))
        state=env.observe(); feas=np.flatnonzero(env.feasible_joint())
        if rng.random()<epsilon:action=int(rng.choice(feas))
        else: action=policy_dqn(env,online,device)
        next_obs,reward,done,_=env.step(ACTIONS[action])
        replay.add(state,action,reward,next_obs,done,
                   joint_mask(env.budget) if not done else np.ones(N_ACTIONS,bool))
        window.append(reward)
        if done:
            episode+=1;env=DemographicEnv(100000000+seed*1000000+episode*13)
        if replay.size>=start and step%interval==0:
            ids,weights=replay.sample(batch,rng,beta=.45+.55*step/total_steps)
            S=torch.from_numpy(replay.s[ids]).to(device)
            NS=torch.from_numpy(replay.ns[ids]).to(device)
            act=torch.as_tensor(replay.a[ids],dtype=torch.int64,device=device)
            rew=torch.from_numpy(replay.r[ids]).to(device)
            dones=torch.from_numpy(replay.done[ids]).to(device)
            m=torch.from_numpy(replay.mask[ids]).to(device)
            w=torch.from_numpy(weights).to(device)
            q=online(S).gather(1,act[:,None]).squeeze(1)
            with torch.no_grad():
                online_n=online(NS).masked_fill(~m,-1e9)
                next_actions=online_n.argmax(dim=1)
                target_n=target(NS).gather(1,next_actions[:,None]).squeeze(1)
                y=rew + (1.-dones)*.98*target_n
            td=q-y
            loss=(F.smooth_l1_loss(q,y,reduction='none')*w).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(),5.)
            optimizer.step()
            replay.prior[ids]=np.maximum(np.abs(td.detach().cpu().numpy()),.01)
            for p,t in zip(online.parameters(),target.parameters()):t.data.lerp_(p.data,.025)
            if not torch.isfinite(loss):raise RuntimeError('DQN_NONFINITE_LOSS')
            if len(losses)<3000 or step%20==0:losses.append({'step':step,'loss':float(loss.detach().item())})
        if (step%val_interval==0 or step==total_steps):
            vals,_=eval_policy(lambda e,r:ACTIONS[policy_dqn(e,online,device)],val_seeds)
            vs=score(vals)
            history.append({'step':step,'mean_train_reward':float(np.mean(window)) if window else np.nan,
                            'validation_true_reward':vs,'epsilon':epsilon})
            window.clear()
            if vs>best+.02:
                best=vs;beststate=copy.deepcopy({k:v.detach().cpu() for k,v in online.state_dict().items()});patience=0
                if checkpoint_dir:_write_checkpoint(online,str(checkpoint_dir)+'/best_dqn.npz')
            else:patience+=1
            if progress:progress(step=step,score=vs)
            if patience>=7 and step>=total_steps*.48:break
    if beststate is None:raise RuntimeError('DQN_NO_VALIDATION')
    online.load_state_dict(beststate);online.eval()
    return online,history,losses,{'best_validation':best,'steps':step,'early_stopped':step<total_steps,
                                 'replay_size':replay.size,'n_updates':len(losses)}


def local_for_agent(env,agent,remaining):
    local=env.local_obs()[agent]
    return np.concatenate([local,np.eye(3,dtype=np.float32)[agent],[remaining/9.]],dtype=np.float32)


def marl_select(env, actor, device, deterministic, rng, record=False):
    order=[(env.year+env.seed+i)%3 for i in range(3)]
    remain=env.budget;a=np.zeros(3,dtype=np.int64)
    stored=[]
    for agent in order:
        local=local_for_agent(env,agent,remain)
        mask=env.action_mask(remain)
        assert mask[0]
        with torch.no_grad():
            logits=actor(torch.tensor(local,device=device,dtype=torch.float32)[None]).squeeze(0)
            logits=logits.masked_fill(~torch.tensor(mask,dtype=torch.bool,device=device),-1e9)
            probs=torch.distributions.Categorical(logits=logits)
            if deterministic:action=int(logits.argmax().item())
            else:action=int(probs.sample().item())
            logp=float(probs.log_prob(torch.tensor(action,device=device)).item())
        a[agent]=action;remain-=int(COSTS[action])
        if record:stored.append((local,mask.copy(),action,logp))
    assert COSTS[a].sum()<=env.budget
    return a,stored


def _logprob_entropy(actor,inputs,masks,actions):
    N=inputs.shape[0]
    logits=actor(inputs.reshape(-1,LOCAL_DIM)).reshape(N,3,len(COSTS))
    logits=logits.masked_fill(~masks,-1e9)
    lp=F.log_softmax(logits,dim=-1).gather(2,actions.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
    probabilities=F.softmax(logits,dim=-1)
    entropy=-(probabilities*F.log_softmax(logits,dim=-1)).sum(dim=-1).sum(dim=1)
    return lp,entropy


def train_mappo(profile,seed,val_seeds,device,unsafe=False,progress=None,checkpoint_dir=None):
    fix_seed(seed+(601 if unsafe else 0));rng=np.random.default_rng(seed+(601 if unsafe else 0))
    cfg=PROFILES[profile]
    actor=Actor().to(device);critic=Critic().to(device)
    opt=torch.optim.AdamW(list(actor.parameters())+list(critic.parameters()),lr=2.5e-4,weight_decay=1e-5)
    updates=cfg['ppo_updates'] if not unsafe else max(3,int(cfg['ppo_updates']*.65))
    per_update=cfg['ppo_episodes']
    history=[];losses=[];best=-float('inf');bestactor=None;bestcritic=None;patience=0
    for update in range(updates):
        buf=[];mean_train=[]
        for episode in range(per_update):
            envseed=100000000+seed*1000000+(update*per_update+episode)*13
            env=DemographicEnv(envseed,unsafe_reward=unsafe)
            ep_data=[];ep_return=0.
            for k in range(env.horizon):
                state=env.observe()
                a,stored=marl_select(env,actor,device,False,rng,True)
                with torch.no_grad():
                    val=float(critic(torch.from_numpy(state)[None].to(device)).item())
                next_obs,reward,done,info=env.step(a)
                ep_return+=reward
                inputs=np.stack([x[0] for x in stored]);masks=np.stack([x[1] for x in stored])
                actions=np.asarray([x[2] for x in stored],np.int64)
                old_logp=sum(x[3] for x in stored)
                ep_data.append(dict(state=state,inputs=inputs,masks=masks,actions=actions,oldlogp=old_logp,
                                    value=val,reward=reward))
            # GAE(0.95), true episode terminates after 12 annual decisions.
            gae=0.;nextval=0.
            for t in reversed(ep_data):
                td=t['reward']+.98*nextval-t['value']
                gae=td+.98*.95*gae
                t['advantage']=gae;t['return']=gae+t['value'];nextval=t['value']
            mean_train.append(ep_return);buf+=ep_data
        glob=torch.as_tensor(np.stack([v['state'] for v in buf]),dtype=torch.float32,device=device)
        loc=torch.as_tensor(np.stack([v['inputs'] for v in buf]),dtype=torch.float32,device=device)
        mask=torch.as_tensor(np.stack([v['masks'] for v in buf]),dtype=torch.bool,device=device)
        acts=torch.as_tensor(np.stack([v['actions'] for v in buf]),dtype=torch.int64,device=device)
        oldlp=torch.as_tensor([v['oldlogp'] for v in buf],dtype=torch.float32,device=device)
        ret=torch.as_tensor([v['return'] for v in buf],dtype=torch.float32,device=device)
        adv=torch.as_tensor([v['advantage'] for v in buf],dtype=torch.float32,device=device)
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        N=len(buf)
        for epoch in range(cfg['ppo_epochs']):
            for ids in np.array_split(rng.permutation(N),max(1,int(math.ceil(N/128)))):
                if len(ids)<1:continue
                ix=torch.tensor(ids,device=device)
                lp,entropy=_logprob_entropy(actor,loc[ix],mask[ix],acts[ix])
                ratio=(lp-oldlp[ix]).exp()
                surrogate=torch.minimum(ratio*adv[ix],ratio.clamp(.82,1.18)*adv[ix]).mean()
                values=critic(glob[ix]);vloss=F.mse_loss(values,ret[ix])
                loss=-surrogate + .12*vloss - .018*entropy.mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()),.7)
                opt.step()
                if not torch.isfinite(loss):raise RuntimeError('MAPPO_NONFINITE_LOSS')
        losses.append({'update':update+1,'total_loss':float(loss.item()),'value_loss':float(vloss.item()),
                       'entropy':float(entropy.mean().item())})
        if update==0 or (update+1)%cfg['eval_interval']==0 or update+1==updates:
            vals,_=eval_policy(lambda e,r:marl_select(e,actor,device,True,r)[0],val_seeds)
            vs=score(vals)
            selection_score=float(np.mean([row['proxy_return'] for row in vals])) if unsafe else vs
            history.append({'update':update+1,'train_proxy_reward' if unsafe else 'train_true_reward':float(np.mean(mean_train)),
                            'validation_true_reward':vs,'validation_proxy_reward':float(np.mean([row['proxy_return'] for row in vals]))})
            if selection_score>best+.025:
                best=selection_score;bestactor=copy.deepcopy({k:v.detach().cpu() for k,v in actor.state_dict().items()});
                bestcritic=copy.deepcopy({k:v.detach().cpu() for k,v in critic.state_dict().items()});patience=0
                if checkpoint_dir:
                    _write_checkpoint(actor,str(checkpoint_dir)+'/best_actor.npz')
                    _write_checkpoint(critic,str(checkpoint_dir)+'/best_critic.npz')
            else:patience+=1
            if progress:progress(update=update+1,score=vs)
            if patience>=7 and update>=updates*.50:break
    if bestactor is None:raise RuntimeError('MAPPO_NO_VALIDATION')
    actor.load_state_dict(bestactor);critic.load_state_dict(bestcritic);actor.eval();critic.eval()
    return (actor,critic),history,losses,{'best_validation_selection_metric':best,'selection_metric':'proxy_return' if unsafe else 'true_return','updates':update+1,'early_stopped':update+1<updates,
                                         'unsafe_proxy':unsafe,'rollout_episodes':per_update}

