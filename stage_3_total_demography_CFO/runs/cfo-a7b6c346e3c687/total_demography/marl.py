"""Hierarchical MAPPO. Один rollout — завершённый эпизод. Перезапуск с его границы."""
import copy, io, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from safetensors.torch import save, load_file
from . import __version__
from .common import atomic,dumps,sha,write,require,read
from .core import World,SECTOR,PROJ,PREFERENCE,PREF
from .population import norm

CURRICULUM=['история','фиксированное окружение','оптимизация','конкуренция','кооперация','федерация','кризис','смешанный контроль']
SLOTS=[np.flatnonzero(SECTOR==s) for s in range(12)]
NS=max(map(len,SLOTS))+1
LOOKUP=np.full((12,NS),-1,dtype=int)
for i,slot in enumerate(SLOTS): LOOKUP[i,1:len(slot)+1]=slot
ROLE_REWARD=np.array([4,0,2,6,1,3,6,5,5,5,5,7])
N=18+216+11
VALIDATION_SEEDS=(1701,1702)
TEST_SEEDS=(2701,2702)
def history(d,yr):
    if yr==d['year']:return d
    z={key:d['history'][str(yr)][key] for key in ('pop','births','deaths','salary','net','grp')}
    for key in ('tfr','life_expectancy','employment','unemployment_rate'):
        v=d['history'][str(yr)].get(key)
        if v and all(x is not None for x in v):z[key]=v
    row=d['history'][str(yr)]
    for key in ('revenue','expenditure'):
        if row.get(key) and all(v is not None and v>0 for v in row[key]):z[key]=row[key]
    if 'revenue' not in z:z['revenue']=.13*np.array(z['grp'])
    matrices=d.get('education_by_year',{})
    valid=[y for y in matrices if int(y)<=yr]
    chosen=max(valid,key=int) if valid else None
    z.update(year=yr,names=d['names'],edu_od_year=int(chosen) if chosen else None,
             edu_od=matrices[chosen]['matrix'] if chosen else np.zeros((25,25)))
    return z
def base_world(d,seed,stage=3,validation=False,test=False):
    yrs=[int(y) for y in d['history_starts'] if (2022<=int(y)<=2024 if test else 2019<=int(y)<=2021 if validation else int(y)<=2018)]
    require(len(yrs)>0,'Нет допустимого исторического старта')
    yr=yrs[seed%len(yrs)]
    sc=['inertia','family','health','competition','cooperation','polycentric','constraints','automation'][stage]
    if validation: sc=['metro','restricted'][seed%2]
    if test:sc=['open','inertia'][seed%2]
    w=World(history(d,yr),seed,sc)
    return w

class Env:
    def __init__(self,w): self.w=w
    def obs(self):return self.w.obs()
    def step(self,weights):
        # Действие меняет план расходов, но не критерий, по которому оценивается результат.
        return self.w.advance(allocation=weights)
    def clone(self):
        w=self.w.clone()
        w.rng=np.random.default_rng([w.year,w.seed,993])
        return Env(w)

def view(w):
    # Передаются публичные показатели соседей и только собственные закрытые сведения.
    x=w.obs(); adj=norm(w.links[:18,:18])
    departments=w.sectors.copy()
    departments[:,:,1]/=w.revenue[:,None]
    departments[:,:,2]/=10
    mask=np.zeros((18,12,NS),bool);mask[:,:,0]=True
    valid=w.masks()&(w.mode[:,PROJ]==2)
    for k,j in enumerate(SLOTS):mask[:,k,1:len(j)+1]=valid[:,j]
    return tuple(torch.as_tensor(y,dtype=dt) for y,dt in zip((x,adj,departments,mask),(torch.float32,torch.float32,torch.float32,torch.bool)))

class Hierarchy(nn.Module):
    """Индивидуальные наблюдения, групповые функции ценности с общим состоянием."""
    def __init__(self):
        super().__init__()
        self.region=nn.Embedding(19,12); self.role=nn.Embedding(24,12)
        self.g1=nn.Linear(8,64);self.g2=nn.Linear(64,64)
        self.encode=nn.Sequential(nn.Linear(24+64+24+3,128),nn.Tanh(),nn.Linear(128,128),nn.LayerNorm(128),nn.Tanh())
        self.gru=nn.GRUCell(128,64)
        self.priority=nn.Linear(64,8);self.limit=nn.Linear(64,3)
        self.action=nn.Linear(64+11,NS);self.scale=nn.Linear(64+11,3)
        self.federal=nn.Linear(64,8)
        self.value=nn.Sequential(nn.Linear(128,128),nn.Tanh(),nn.Linear(128,3))
        self.register_buffer('ids',torch.tensor([*range(18),*np.repeat(np.arange(18),12),*([18]*11)],dtype=torch.long))
        self.register_buffer('roles',torch.tensor([0]*18+list(range(1,13))*18+list(range(13,24))))
    def step(self,v,h=None,act=None,greedy=False):
        x,adj,sec,mask=v
        neighbors=torch.tanh(self.g2(adj@torch.tanh(self.g1(adj@x[:,:8]))))
        z=torch.cat([x,neighbors],-1)
        z=torch.cat([z,z.mean(0,keepdim=True)],0)[self.ids]
        detail=torch.cat([x.new_zeros(18,3),sec.flatten(0,1),x.new_zeros(11,3)],0)
        data=torch.cat([z,self.region(self.ids),self.role(self.roles),detail],-1)
        h=self.gru(self.encode(data),h)
        def pick(logits,k):
            dist=Categorical(logits=logits,validate_args=False)
            a=act[k] if act is not None else (logits.argmax(-1) if greedy else dist.sample())
            return a,dist.log_prob(a),dist.entropy()
        f,fl,fe=pick(self.federal(h[234:]),4)
        g,gl,ge=pick(self.priority(h[:18]),0)
        b,bl,be=pick(self.limit(h[:18]),1)
        group=torch.cat([nn.functional.one_hot(g,8),nn.functional.one_hot(b,3)],1).float().repeat_interleave(12,0)
        q=torch.cat([h[18:234],group],1)
        j,jl,je=pick(self.action(q).masked_fill(~mask.flatten(0,1),-1.e9),2)
        m,ml,me=pick(self.scale(q),3)
        log=torch.cat([gl+bl,jl+ml*(j!=0),fl])
        entropy=torch.cat([ge+be,je+me*(j!=0),fe])
        global_context=h.mean(0,keepdim=True).expand_as(h)
        values=self.value(torch.cat([h,global_context],1))
        value=torch.cat([values[:18,0],values[18:234,1],values[234:,2]])
        return (g,b,j,m,f),log,entropy,value,h

def decide(a):
    g,b,j,m,f=[v.cpu().numpy() for v in a]
    return dict(strategic=np.stack([g,b],1),proposal=LOOKUP[np.arange(12),j.reshape(18,12)],
                scale_idx=m.reshape(18,12),senior=f)

def rewards(w,r,terminal):
    if terminal:r=r+w.terminal()
    profile=.56*r[:,None]+.44*w.components[:,ROLE_REWARD]-.003*w.sectors[:,:,1]/w.revenue[:,None]
    common=r.mean()-.18*r.std()-.004*w.audit.mean()
    country=np.average(w.net/w.pop,weights=w.pop)
    coordination=.06*(w.quality.mean()-.65)-.03*w.petitions.mean()
    fed=[common+.2*country,common-.01*w.debt.sum()/w.revenue.sum(),
         common-.02*np.abs(w.reported-w.score()).mean(),common+coordination]
    fed.extend(common+.025*np.tanh(w.net[18:]/w.pop[18:]*60))
    return torch.as_tensor(np.r_[r,profile.ravel(),fed],dtype=torch.float32)*5

@torch.no_grad()
def collect(net,w,years,phase,opponent=None):
    rng=np.random.default_rng(w.seed+8907)
    if phase>=2:w.weights=rng.dirichlet(PREF*24,18)
    if phase==1:w.mode[:,::2]=1
    if phase==7:w.mode[::5,:7]=0
    h=old_h=None; batch=[]; counts=[]; components=[]
    frozen=np.zeros(N,bool)
    if phase in [0,1,2,4]:frozen[234:]=True
    if phase==5:frozen[:234]=True
    if opponent is not None and phase in [3,4,6,7]:
        rivals=rng.choice(18,4,replace=False)
        frozen[rivals]=True; frozen[18+(rivals[:,None]*12+np.arange(12)).ravel()]=True
    for t in range(years):
        v=view(w)
        a,log,_,value,h=net.step(v,h)
        active=torch.as_tensor(~frozen.copy())
        active[18:234]&=v[-1][:,:,1:].any(-1).flatten()
        if opponent is not None:
            other,_,_,_,old_h=opponent.step(v,old_h,greedy=True)
            a=tuple(torch.where(active[i:k],primary,alt) for primary,alt,(i,k) in zip(a,other,[(0,18),(0,18),(18,234),(18,234),(234,N)]))
        elif frozen[234]:a=(*a[:4],torch.full((11,),2,dtype=torch.long))
        kw=decide(a)
        if phase==7:
            manual={}
            for i in range(0,18,5):
                try:w.quote(i,0,1)
                except ValueError:continue
                manual[i]=[dict(action_id='F01',scale=1)]
            kw['manual']=manual
        r=w.advance(**kw)
        components.append(w.components.mean(0))
        offered={(i,int(j)) for i,row in enumerate(kw['proposal']) for j in row if j>=0}
        accepted=offered.intersection((i,j) for i,j,_ in w.executed)
        rejected=offered.intersection(w.rejected)
        counts.append([len(offered),len(accepted),len(rejected),len(offered-accepted-rejected)])
        batch.append((v,a,log,value,rewards(w,r,t==years-1),active))
    return batch, np.mean(components,0),np.sum(counts,0)

def optimize(net,opt,batch,cfg):
    old=torch.stack([b[2] for b in batch]); values=torch.stack([b[3] for b in batch])
    reward=torch.stack([b[4] for b in batch]); valid=torch.stack([b[5] for b in batch])
    adv=torch.empty_like(values); gae=0.; following=0.
    for i in reversed(range(len(batch))):
        diff=reward[i]+cfg['gamma']*following-values[i]
        gae=diff+cfg['gamma']*.94*gae
        adv[i]=gae;following=values[i]
    target=adv+values
    for sl in [slice(18),slice(18,234),slice(234,None)]:
        a=adv[:,sl][valid[:,sl]]
        if a.numel():adv[:,sl]=(adv[:,sl]-a.mean())/(a.std(unbiased=False)+1.e-6)
    require(valid.any(),'Нет активных агентов')
    updates=0
    for epoch in range(3):
        h=None;logs=[];ent=[];pred=[]
        for v,a,*_ in batch:
            _,l,e,y,h=net.step(v,h,act=a)
            logs.append(l);ent.append(e);pred.append(y)
        diff=(torch.stack(logs)-old)[valid]
        ratio=diff.exp()
        kl=(ratio-1-diff).mean()
        if epoch==0: require(float(diff.detach().abs().max())<.001,'PPO: изменились маски или действия')
        if epoch>0 and kl.item()>.035:break
        gain=torch.minimum(ratio*adv[valid],ratio.clamp(.84,1.16)*adv[valid])
        entropy=torch.stack(ent)[valid].mean()
        loss_v=(torch.stack(pred)[valid]-target[valid]).square().mean()
        loss=-gain.mean()+.5*loss_v-.006*entropy
        require(torch.isfinite(loss),'MAPPO loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.7,error_if_nonfinite=True)
        opt.step()
        updates+=1
    return dict(loss=loss.item(),entropy=entropy.item(),kl=kl.item(),value_loss=loss_v.item(),
                grad=float(grad),reward=float(reward[:,0:18].mean())/5,epochs=updates)

@torch.no_grad()
def infer(net,w,hidden=None):
    a,_,_,_,h=net.step(view(w),None if hidden is None else torch.as_tensor(hidden,dtype=torch.float32),greedy=True)
    return decide(a),h.numpy()
def load(path):
    model=Hierarchy()
    model.load_state_dict(load_file(str(path),device='cpu'))
    return model.eval()
def evaluate(net,d,seeds=VALIDATION_SEEDS,years=6,test=False,trace=None,gamma=.982):
    results=[]
    for seed in seeds:
        w=base_world(d,seed,validation=not test,test=test)
        h=None; total=np.zeros(18)
        for t in range(years):
            if net is not None: kw,h=infer(net,w,h)
            else: kw={}
            r=w.advance(**kw)
            total+=r*gamma**t
            if trace is not None:
                trace.append(dict(seed=seed,year=w.year,score=r,executed=w.executed,records=[w.record(i) for i in range(18)]))
        results.append(float(np.mean(total+w.terminal()*gamma**years)))
    return results

def rng_dump():
    state=np.random.get_state()
    return dict(py=random.getstate(),np=[state[0],state[1].tolist(),*state[2:]],torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def rng_load(d):
    random.setstate(d['py']);np.random.set_state(tuple(d['np']));torch.set_rng_state(d['torch'])
    if torch.cuda.is_available() and d['cuda']:torch.cuda.set_rng_state_all(d['cuda'])
def pilot(d,out,cfg,deadline,identity):
    """Два тура на одинаковых стартах без использования контрольных сценариев."""
    path=out/'pilot.json'
    if path.exists():
        saved=read(path)
        require(saved['identity']==identity,'Смена входов короткого подбора MAPPO')
        return saved['winner']
    base=identity['learning_rate']
    require(1.e-5<=base<=1.e-3,'Диапазон скорости обучения')
    candidates=sorted(set([max(1.e-5,base*.45),base,min(1.e-3,base*1.9)]))
    rounds=[]
    for level in [1,3]:
        results=[]
        for rate in candidates:
            if time.monotonic()>=deadline:return None
            torch.manual_seed(cfg['seed'])
            net=Hierarchy()
            opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=1.e-5)
            for i in range(level):
                w=base_world(d,cfg['seed']+i*17,i)
                batch,_,_=collect(net,w,4,i)
                optimize(net,opt,batch,cfg)
            score=float(np.mean(evaluate(net,d,years=3,gamma=cfg['gamma'])))
            results.append(dict(lr=rate,score=score,episodes=level))
        results.sort(key=lambda x:(-x['score'],abs(x['lr']-base)))
        rounds.append(results)
        candidates=[r['lr'] for r in results[:max(1,len(results)-1)]]
    write(path,dict(identity=identity,rounds=rounds,winner=candidates[0],seeds=VALIDATION_SEEDS,
                    criterion='Средняя дисконтированная награда с терминальной стоимостью'))
    return candidates[0]

def train(d,out,cfg,deadline,hook,smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    learning_rate=cfg.get('learning_rate',.00028)
    cap=cfg.get('marl_max_episodes',12000 if cfg.get('mode','').endswith('EXTENDED') else 5000)
    require(type(cap) is int and cap>=8,'Лимит MARL должен быть целым числом не менее восьми')
    identity=dict(data=sha(dumps(d).encode('utf-8')),environment=__version__,seed=seed,
                  gamma=cfg['gamma'],learning_rate=learning_rate,smoke=smoke)
    if not smoke and cap>=64:
        learning_rate=pilot(d,out,cfg,deadline,identity)
        if learning_rate is None:return dict(status='deadline',trained=False)
        torch.manual_seed(seed)
        identity['chosen_rate']=learning_rate
    net=Hierarchy(); opt=torch.optim.AdamW(net.parameters(),lr=learning_rate,weight_decay=1.e-5)
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.9997)
    latest=out/'state.pt'; curve=[];scores=[];pool=[];best=-1.e8;stale=0
    target=0;epochs=0;last=time.monotonic();years=4 if smoke else 12
    initial_net=copy.deepcopy(net.state_dict())
    best_net=None
    baseline=evaluate(None,d,gamma=cfg['gamma']); untrained=evaluate(net,d,gamma=cfg['gamma'])
    if latest.exists():
        package=torch.load(latest,map_location='cpu',weights_only=True)
        if 'identity' in package:
            require(package['identity']==identity,'Состояние MARL создано для других данных или параметров')
        net.load_state_dict(package['net']); opt.load_state_dict(package['optimizer']);sched.load_state_dict(package['scheduler'])
        curve,scores,pool,best,stale,target,epochs=[package[k] for k in ('curve','scores','pool','best','stale','target','epochs')]
        best_net=package.get('best_net')
        if curve and best_net is None:
            best_net=load_file(str(out/'best.safetensors'),device='cpu')
        baseline=package.get('baseline',baseline)
        untrained=package.get('untrained',untrained)
        rng_load(package['rng'])
    def checkpoint():
        buf=io.BytesIO()
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
              rng=rng_dump(),curve=curve,scores=scores,pool=pool,best=best,stale=stale,target=target,epochs=epochs,
              best_net=best_net,baseline=baseline,untrained=untrained,identity=identity,
              boundary='episode_end',hidden='reset',normalization='fixed observation scales'),buf)
        atomic(latest,buf.getvalue())
        if curve:
            atomic(out/'last.safetensors',save(net.state_dict()))
            atomic(out/'best.safetensors',save(best_net))
        write(out/'curve.json',dict(train=curve,validation=scores,action_columns=[
             'proposals','approved','rejected_by_review','outside_joint_limits']))
        write(out/'reference.json',dict(fixed=baseline,untrained=untrained,seeds=VALIDATION_SEEDS))
    def early_stop():
        return not smoke and target>0 and stale>=7 and len(curve)>=min(320,target)
    stop='planned'
    while not early_stop() and (not target or len(curve)<target):
        if time.monotonic()>=deadline:
            stop='deadline';break
        i=len(curve)
        phase=min(7,i*8//max(8,min(target,320))) if target else 0
        if not smoke and i>=320:phase=2+(i%6)
        w=base_world(d,seed+i*17,phase)
        opponent=None
        if pool and (phase==5 or (phase in [3,4,6,7] and i%3==2)):
            opponent=Hierarchy();opponent.load_state_dict(random.choice(pool))
        time0=time.monotonic()
        batch,comp,counts=collect(net,w,years,phase,opponent)
        metrics=optimize(net,opt,batch,cfg)
        if opt.param_groups[0]['lr']>3.e-5:sched.step()
        epochs+=metrics['epochs']
        now=time.monotonic()
        if not target:
            speed=years/max(.001,now-time0)
            target=3 if smoke else min(cap,max(64,int(.79*(deadline-now)*speed/years)))
            write(out/'benchmark.json',dict(years_sec=speed,target=target,device='cpu',trajectory=years))
        curve.append(dict(episode=i+1,curriculum=CURRICULUM[phase],components=comp.tolist(),
            actions=counts.tolist(),pop_error=w.pop_error,budget_error=w.budget_error,**metrics))
        every=1 if smoke else max(8,min(80,target//18))
        if (i+1)%every==0 or i+1==target or i==0:
            val=evaluate(net,d,gamma=cfg['gamma']); mean=float(np.mean(val))
            scores.append(dict(episode=i+1,values=val,mean=mean))
            if mean>best+1.e-6:
                best=mean;stale=0
                best_net=copy.deepcopy(net.state_dict())
            else:stale+=1
            pool=(pool+[copy.deepcopy(net.state_dict())])[-3:]
            if stale in [3,5]:opt.param_groups[0]['lr']*=.65
        save_now=now-last>=1120
        if save_now or i==0 or (i+1)%every==0 or early_stop():checkpoint()
        hook(i+1,target,dict(**metrics,stale=stale),save_now)
        if save_now:last=time.monotonic()
    if early_stop():stop='early_stopping'
    checkpoint()
    if not curve:return dict(status='deadline',trained=False)
    reloaded=load(out/'best.safetensors'); probe=World(d,seed);kw,_=infer(reloaded,probe);probe.advance(**kw)
    result=dict(status=stop,trained=not smoke and len(curve)>=64 and stop!='deadline',
                episodes=len(curve),updates=epochs,years=years*len(curve),best=best,fixed=float(np.mean(baseline)),
                validation_gain=best-float(np.mean(baseline)),reload_year=probe.year)
    if not smoke and stop!='deadline' and any(2022<=int(y)<=2024 for y in d['history_starts']):
        initial=Hierarchy();initial.load_state_dict(initial_net)
        comparison={name:evaluate(policy,d,seeds=TEST_SEEDS,test=True,gamma=cfg['gamma']) for name,policy in
                    [('fixed',None),('untrained',initial),('best',reloaded),('last',net)]}
        result['holdout']=dict(seeds=TEST_SEEDS,returns=comparison,
            best_gain_vs_fixed=float(np.mean(comparison['best'])-np.mean(comparison['fixed'])),
            best_gain_vs_untrained=float(np.mean(comparison['best'])-np.mean(comparison['untrained'])))
    write(out/'metrics.json',result)
    return result
