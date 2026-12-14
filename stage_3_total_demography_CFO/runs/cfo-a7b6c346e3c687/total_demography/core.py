"""Серверный переход за календарный год. Решения принимаются до розыгрыша шоков."""
import copy
import numpy as np
from . import __version__,population,economy,governance,fiscal,local
from .common import require,dumps
from .registry import ACTIONS,PROJECTS
TARGETS='family health jobs edu housing productivity migration transport ecology tech culture governance'.split()
PREF=np.array([.25,.15,.15,.15,.1,.1,.05,.05])
POLICY=('human','fixed_ai','adaptive_ai')
SCENARIOS={
'inertia':{},'family':{'focus':0},'health':{'focus':2},'open':{'international':1.65},
'restricted':{'international':.42},'automation':{'auto':2.2},'metro':{'metro':1},
'polycentric':{'metro':-1},'cooperation':{'cooperate':1},'competition':{'cooperate':-1},
'constraints':{'stress':2.4,'international':.66},'adaptive':{'adaptive':True}}
SHOCKS='recession inflation epidemic migration disaster tech energy budget wave reform leadership law trade'.split()
INDEX={x['action_id']:i for i,x in enumerate(ACTIONS)}
PROJ=np.array([PROJECTS.index(x['project_id']) for x in ACTIONS])
SECTOR=np.array([x['sector'] for x in ACTIONS])
OUTCOME=np.array([0,2,3,6,5,3,1,5,5,6,5,7])
TAR=np.array([TARGETS.index(x['target']) for x in ACTIONS])
PREFERENCE=OUTCOME[TAR]
def vector(name): return np.array([a[name] for a in ACTIONS],float)
MIN,MAX,UNIT,FIX,STAFF,OPEX=[vector(x) for x in ('min_scale','max_scale','unit_cost_rub','fixed_cost_rub','staff_per_unit','annual_opex')]
FED=vector('federal').astype(bool)
MONEY=np.array([a['action_id'] in ('G04','G05') for a in ACTIONS])
GATES=np.array([a['gate'] for a in ACTIONS])
def scenario(x):
    s=dict(focus=-1,international=1.,auto=1.,metro=0.,cooperate=0.,stress=1.,adaptive=False,events={})
    if isinstance(x,str): x=SCENARIOS[x]
    require(isinstance(x,dict) and set(x)<=set(s),'Неизвестный сценарий')
    s.update(copy.deepcopy(x))
    require(type(s['adaptive']) is bool and isinstance(s['events'],dict),'Формат событий сценария')
    for year,row in s['events'].items():
        require(isinstance(year,str) and year.isdigit() and 2005<=int(year)<=2300 and
                isinstance(row,dict) and set(row)<=set(SHOCKS),'Год или тип события')
        for impact in row.values():
            v=np.asarray(impact,float)
            require(v.shape in ((),(25,)) and ((v>=0)&(v<=1)).all(),'Сила шока')
    for key in ('international','auto','stress','metro','cooperate','focus'):
        require(isinstance(s[key],(int,float)) and (-1 if key in ['metro','cooperate','focus'] else 0)<=s[key]<= (7 if key=='focus' else 4),'Параметр сценария')
    require(isinstance(s['focus'],int),'Индекс приоритета')
    return s
def events(w,rng):
    forced=w.s['events'].get(str(w.year+1),{})
    require(set(forced)<=set(SHOCKS),'Неизвестный шок')
    out={}
    for k,rate in zip(SHOCKS,[.09,.08,.037,.08,.026,.065,.09,.07,.06,.035,.012,.025,.13]):
        v=(rng.random(1 if k in ['inflation','trade','budget','recession','law','reform'] else 25)<rate*w.s['stress']).astype(float)
        val=np.broadcast_to(np.asarray(forced.get(k,v),float),(25,))
        require(np.all((val>=0)&(val<=1)),'Шок вне диапазона')
        out[k]=val
    return out

class World:
    def __init__(self,d,seed=73,sc='inertia'):
        self.version=__version__
        self.seed=int(seed); self.year=int(d['year']); self.names=d['names']
        self.s=scenario(sc)
        self.rng=np.random.default_rng(self.seed)
        for k in ['pop','births','deaths','salary','grp','revenue','net']:
            v=np.asarray(d[k],float)
            require(v.shape==(25,) and np.isfinite(v).all() and (k=='net' or np.min(v)>0),'Неполный ряд '+k)
            setattr(self,'wage' if k=='salary' else k,v.copy())
        # Деконсолидация: 5,2% локальных доходов и базовые трансферты исключены.
        self.base_rev=self.revenue[:18].copy()/1.109
        self.revenue=self.base_rev.copy()
        self.vacancy=np.full(25,.04); self.unemployment=np.asarray(d.get('unemployment_rate',np.full(25,.043)),float)
        population.initialize(self,d)
        economy.initialize(self,d)
        fiscal.initialize(self,d)
        self.fx=np.zeros((25,12))
        self.sectors=np.zeros((18,12,3))
        self.weights=np.tile(PREF,(18,1))
        self.mode=np.tile(np.where(np.arange(21)<11,2,1),(18,1))
        self.ceilings=np.ones((18,21))
        self.regimes=np.ones(18)
        self.priority=np.zeros(18,dtype=int)
        self.plan_history=np.zeros((18,3,8))
        self.senior=np.zeros(11,dtype=int)
        self.cash=self.revenue*.047
        self.debt=self.revenue*.19
        self.mcash=self.revenue*.012
        self.mdebt=self.revenue*.028
        self.fc=np.sum(self.grp)*.012; self.fd=np.sum(self.grp)*.13
        self.queue=[];self.serial=0
        self.quality=np.full(18,.73);self.trust=np.full(18,.6)
        self.petitions=np.full(18,.07);self.violations=np.zeros(18,dtype=int)
        self.audit=np.zeros(18);self.term=np.zeros(18,dtype=int)
        self.office=np.zeros(18,dtype=int)
        self.acting=np.zeros(18,dtype=int)
        self.notices=[]; self.ledger={}; self.access_gap=np.zeros(25); self.reported=self.score()
        self.inspector_report=np.zeros((18,3))
        self.procedures=[]
        self.relations=np.zeros((18,18))
        self.muni_counts=np.array([len(row) for row in d.get('municipalities',[[]]*18)])
        self.muni_region=np.repeat(np.arange(18),self.muni_counts)
        self.muni_pop=np.asarray([float(x['pop'] or 0) for row in d.get('municipalities',[]) for x in row])
        self.muni_share=self.muni_pop/np.maximum(1,np.bincount(self.muni_region,self.muni_pop,minlength=18)[self.muni_region])
        self.muni_stock=np.zeros_like(self.muni_pop)
        local.initialize(self)
        self.social=np.ones((18,16))*.5
        governance.initialize(self)
        self._budget()
    def clone(self):
        new=object.__new__(World)
        for k,v in vars(self).items():
            setattr(new,k,v.copy() if isinstance(v,np.ndarray) else copy.deepcopy(v))
        return new
    def score(self):
        n=self.pop[:18]
        return np.stack([np.tanh((self.births[:18]-self.deaths[:18])/n*55),np.tanh(self.net[:18]/n*75),
            np.tanh((self.lifespan[:18]-71)/11),np.tanh(np.log((self.grp[:18]/n)/(self.base_grp[:18]/self.basepop[:18]))*2-3*self.unemployment[:18]),
            np.tanh((self.cash-self.debt)/self.revenue),np.tanh(1-self.load[:18].mean(1)+self.fx[:18,8]-.25*self.access_gap[:18]),
            np.tanh(3*(self.skilled[:18]-.35)+self.fx[:18,3]),np.tanh(self.quality+self.trust-self.petitions-1.1)],1)
    def obs(self):
        return np.c_[self.reported,self.weights,np.log1p(self.pop[:18]/1e6)/3,np.log(self.wage[:18]/70000),self.unemployment[:18],self.vacancy[:18],
            self.free/self.revenue,self.petitions,self.quality,self.term/5].clip(-5,5).astype('f')
    def _budget(self):
        return fiscal.budget(self)
    def masks(self):
        prices=self.factor[:,None]*(FIX+MIN*OPEX*3)+MIN*self.prices
        active=(self.mode[:,PROJ]!=0)
        return active&(self.capacity>=MIN)&(prices<=self.free[:,None]*self.ceilings[:,PROJ])&(MIN*STAFF<=self.staff_cap[:,None])&(~FED|self.fed_permit[:,None])&(self.fx[:18,TAR]<.78)
    def quote(self,r,j,scale):
        require(type(r) is int and 0<=r<18 and 0<=j<170,'Субъект или действие')
        require(not isinstance(scale,bool) and isinstance(scale,(int,float)) and MIN[j]<=scale<=self.capacity[r,j],'Масштаб вне диапазона')
        require(not FED[j] or self.fed_permit[r],'Нет допуска к федеральной заявке')
        require(scale*STAFF[j]<=self.staff_cap[r],'Недостаточно кадров')
        gross=float(self.factor[r]*FIX[j]+scale*self.prices[r,j])
        op=float(self.factor[r]*scale*OPEX[j])
        require(gross+op*3<=self.free[r]*self.ceilings[r,PROJ[j]]+.00001,'Лимит расходов')
        return dict(r=r,j=int(j),scale=float(scale),capex=gross,opex=op,reserved=gross+3*op,nominal=(gross+3*op)*(self.regional_price[r] if hasattr(self,'regional_price') else self.price))
    def plan(self,manual=None,proposal=None,scale_idx=None,strategic=None,allocation=None):
        """Отдельная проекция допустимых предложений. Участник видит причину отказа."""
        plans=[]; remain=self.free.copy(); staff=self.staff_cap.copy()
        spent=np.zeros((18,21)); seen=set()
        def add(q):
            r=q['r'];j=q['j'];p=PROJ[j];price=q['reserved']
            require((r,j) not in seen,'Двойной расход')
            require(price<=remain[r]+.00001 and price+spent[r,p]<=self.free[r]*self.ceilings[r,p]+.00001,'Совокупный лимит расходов')
            require(q['scale']*STAFF[j]<=staff[r]+.00001,'Лимит персонала')
            seen.add((r,j)); remain[r]-=price; spent[r,p]+=price;staff[r]-=q['scale']*STAFF[j];plans.append(q)
        for r,rows in (manual or {}).items():
            for row in rows:
                j=INDEX[row['action_id']]
                require(self.mode[r,PROJ[j]]==0,'Направление делегировано')
                q=self.quote(r,j,row['scale'])
                if 'municipality' in row:
                    m=row['municipality']; require(type(m) is int and 0<=m<self.muni_counts[r],'Муниципалитет')
                    q['municipality']=m
                add(q)
        if proposal is False: return plans
        ok=self.masks()
        weights=self.weights.copy()
        adaptive=np.flatnonzero((self.mode==2).any(1))
        if strategic is not None:
            current=np.eye(8)[strategic[:,0]]
            rolling=.65*current+.23*self.plan_history[:,0]+.12*self.plan_history[:,1]
            weights[adaptive]=.64*weights[adaptive]+.36*population.norm(rolling)[adaptive]
            remain[adaptive]=np.minimum(remain[adaptive],self.free[adaptive]*(.45+.26*strategic[adaptive,1]))
        if allocation is not None:
            allocation=np.asarray(allocation,float)
            require(allocation.shape==(18,8) and (allocation>=0).all() and
                    np.allclose(allocation.sum(1),1.),'Профиль распределения приоритетов')
            weights[adaptive]=allocation[adaptive]
        scores=np.where(self.mode[:,PROJ]==2,weights[:,PREFERENCE],self.weights[:,PREFERENCE])
        if self.s['focus']>=0:scores[:,PREFERENCE==self.s['focus']]+=.36
        needs=scores*(1-self.reported[:,PREFERENCE]*.55)
        # Ротация даёт шанс каждому допустимому мероприятию фиксированных ведомств.
        needs*=1+.15*np.sin(self.year*2.41+np.arange(170)*.93)
        if proposal is not None:
            ai=self.mode[:,PROJ]==2
            proposal=np.asarray(proposal)
            require(proposal.shape==(18,12) and proposal.dtype.kind in "iu" and
                    ((proposal>=-1)&(proposal<len(ACTIONS))).all(),"Недопустимый индекс предложения")
            r,k=np.where(proposal>=0)
            j=proposal[r,k]
            require((SECTOR[j]==k).all(),"Предложение вне компетенции ведомства")
            if scale_idx is not None:
                scale_idx=np.asarray(scale_idx)
                require(scale_idx.shape==proposal.shape and scale_idx.dtype.kind in "iu" and
                        ((scale_idx>=0)&(scale_idx<3)).all(),"Категория масштаба")
            # Для адаптивных ролей оставляем только выбранные допустимые меры.
            # Человек и фиксированная политика не зависят от логитов ведомства.
            selected=np.zeros_like(ok)
            selected[r,j]=ai[r,j]
            ok &= (~ai | selected)
            needs[selected]+=.21
        needs[~ok]=-np.inf
        order=np.argsort(-needs,axis=1)
        for r in range(18):
            used=set()
            for j in order[r]:
                if not ok[r,j] or len(used)>=5: break
                sec=SECTOR[j];p=PROJ[j]
                if sec in used or (r,j) in seen: continue
                ratio=(.11,.22,.38)[int(scale_idx[r,sec])] if scale_idx is not None and self.mode[r,p]==2 else .19
                budget=min(remain[r],self.free[r]*self.ceilings[r,p]-spent[r,p],self.free[r]*ratio)
                scale=min(self.capacity[r,j],(budget-self.factor[r]*FIX[j])/max(self.prices[r,j]+3*self.factor[r]*OPEX[j],.0001),staff[r]/max(.0001,STAFF[j]))
                if scale<MIN[j]: continue
                q=self.quote(r,int(j),max(float(MIN[j]),float(np.floor(scale))))
                add(q); used.add(sec)
        return plans
    def _approve(self,plans,coord):
        # Один фонд. Обязательные перечисления не участвуют в конкурсе.
        limit=self.fund*(.5+.07*int(self.senior[1]))
        limit=governance.grant_limit(self,limit)
        grants=np.zeros((18,3))
        def rank(p):
            r=p['r']; t=PREFERENCE[p['j']]
            return (.28*(1-self.reported[r,t])+.19*self.quality[r]+.14*self.trust[r]+
                .1*coord[r]+.12*(t==self.senior[0])+.13*(t==self.senior[1])+.04*self.regimes[r])
        rejected=[]
        for p in sorted(plans,key=rank,reverse=True):
            r=p['r'];j=p['j']; fid=2 if FED[j] else (1 if j>=72 else 0)
            if not governance.project_review(self,p):
                rejected.append((r,j))
                continue
            amount=0. if j==INDEX['G04'] else p['capex']*(.45 if FED[j] else .24)
            if amount>limit or (FED[j] and self.quality[r]+coord[r]*.04<.45):
                if FED[j]:
                    rejected.append((r,j)); continue
                amount=0.
            limit-=amount
            grants[r,fid]+=amount
            self.serial+=1
            self.queue.append(dict(**p,id=f'{self.seed}-{self.serial}',age=0,delay=0,grant=amount,start=self.year+1))
        require(grants.sum()<=self.fund+1.e-4,'Конкурсный фонд исчерпан')
        self.rejected=rejected
        return grants

    def _execute(self,shock,coord):
        spending=np.zeros(18); tax_credit=np.zeros(18)
        self.sectors[:,:,0]*=.8; self.sectors[:,:,1:]=0
        self.fx*=.87; self.staff*=.94
        carry=[]; self.completed=[]
        local=np.zeros(18); newfx=np.zeros_like(self.fx)
        # У одного и того же проекта в парных ветвях одинаковое возмущение.
        randoms=self.rng.uniform(.55,1.45,(18,170))
        for p in self.queue:
            r=p['r']; j=p['j']; a=ACTIONS[j]; k=a['sector']; t=p['age']; noise=randoms[r,j]
            if t==0 and a['lead_time']>0:
                hazard=shock['disaster'][r]
                p['delay']=governance.project_delay(self,p,hazard,int(bool(hazard or self.quality[r]+.11*coord[r]<.5)))
            lag=a['lead_time']+p['delay']
            sch=a['capex_schedule']
            spend=p['capex']*sch[t] if t<len(sch) else 0.
            if lag<=t<lag+3: spend+=p['opex']
            p['reserved']=max(0.,p['reserved']-spend)
            if a['action_id']=='G04':tax_credit[r]+=spend
            else: spending[r]+=spend
            self.sectors[r,k,1]+=spend
            self.sectors[r,k,2]+=1
            if t==lag:
                self.completed.append((r,p['id'],a['action_id']))
                if a['infra']>=0:self.new_places[r,a['infra']]+=a['capacity_per_unit']*p['scale']
                self.staff[r]+=STAFF[j]*p['scale']
                self.uplift[r]+=p['capex']*(.62 if a['infra']>=0 else .19)
                if 'municipality' in p:
                    self.muni_stock[int(self.muni_counts[:r].sum())+p['municipality']]+=p['capex']
                else: local[r]+=p['capex']
            dur=max(1,int(a['lag_max'])-a['lead_time']+1)
            if lag<=t<lag+dur:
                intensity=p['capex']/max(1,.01*self.grp[r])
                delta=a['effect']*noise*intensity/(1+.24*intensity)*a['effect_profile']['normalized_weights'][t-lag]
                delta*=self.quality[r]*(1-self.vacancy[r])*(1+.1*coord[r])
                newfx[r,TAR[j]]+=delta
                for secondary,part in a['interactions']['secondary_effect_share'].items():
                    newfx[r,TARGETS.index(secondary)]+=delta*part
                self.sectors[r,k,0]+=delta
            p['age']+=1
            if p['age']<max(lag+max(dur,3),len(sch)):carry.append(p)
            else: require(p['reserved']<=.01+1.e-8*p['capex'],'Непогашенное обязательство')
        self.queue=carry
        self.muni_stock=.97*self.muni_stock+self.muni_share*local[self.muni_region]
        # Подписанные соглашения делят полезный эффект, а также часть расходов.
        joint=np.minimum(.22,self.relations.sum(1)*.08)
        share=population.norm(self.relations)*joint[:,None]
        shared=spending*joint
        # Вклад второго участника ограничен его нераспределённым остатком.
        raw=spending[:,None]*share
        paid=raw*np.minimum(1,np.maximum(0,self.free-spending-tax_credit)/raw.sum(0).clip(1))[None,:]
        spending+=paid.sum(0)-paid.sum(1)
        newfx[:18]+=share.T@newfx[:18]-joint[:,None]*newfx[:18]
        self.fx+=newfx*np.maximum(0,1-self.fx/.8)
        self.fx[18:,:]+=.001*(1-np.tanh(self.load[18:].mean(1)-1))[:,None]*(1-shock['budget'][18:,None])
        return spending,tax_credit,paid

    def _accounts(self,grants,spending,tax_credit,paid):
        return fiscal.accounts(self,grants,spending,tax_credit,paid)
    def replace(self,r,reason):
        require(reason in ['resignation','term','loss_of_trust','leadership'],'Основание смены')
        if reason=='loss_of_trust':require(self.violations[r]>=2 and self.audit[r]>.65,'Нет подтверждённых материалов проверки')
        self.office[r]+=1; self.term[r]=0; self.acting[r]=int(reason!='term')
        self.quality[r]=max(.3,self.quality[r]-.035)
        self.notices.append(dict(region=int(r),event=reason,acting=bool(self.acting[r]),appeal=reason=='loss_of_trust',
             outgoing_office=int(self.office[r]-1),audit_at_decision=float(self.audit[r]),findings=int(self.violations[r])))
        # Материалы об ответственности конкретного руководителя не наследуются преемником.
        self.plan_history[r]=0.
        self.audit[r]=0.
        self.violations[r]=0
    def _institutions(self,shock,coord,orders):
        self.acting.fill(0); self.term+=1
        self.petitions=np.clip(.76*self.petitions+.14*np.maximum(0,self.load[:18].mean(1)-.84)+.08*self.unemployment[:18]+.06*shock['disaster'][:18],0,1)
        # 16 групп имеют разную чувствительность к благополучию и дефициту услуг.
        self.social=.79*self.social+.21*(.5+.46*self.score()[:,np.arange(16)%8])
        self.trust=np.clip(.89*self.trust+.11*(self.social.mean(1)+.14-self.petitions),.1,.95)
        self.quality=np.clip(.85*self.quality+.15*(.67+.1*coord+self.fx[:18,11]-.14*shock['reform'][:18]-.2*self.petitions),.3,.99)
        flagged=(self.rng.random(18)<(.023*(1-self.quality)+.065*shock['law'][:18]))
        checked=self.rng.random(18)<(.27+.27*coord+.24*self.petitions)
        checked |= governance.inspection_scope(self,orders)
        self.inspector_report=np.stack([checked.astype(float),(checked&flagged).astype(float),self.petitions],1)
        self.audit=np.where(np.isin(np.arange(18),orders.get("remove",[])),self.audit,np.where(checked,np.where(flagged,.92,.19),self.audit*.84))
        self.violations+=flagged&checked
        for r in range(18):
            if r in orders.get('resign',[]):self.replace(r,'resignation')
            elif r in orders.get('remove',[]):self.replace(r,'loss_of_trust');self.violations[r]=0
            elif self.term[r]>=5:self.replace(r,'term')
            elif shock['leadership'][r]:self.replace(r,'leadership')
            elif r in orders.get('warn',[]):
                self.notices.append(dict(region=r,event='warning' if self.violations[r]==1 else 'reprimand',appeal=True))
        self.reported=.23*self.reported+.77*self.score()+self.rng.normal(size=(18,8))*(.03-.014*coord[:,None])
    def advance(self,manual=None,proposal=None,scale_idx=None,strategic=None,senior=None,orders=None,allocation=None):
        before=self.score(); orders=orders or {}
        self.notices=[]
        if senior is not None:self.senior=np.asarray(senior,int).copy()
        else:self.senior=np.array([0,2,3,2,3,2,2,3,2,2,2])
        for i,v in orders.get('federal',{}).items():self.senior[int(i)]=v
        choice=np.where((self.mode==2).any(1),strategic[:,1],1) if strategic is not None else 1
        self.regimes=.65*self.regimes+.35*(.55+.21*choice)
        coord=np.clip(.18+self.senior[2]/22+self.senior[3]/21+.22*self.petitions+.06*self.s['cooperate'],0,1)
        self.relations*=.78
        if self.s['cooperate']>0:
            self.relations=np.maximum(self.relations,.2*(population.KM[:18,:18]<180))
            np.fill_diagonal(self.relations,0)
        for i,j in orders.get('agreements',[]): self.relations[i,j]=self.relations[j,i]=1.
        coord=governance.prepare(self,orders,coord)
        plans=self.plan(manual,proposal,scale_idx,strategic,allocation)
        self.plan_history[:,1:]=self.plan_history[:,:-1].copy()
        self.plan_history[:,0]=0.
        if strategic is not None:
            adaptive=(self.mode==2).any(1)
            self.priority[adaptive]=strategic[adaptive,0]
            self.plan_history[adaptive,0]=np.eye(8)[self.priority[adaptive]]
        elif allocation is not None:
            self.plan_history[:,0]=allocation
        grants=self._approve(plans,coord)
        self.executed=[(p['r'],p['j'],p['scale']) for p in plans if (p['r'],p['j']) not in self.rejected]
        shock=events(self,self.rng)
        self.shocks={k:np.flatnonzero(v).tolist() for k,v in shock.items() if v.any()}
        self.tempo+=.015*shock['wave']
        self.fx[18:,7]+=.0006*self.senior[4:11]
        spending,tax_credit,paid=self._execute(shock,coord)
        self._accounts(grants,spending,tax_credit,paid)
        economy.cycle(self,self.s,governance.economy_inputs(self,shock),self.rng)
        population.transition(self,self.s,shock,self.rng)
        local.transition(self)
        self._institutions(shock,coord,orders)
        governance.finish(self,orders,shock)
        self.year+=1;self._budget()
        after=self.score()
        self.components=(after-before)+.045*after
        raw=(self.weights*self.components).sum(1)
        external=population.norm(self.links[:18,:18])@raw
        reward=.76*raw+.16*external+.08*raw.mean()-.01*np.maximum(0,self.debt/self.revenue-.4)-.006*self.audit-.002*spending/self.revenue
        require(len(self.queue)==len({p['id'] for p in self.queue}),'Повтор идентификатора проекта')
        require(np.isfinite(reward).all() and all(np.isfinite(v).all() for v in vars(self).values() if isinstance(v,np.ndarray)),'Нечисловое состояние')
        return reward
    def terminal(self):
        return (.035*np.tanh(np.log(self.capital[:18].sum(1)/self.base_capital[:18].sum(1)))-
            .025*self.debt/self.revenue+.04*(self.age[:18,:,:18].sum((1,2))/self.pop[:18]-.18))
    def record(self,r):
        return dict(year=self.year,region=int(r),name=self.names[r],population=self.pop[r],births=self.births[r],
            deaths=self.deaths[r],net=self.net[r],tfr=self.tfr[r],life=self.lifespan[r],salary=self.wage[r],
            grp=self.grp[r],unemployment=self.unemployment[r],debt=self.debt[r],cash=self.cash[r],
            free=self.free[r],committed=self.committed[r],office=int(self.office[r]),prices=self.price,regional_prices=(self.regional_price[r] if hasattr(self,'regional_price') else self.price),
            projects=sum(p['r']==r for p in self.queue))
