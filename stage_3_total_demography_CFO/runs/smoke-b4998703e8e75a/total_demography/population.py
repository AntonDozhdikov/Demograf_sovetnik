"""Годовые переходы на взвешенных когортах. События в ожидаемых числах человек."""
import numpy as np
from .common import require
A=np.arange(111)
# Центры регионов и условные транспортные центры агрегатов. Координаты округлены.
COORDS=np.array([[50.6,36.6],[53.2,34.4],[56.1,40.4],[51.7,39.2],[57,41],[54.5,36.3],
 [57.8,40.9],[51.7,36.2],[52.6,39.6],[55.83,37.3],[53,36.1],[54.6,39.7],[54.8,32],
 [52.7,41.4],[56.9,35.9],[54.2,37.6],[57.6,39.9],[55.75,37.62],[59.9,30.3],[47.2,39.7],
 [44,43],[56.3,44],[56.8,60.6],[55,82.9],[43.1,131.9]])
dist=COORDS[:,None]-COORDS[None]
KM=np.hypot(dist[:,:,0]*111,dist[:,:,1]*65)
def norm(x): return x/np.maximum(x.sum(-1,keepdims=True),1.e-12)
def choice(u):
    v=u.copy()
    np.fill_diagonal(v,-np.inf)
    return norm(np.exp(v-v.max(1,keepdims=True)))
def reconstruct(pop):
    survival=np.exp(-.002*A-.000050*np.exp(A/8.1))
    base=np.array([survival*np.exp(-.0038*A),survival*1.01])
    return pop[:,None,None]*base/base.sum()
def _age_profiles(w):
    age = A[None, None, :]
    student = np.broadcast_to(.53 * ((age >= 17) & (age <= 24)), w.age.shape)
    work = ((age >= 18) & (age < 65)) + .16 * ((age >= 65) & (age < 75))
    employee = work * (.87 - .58 * student) * (1 - w.unemployment[:, None, None])
    graduate = (age >= 21) * np.clip(.28 + .07 * np.log(w.wage / 50000), .12, .7)[:, None, None]
    housing = np.clip(.7 + .05 * np.log(w.wage / np.median(w.wage)), .5, .82)[:, None, None]
    migrant = np.clip(.08 + w.net / w.pop, .02, .16)[:, None, None]
    return {k: np.broadcast_to(v, w.age.shape).copy() for k, v in dict(
        student=student, employee=employee, graduate=graduate, housing=housing,
        health=1 - age / 170, migrant=migrant, international=.24 * migrant,
        forced=.04 * migrant, entrepreneur=.08 * employee, investor=.018 * employee).items()}


def _initialize_profiles(w, employment=None):
    """Аналитическая синтетическая популяция с заданными возрастными маргиналами."""
    w.profiles = _age_profiles(w)
    if employment is not None:
        p = w.profiles['employee']
        target = np.broadcast_to(np.asarray(employment, float), (25,))
        lo, hi = np.zeros(25), np.full(25, 16.)
        for _ in range(36):
            mid = (lo + hi) / 2
            prob = np.minimum(.995, mid[:, None, None] * p)
            below = (prob * w.age).sum((1, 2)) < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        w.profiles['employee'] = prob
        w.profiles['entrepreneur'] = .08*prob
        w.profiles['investor'] = .018*prob
    # Пуассоновская аппроксимация распределения 0, 1, 2 и 3+ детей к данному возрасту.
    lam = 1.65 * np.clip((A - 18) / 24, 0, 1)
    first = np.exp(-lam)
    shares = np.stack([first, first * lam, first * lam**2 / 2], axis=-1)
    shares = np.column_stack([shares, np.maximum(0, 1 - shares.sum(1))])
    w.parenthood = w.age[:, 1, :, None] * shares
    w.parity_reference = np.maximum(.06, np.column_stack([shares[:, :2], shares[:, 2:].sum(1)]).T)
    w.students = (w.age * w.profiles['student']).sum((1, 2))


def households(w, n, seed):
    """Воспроизводимая взвешенная выборка текущего синтетического населения."""
    rng = np.random.default_rng(seed)
    q = w.age.reshape(-1)
    nz = np.flatnonzero(q > 0)
    n = max(n, len(nz))
    i = np.r_[nz, rng.choice(len(q), size=n-len(nz), p=q/q.sum())]
    r = i//222
    sex = (i//111)%2
    age = i%111
    weight = q[i]/np.bincount(i,minlength=len(q))[i]
    profiles = w.profiles
    z = {key: rng.random(n) < profiles[key].reshape(-1)[i]
         for key in ('student', 'employee', 'graduate', 'housing', 'health', 'migrant')}
    parity_mass = w.parenthood[r, age].copy()
    parity_mass[:,0] += parity_mass.sum(1) == 0
    parity = norm(parity_mass)
    family = (rng.random(n)[:, None] > parity[:, :3].cumsum(1)).sum(1)
    entrepreneur = z['employee'] & (rng.random(n) < profiles['entrepreneur'].reshape(-1)[i]
                                     / profiles['employee'].reshape(-1)[i].clip(1.e-12))
    investor = z['employee'] & (rng.random(n) < profiles['investor'].reshape(-1)[i]
                               / profiles['employee'].reshape(-1)[i].clip(1.e-12))
    occupations = norm(w.jobs).cumsum(1)
    occupation = np.minimum(12, 1 + (rng.random(n)[:,None] > occupations[r]).sum(1))
    working_wage = w.wage[r] * np.where(z['employee'], 1 + .18*z['graduate'] + .2*entrepreneur + .8*investor, .44)
    income = working_wage * rng.lognormal(-.12, .48, n)
    migration_prob = profiles['migrant'].reshape(-1)[i].clip(1.e-12)
    z.update(region=r,sex=sex,age=age,weight=weight,children=family,
           profession=np.where(z['employee'],occupation,0),income=income,
           international=z['migrant'] & (rng.random(n)<profiles['international'].reshape(-1)[i]/migration_prob),
           forced=z['migrant'] & (rng.random(n)<profiles['forced'].reshape(-1)[i]/migration_prob),
           entrepreneur=entrepreneur,investor=investor)
    require(np.allclose(np.bincount(i,weight,minlength=len(q)),q),'Нарушена калибровка весов')
    return z


def initialize(w,d):
    w.age=np.array(d['age_sex'],float,copy=True) if 'age_sex' in d else reconstruct(w.pop)
    require(w.age.shape==(25,2,111) and (w.age>=0).all() and np.allclose(w.age.sum((1,2)),w.pop,rtol=.0002),'Пол и возраст')
    w.age*= (w.pop/w.age.sum((1,2)))[:,None,None]
    w.base_wage=w.wage.copy()
    w.basepop=w.pop.copy()
    risk=.00022+np.exp((A-92)/10)*.21
    risk[0]=.004
    risk=np.stack([risk*1.36+.0018*np.exp(-((A-55)/15)**2),risk*.76])
    # Подбор множителя так, чтобы сумма ожидаемых смертей воспроизводила базовый год.
    lo=np.zeros(25); hi=np.full(25,60.)
    for _ in range(32):
        mid=(lo+hi)/2
        n=(w.age*np.minimum(mid[:,None,None]*risk,.88)).sum((1,2))
        lo=np.where(n<w.deaths,mid,lo); hi=np.where(n>=w.deaths,mid,hi)
    w.risk=mid[:,None,None]*risk
    w.parity=norm(np.exp(-.5*((A[None]-np.array([26,30,33])[:,None])/5.4)**2)*((A>=15)&(A<=49)))
    w.split=np.array([.46,.36,.18])
    w.tfr0=w.births/np.maximum(w.age[:,1]@(w.split@w.parity),1.)
    # Калибровка внутригрупповой формы: известные СКР и ОПЖ, сохранение
    # сумм по полу и укрупнённому возрасту. Допустимые границы явно ограничены.
    if d.get('tfr') is not None and np.isfinite(np.asarray(d['tfr'],float)).all():
        w.tfr0=np.array(d['tfr'],float)
        a=w.age[:,1,16:55]; mass=a.sum(1,keepdims=True)
        lo=np.full(25,-3.);hi=np.full(25,3.)
        curve=w.split@w.parity
        for _ in range(20):
            mid=(lo+hi)/2
            prob=norm(a*np.exp(15*curve[16:55]*mid[:,None]))*mass
            error=prob@curve[16:55]+w.age[:,1,15]*curve[15]-w.births/w.tfr0
            lo=np.where(error<0,mid,lo);hi=np.where(error>=0,mid,hi)
        a[:]=prob
    if d.get('life_expectancy') is not None and np.isfinite(np.asarray(d['life_expectancy'],float)).all():
        lo=np.full(25,.001);hi=np.full(25,40.)
        for _ in range(24):
            mid=(lo+hi)/2
            q=np.minimum(.88,risk*mid[:,None,None])
            error=life(q)-np.array(d['life_expectancy'])
            lo=np.where(error>0,mid,lo);hi=np.where(error<=0,mid,hi)
        w.risk=risk*mid[:,None,None]
        tail=w.age[:,:,63:];mass=tail.sum(2,keepdims=True)
        lo=np.full(25,-.28);hi=np.full(25,.14)
        for _ in range(23):
            mid=(lo+hi)/2
            prob=norm(tail*np.exp(mid[:,None,None]*np.arange(48)))*mass
            error=(w.age[:,:,:63]*q[:,:,:63]).sum((1,2))+(prob*q[:,:,63:]).sum((1,2))-w.deaths
            lo=np.where(error<0,mid,lo);hi=np.where(error>=0,mid,hi)
        tail[:]=prob
    w.calibration_error=dict(deaths=(w.age*np.minimum(w.risk,.88)).sum((1,2))-w.deaths,
        births=(w.age[:,1]@(w.split@w.parity))*w.tfr0-w.births)
    w.tfr=w.tfr0.copy()
    w.tempo=np.zeros(25)
    edu_od = d.get('edu_od')
    if edu_od is None or (d.get('edu_od_year') is not None and int(d['edu_od_year']) > w.year):
        edu_od = np.zeros((25, 25))
    w.od_prior = np.array(edu_od, float, copy=True)
    require(w.od_prior.shape==(25,25) and (w.od_prior>=0).all(),'OD образование')
    w.links=choice(-.82*np.log1p(KM/170)+.28*np.log(w.pop))
    w.od=np.zeros((25,25))
    _initialize_profiles(w, d.get('employment'))
    w.foreign=np.zeros(25)
    w.lifespan=life(np.minimum(w.risk,.88))
    w.moving=w.net/w.pop
    w.origin_year=w.year
    for key,default in [('mortality_trend',0),('fertility_trend',0),('uncertainty',.08),('migration_prior',0),('retention',.6)]:
        setattr(w,key,np.broadcast_to(np.asarray(d.get(key,default),float),(25,)).copy())

def life(q):
    l=np.concatenate([np.ones((25,2,1)),np.cumprod(1-q[:,:,:110],axis=2)],axis=2)
    return (((l[:,:,:-1]+l[:,:,1:])/2).sum(2)+l[:,:,110]/np.maximum(.05,q[:,:,110]))@np.array([.514,.486])

def _age_forward(values):
    result = np.zeros_like(values)
    result[..., 1:] = values[..., :-1]
    result[..., -1] += values[..., -1]
    return result


def _arrivals(routes, exits):
    """Столбцы маршрутов соответствуют паре (тип переезда, территория убытия)."""
    return (routes @ exits.reshape(routes.shape[1], -1)).reshape(exits.shape[1:])


def transition(w,s,shock,rng):
    a=w.age; n=w.pop
    if not hasattr(w, 'profiles'):  # Сохранения предыдущей версии состояния.
        _initialize_profiles(w)
    p = w.profiles
    elapsed=w.year-w.origin_year+1
    adoption=1-np.exp(-elapsed/60)
    age = A[None, None, :]
    service=np.minimum(1,1/w.load.clip(.1)).mean(1)
    pay=np.log(w.wage.clip(1)/w.wage.mean())
    rents=np.log(w.load[:,0].clip(.25,5))+.47*pay
    utility=.7*pay-.48*rents+.45*service+2*w.vacancy-2*w.unemployment+.44*w.migration_prior+1.6*w.fx[:,6]+.6*w.fx[:,7]-.5*shock['disaster']
    utility+=s['metro']*np.log(n/n.mean()).clip(-2,2)*.14
    u=utility[None]+.26*np.log(n)-.68*np.log1p(KM/180)+.25*np.log(1+w.links*70)
    education=choice(u+np.log1p(w.od_prior)*.58+1.2*w.fx[:,3]-.46*w.load[:,5])
    work=choice(u+1.6*w.vacancy+.55*w.fx[:,2])
    back=choice(.45*u+np.log1p(w.od_prior.T)+np.log1p(120*w.links.T))
    forced=choice(u-.7*shock['disaster'])
    temporary = choice(u + .85*w.vacancy + .3*adoption*w.automation - .18*np.log1p(KM/180))
    choices = np.stack([work, education, back, forced])
    routes = choices.transpose(2, 0, 1).reshape(25, -1)
    shape = (25, 1, 1)

    # Вступление и выпуск в той же когорте, перемещение после смены статуса.
    enroll = (.17 * (age == 17) + .21 * (age == 18) + .14 * (age == 19) + .045 * (age == 20))
    edu_access = np.clip(1 + .6*w.fx[:,3] - .15*(w.load[:,4] - 1), .5, 1.6).reshape(shape)
    entrants = (1 - p['student'] - p['graduate']).clip(0, 1) * enroll * edu_access
    graduates = p['student'] * np.where(age >= 25, 1., np.where(age >= 20, .29, .045))
    p['student'] = p['student'] + entrants - graduates
    p['graduate'] = (p['graduate'] + graduates).clip(0, 1)
    move_rate=np.clip(.012-.004*utility-.15*w.moving+.002*shock['migration'],.003,.028)
    mobility=(np.exp(-((A-27)/13)**2)+.18) * (
        1 + .48*(1-p['housing']) + .28*p['graduate'] - .31*p['employee']
        - .42*p['student'] + .18*p['migrant'] - .52*p['entrepreneur'] + .42*p['investor'])
    parent_share = w.parenthood[..., 1:].sum(-1) / a[:,1].clip(1.e-12)
    mobility[:,1] *= 1 - .25*parent_share
    scale = move_rate*n / (a*mobility).sum((1,2)).clip(1)
    labor_rate = mobility*scale.reshape(shape)
    student_rate = entrants * .27
    return_rate = graduates * (1-w.retention).reshape(shape) * (.08 + .42*p['migrant'])
    forced_rate = (.00025 + .013*shock['disaster']).reshape(shape) * (1 + p['forced'])
    rates = np.stack([labor_rate, student_rate, return_rate, forced_rate])
    rates *= np.minimum(1, .6/rates.sum(0).clip(1.e-12))
    exits = rates*a
    flow = choices*exits.sum((2,3))[:,:,None]
    w.od = flow.sum(0)
    arrived = _arrivals(routes, exits)
    internal = arrived-exits.sum(0)
    require(np.max(np.abs(internal.sum((1,2))-w.od.sum(0)+w.od.sum(1)))<1.e-5 and
            abs(internal.sum())<1.e-5,'Внутренний миграционный баланс')
    w.links=.88*w.links+.12*norm(w.od)

    # Внешний пул имеет единый предел; трудовые поездки и локальная смена жилья
    # учитываются отдельно от переселений.
    pool=n.sum()*.0028*s['international']*(1-.35*shock['migration'].mean())
    incoming=pool*norm(np.exp(np.clip(utility+.3*w.fx[:,6],-3,3))*n**.75)
    emigrant_rate=(.00135*(1+.2*shock['migration'])).reshape(shape) * (.8+.4*p['graduate']+.3*p['international'])
    emigrants=a*emigrant_rate
    immigration=incoming.reshape(shape)*norm(np.exp(-((A-28)/15)**2))[None,None,:]*np.array([.54,.46])[None,:,None]
    w.foreign=incoming-emigrants.sum((1,2))
    w.net=w.od.sum(0)-w.od.sum(1)+w.foreign
    w.flow_types=dict(labor=flow[0],education=flow[1],returning=flow[2],forced=flow[3],
       temporary=temporary*((a*p['employee']).sum((1,2))*(.008+.003*adoption))[:,None],
       commuting=w.commute,local=(a*(.012+.027*(1-p['housing']))).sum((1,2)),
       international_in=incoming,international_out=emigrants.sum((1,2)))
    b=a+internal+immigration-emigrants
    require(b.min()>=0,'Переезд сверх наличного населения')

    # Маргинальные состояния допускают пересечения: один человек в балансе
    # может одновременно работать, учиться и иметь детей.
    retained = 1 - rates.sum(0) - emigrant_rate
    basic = _age_profiles(w)
    forced_arrivals = (forced.T@exits[3].reshape(25,-1)).reshape(a.shape)
    counts = {}
    for key, share in p.items():
        mass = a*share
        moved = rates*mass
        if key == 'student':
            # У учебного переселения есть статус учащегося, у возврата выпускника — нет.
            moved[1] = exits[1]
            moved[2] = 0
        received = _arrivals(routes, moved)
        resident = mass - moved.sum(0) - emigrant_rate*mass
        if key == 'migrant':
            counts[key] = .94*resident + arrived + immigration
        elif key == 'forced':
            forced_before = (forced.T@moved[3].reshape(25,-1)).reshape(a.shape)
            counts[key] = .85*(resident+received-forced_before) + forced_arrivals
        elif key == 'international':
            counts[key] = .97*(resident+received) + immigration
        else:
            counts[key] = resident+received+immigration*basic[key]

    span=18*(1-np.exp(-elapsed/18))
    uncertainty=rng.normal(size=25)*w.uncertainty.clip(.005,.25)*.16
    health = counts['health']/b.clip(1.e-12)
    hazard=np.exp(span*w.mortality_trend-.23*adoption-.56*w.fx[:,1]-.12*w.fx[:,8]+.06*(w.load[:,6]-1).clip(-1,3)+.14*shock['epidemic']+uncertainty)
    q=np.minimum(.93,w.risk*hazard.reshape(shape)*np.exp(.85*(basic['health']-health)))
    dead=b*q
    w.deaths=dead.sum((1,2)); w.lifespan=life(q)

    # Семейный состав переезжает вместе с когортой. Рождения меняют очередность
    # в следующем году, положение открытой группы 110+ сохраняется.
    parent = w.parenthood
    incoming_parents = _arrivals(routes, rates[:,:,1,:,None]*parent)
    shares = parent/a[:,1,:,None].clip(1.e-12)
    parent = parent*retained[:,1,:,None]+incoming_parents+immigration[:,1,:,None]*shares
    parent[:,:,0] += b[:,1]-parent.sum(2)
    parent = np.maximum(parent,0)
    exposure = parent*(1-q[:,1,:,None]/2)
    eligible = np.stack([exposure[:,:,0],exposure[:,:,1],exposure[:,:,2:].sum(2)],axis=1)
    all_women = eligible.sum(1)
    family=.3*w.fx[:,0]+.10*w.fx[:,4]+.08*(service-.9)+.19*np.log(w.wage/w.base_wage)-.27*w.unemployment
    tempo=.055*np.tanh(5*family)
    quantum=np.clip(w.tfr0*np.exp(w.fertility_trend*span+family+uncertainty),.72,3.8)
    quantum=(1-.38*adoption)*quantum+.38*adoption*1.86
    support = np.exp(.37*(counts['housing'][:,1]/b[:,1].clip(1.e-12)-basic['housing'][:,1])
                     + .21*(health[:,1]-basic['health'][:,1])
                     + .18*(counts['employee'][:,1]/b[:,1].clip(1.e-12)-basic['employee'][:,1])
                     - .18*(w.load[:,1,None]-1).clip(0,2))
    max_rate = np.minimum(.38, (1-q[:,1])/(1-q[:,1]/2))
    asfr=np.minimum(max_rate[:,None,:], quantum[:,None,None]*w.split[None,:,None]*w.parity*
                    (1+(tempo-w.tempo)[:,None,None])*support[:,None,:]/w.parity_reference)
    w.tempo=tempo
    births = asfr*eligible
    w.births_order=births.sum(2)
    w.births=w.births_order.sum(1); w.tfr=(births.sum(1)/all_women.clip(1.e-12)).sum(1)
    parent *= 1-q[:,1,:,None]
    first_second_third = asfr.transpose(0,2,1) * exposure[:,:,:3]
    parent[:,:,:3] -= first_second_third
    parent[:,:,1:] += first_second_third
    w.parenthood = _age_forward(parent.transpose(0,2,1)).transpose(0,2,1)

    survivors=b-dead
    c=_age_forward(survivors)
    c[:,:,0]=w.births[:,None]*[.514,.486]
    w.parenthood[:,0,0] = c[:,1,0]
    # Изменения социального состояния постепенно реагируют на рынок и услуги;
    # образовательный статус переходит по когортам и сохраняется после выпуска.
    targets = dict(
        employee=np.clip(basic['employee']*(1-.55*counts['student']/b.clip(1.e-12))
                         + ((age>=18)&(age<65))*.12*w.fx[:,2].reshape(shape),0,1),
        housing=np.clip(basic['housing']+.18*w.fx[:,4].reshape(shape)-.18*(w.load[:,0]-1).reshape(shape),.2,.96),
        health=np.clip(basic['health']+.12*w.fx[:,1].reshape(shape)-.095*shock['epidemic'].reshape(shape)
                       -.035*(w.load[:,6]-1).reshape(shape),.1,.995))
    for key, rate in [('employee',.31),('housing',.12),('health',.22)]:
        counts[key] = (1-rate)*counts[key]+rate*b*targets[key]
    counts['entrepreneur'] = .86*counts['entrepreneur'] + .14*counts['employee']*.08*w.business[:,0].reshape(shape)
    counts['investor'] = .93*counts['investor'] + .07*counts['employee']*.018*w.business[:,2].reshape(shape)
    for key, count in counts.items():
        value = _age_forward(count*(1-q))/c.clip(1.e-12)
        value[:,:,0] = basic[key][:,:,0] if key in ('health','housing') else 0
        p[key] = value.clip(0,1)
    for key in ('international', 'forced'):
        p[key] = np.minimum(p[key], p['migrant'])
    for key in ('entrepreneur','investor'):
        p[key] = np.minimum(p[key], p['employee'])
    w.students = (p['student']*c).sum((1,2))
    w.age=c; w.pop=c.sum((1,2))
    w.pop_error=float(abs(w.pop-n-w.births+w.deaths-w.net).max())
    require(w.pop_error<1.e-4 and c.min()>=0 and np.allclose(w.parenthood.sum(2),c[:,1]),
            'Демографический баланс')
    w.moving=.8*w.moving+.2*w.net/w.pop
