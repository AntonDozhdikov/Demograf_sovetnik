"""Муниципальные доли. Суммы проектируются на региональный итог без вторичного счёта."""
import numpy as np
from .common import require


def totals(w,values):
    return np.bincount(w.muni_region,weights=values,minlength=18)


def shares(w,values):
    return values/totals(w,values)[w.muni_region].clip(1.e-12)


def initialize(w):
    # Возраст муниципальных данных может отличаться от года старта.
    w.muni_reference=w.muni_pop.copy()
    w.muni_pop=w.muni_share*w.pop[w.muni_region]
    w.muni_baseline=w.muni_share.copy()
    w.muni_moves=np.zeros_like(w.muni_pop)
    w.muni_jobs=w.muni_share*w.jobs.sum(1)[w.muni_region]
    w.muni_service=w.muni_share[:,None]*w.infrastructure_effective[w.muni_region]
    w.muni_expenses=np.zeros_like(w.muni_pop)
    w.access_gap=np.zeros(25)


def transition(w):
    if not w.muni_region.size:return
    r=w.muni_region
    # Гравитационное распределение внутри субъекта. Притяжение зависит от капитала
    # на жителя и от выбранного сценария концентрации. Региональный итог задан.
    intensity=np.log1p(w.muni_stock/w.muni_pop.clip(1)/100000.)
    relative=np.log((w.muni_baseline*w.muni_counts[r]).clip(.05,30.))
    attraction=(.12*intensity+.09*w.s['metro']*relative).clip(-1.,1.)
    destination=shares(w,w.muni_baseline*np.exp(attraction))
    previous=w.muni_share*w.pop[r]
    w.muni_share=shares(w,.965*w.muni_share+.035*destination)
    w.muni_pop=w.muni_share*w.pop[r]
    w.muni_moves=w.muni_pop-previous
    w.muni_jobs=shares(w,w.muni_share*np.exp(.6*attraction))*w.jobs.sum(1)[r]
    supply=shares(w,w.muni_baseline*np.exp(.25*intensity.clip(0,4)))
    w.muni_service=supply[:,None]*w.infrastructure_effective[r]
    w.muni_expenses=w.muni_share*w.ledger['municipal']['expenses'][r]
    w.access_gap[:18]=.5*totals(w,np.abs(supply-w.muni_share))
    ok=w.muni_counts>0
    for series,target in ((w.muni_pop,w.pop[:18]),(w.muni_jobs,w.jobs[:18].sum(1)),
                          (w.muni_expenses,w.ledger['municipal']['expenses'])):
        require(np.allclose(totals(w,series)[ok],target[ok],rtol=1.e-9,atol=.0001),'Нарушена муниципальная агрегация')
    require(np.max(np.abs(totals(w,w.muni_moves)))<.001,'Внутрирегиональный переезд не замкнут')


def observe(w,region,metadata):
    start=int(w.muni_counts[:region].sum())
    return [dict(index=i,source=item,population=w.muni_pop[j],internal_net=w.muni_moves[j],
                 jobs=w.muni_jobs[j],project_stock_rub=w.muni_stock[j],
                 expenses_rub=w.muni_expenses[j] if w.ledger else None,
                 effective_capacity=w.muni_service[j],evidence_type='scenario_allocation')
            for i,item in enumerate(metadata) for j in (start+i,)]
