"""Экономика в рублях базового года и индексах номинальных цен."""
import numpy as np

from .common import require
from .population import KM, choice, norm

SECTORS = ['АПК', 'добыча', 'обработка', 'энергетика и ЖКХ', 'строительство',
           'торговля и услуги', 'логистика', 'ИТ и связь', 'финансы',
           'образование и наука', 'медицина', 'управление']
INFRA = ['жильё', 'детские сады', 'школы', 'СПО', 'вузы', 'общежития',
         'медицина', 'дороги', 'транспорт', 'энергия', 'ЖКХ']
BUSINESSES = ['МСП', 'крупный бизнес', 'инвесторы']

# Структурная калибровка. Столбцы — выпускающие отрасли, строки — их поставщики.
# Национальные и региональные таблицы использования отсутствуют во входном наборе.
_INPUT_WEIGHTS = np.array([
    [4, 0, 3, 0, 0, 3, 0, 0, 0, 1, 0, 0],
    [0, 2, 4, 5, 1, 0, 1, 0, 0, 0, 0, 0],
    [5, 6, 8, 3, 9, 5, 5, 5, 2, 3, 7, 3],
    [4, 5, 5, 3, 3, 3, 5, 4, 2, 4, 4, 4],
    [1, 2, 1, 3, 2, 2, 2, 2, 2, 2, 2, 2],
    [3, 3, 3, 3, 3, 4, 3, 2, 4, 4, 5, 4],
    [4, 4, 4, 2, 3, 5, 2, 2, 1, 1, 1, 1],
    [1, 1, 2, 2, 1, 3, 2, 5, 6, 4, 3, 5],
    [2, 2, 2, 1, 2, 2, 2, 2, 4, 1, 1, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
], dtype=float)
VA_SHARE = np.array([.47, .61, .35, .50, .41, .67, .49, .63, .67, .77, .70, .77])
INPUTS = _INPUT_WEIGHTS / _INPUT_WEIGHTS.sum(0) * (1 - VA_SHARE)
SKILL_NEED = np.array([.22, .31, .36, .38, .28, .24, .31, .72, .61, .72, .68, .44])
_INFRA_SECTOR = np.array([4, 9, 9, 9, 9, 9, 10, 6, 6, 3, 3])
_RETIREMENT = np.array([.011, .025, .02, .025, .02, .022, .035, .025, .045, .02, .026])


def needs(w):
    a = w.age.sum(1)
    n = w.pop
    return np.stack([n*28, a[:, 1:7].sum(1)*.76, a[:, 7:18].sum(1),
        a[:, 16:21].sum(1)*.36, a[:, 17:24].sum(1)*.42, w.students*.16,
        n*.028, n*.004, n/28000, n*.002, n*.003], axis=1).clip(.01)


def initialize(w, d):
    share = np.array([.055, .052, .17, .055, .07, .18, .079, .047, .09, .06, .062, .08])
    w.shares = np.tile(share, (25, 1))
    w.shares[17] *= [.05, .1, .57, .85, .85, 1.3, 1, 1.8, 2, 1, 1, 1]
    w.shares = norm(w.shares)
    w.output = w.grp[:, None]*w.shares
    w.capital = w.output*2.7
    w.base_capital = w.capital.copy()
    w.work0 = np.asarray(d.get('employment', w.age[:, :, 18:63].sum((1, 2))*.83), float)
    w.productivity = np.ones_like(w.output)
    w.infra = needs(w)*np.clip(.95+.12*np.log(w.wage/np.median(w.wage)), .7, 1.18)[:, None]
    w.load = needs(w)/w.infra
    w.new_places = np.zeros_like(w.infra)
    w.jobs = w.work0[:, None]*w.shares
    w.automation = np.full(25, .07)
    w.skilled = np.full(25, .36)
    w.commute = np.zeros((25, 25))
    w.inflation = .045
    w.price = 1.
    w.investment = np.zeros_like(w.capital)
    w.business = np.ones((25, 3))
    w.base_grp = w.grp.copy()
    w.staff = np.zeros(25)
    w.training = np.zeros((25, 3))
    w.uplift = np.zeros(25)
    w.deflator = 1.
    _initialize_details(w)


def _potential_workers(w):
    # Возраст 65/60 к завершению переходного периода, с отдельным участием старших.
    # Порог и участие в прогнозе — сценарные параметры. Досрочные пенсии агрегированы.
    year = w.year+1
    retirement_m, retirement_f = (65, 60) if year >= 2028 else (64, 59)
    if year < 2026:
        shift = np.clip((year-2018)//2, 0, 3)
        retirement_m, retirement_f = 60+shift, 55+shift
    a = w.age
    working = a[:, 0, 18:retirement_m].sum(1) + a[:, 1, 18:retirement_f].sum(1)
    older = (a[:, 0, retirement_m:75].sum(1) + a[:, 1, retirement_f:70].sum(1))
    return working, older


def _initialize_details(w):
    working, older = _potential_workers(w)
    w.labor_force = w.work0 / (1 - w.unemployment.clip(0, .8))
    w.labor_participation = w.labor_force / (working+.16*older).clip(1)
    w.gross_output = w.output / VA_SHARE
    _industry_accounts(w, w.gross_output)
    w.regional_price = np.full(25, w.price)
    w.regional_inflation = np.full(25, w.inflation)
    w.business_rate = np.full(25, .045+w.inflation)
    w.regional_cost_pressure = np.ones((25, 2))
    w.job_openings = w.jobs / (1-w.vacancy.clip(0, .8))[:, None]
    w.job_wage = np.broadcast_to(w.wage[:, None], w.jobs.shape).copy()
    w.remote_workers = np.zeros(25)
    w.labor_available = w.labor_force.copy()
    w.infrastructure_hours = np.ones_like(w.infra)
    w.infrastructure_effective = w.infra.copy()


def _industry_accounts(w, gross):
    intermediate = gross @ INPUTS.T
    local_delivery = np.minimum(gross, intermediate)
    spare = gross - local_delivery
    deficit = intermediate - local_delivery
    internal = np.minimum(spare.sum(0), deficit.sum(0))
    origins = spare / spare.sum(0).clip(1e-10)
    destinations = deficit / deficit.sum(0).clip(1e-10)
    outbound = origins*internal
    w.trade_flows = outbound @ destinations.T
    w.intermediate_import = np.maximum(0, deficit-destinations*internal)
    w.final_supply = np.maximum(0, spare-outbound)
    w.intermediate = intermediate
    w.gross_output = gross
    w.nonmarket_value_added = w.output[:, 9:].sum(1)
    require(np.allclose(gross.sum(1), w.output.sum(1)+intermediate.sum(1)),
            'Выпуск, добавленная стоимость и промежуточное потребление')
    require(np.allclose(intermediate.sum(1), local_delivery.sum(1)+w.trade_flows.sum(0)
                        +w.intermediate_import.sum(1)),
            'Баланс поставок промежуточной продукции')
    require(np.allclose(gross.sum(1), local_delivery.sum(1)+w.trade_flows.sum(1)+
                        w.final_supply.sum(1)), 'Распределение выпуска по видам использования')


def _match_labor(w, s, shock):
    working, older = _potential_workers(w)
    labor = (working+.16*older)*w.labor_participation*(1-.035*shock['epidemic'])
    labor *= np.clip(1-.015*np.maximum(w.load[:, 1]-1, 0)+.06*w.fx[:, 2]+.025*w.fx[:, 0], .83, 1.05)
    w.labor_force = labor
    w.remote_workers = np.minimum(labor, working*np.minimum(.11, .018+.15*w.automation))
    travel = np.minimum(.045*labor, .035*working)*(1-w.remote_workers/labor.clip(1))
    attractiveness = np.log(w.wage.clip(1)) - np.log(w.regional_price/w.price)
    utility = -KM/65 + .35*attractiveness
    np.fill_diagonal(utility, -1e6)
    w.commute = choice(utility)*travel[:, None]
    available = labor+w.commute.sum(0)-w.commute.sum(1)
    w.labor_available = available
    w.training = np.roll(w.training, 1, axis=1)
    w.training[:, 0] = np.maximum(0, w.fx[:, 3]*.04+w.fx[:, 2]*.03)
    base_training = .36+.12*(w.automation-.07)
    w.skilled = np.clip(.965*w.skilled+.035*base_training+w.training[:, -1], .2, .72)
    w.automation = np.clip(w.automation+.004*s['auto']+.01*w.fx[:, 9]+.025*shock['tech']-.007*w.automation, 0, .92)
    target = (w.work0/(1-.04)*(w.grp/w.base_grp)**.26*(w.pop/w.basepop)**.69)[:, None]*w.shares
    target *= np.clip(1+w.fx[:, 5]-.055*w.automation-.04*shock['recession'], .72, 1.4)[:, None]
    target[:, [4, 9, 10]] += w.staff[:, None]*[.25, .35, .4]
    skill_demand = target*np.minimum(.91, SKILL_NEED+.1*w.automation[:, None])
    demand = np.stack((target-skill_demand, skill_demand), axis=2)
    skill_share = np.stack((1-w.skilled, w.skilled), axis=1)
    commuters = w.commute.sum(1)
    supply = (labor-commuters)[:, None]*skill_share+w.commute.T@skill_share
    employed = demand*np.minimum(1, supply/demand.sum(1).clip(1.))[:, None, :]
    w.jobs = employed.sum(2)
    w.remote_workers *= w.jobs.sum(1)/available.clip(1)
    w.job_openings = target
    w.unemployment = np.maximum(0, available-w.jobs.sum(1))/available.clip(1)
    w.vacancy = np.maximum(0, target-w.jobs).sum(1)/target.sum(1).clip(1)
    w.skill_employment = employed
    w.skill_supply = supply
    require((employed<=demand+1e-6).all() and (employed.sum(1)<=supply+1e-6).all()
            and np.allclose(supply.sum(0), labor@skill_share)
            and np.allclose(supply.sum(1), available), 'Баланс рынка труда')


def _infrastructure(w, shock):
    retired = w.infra*_RETIREMENT
    renewal = retired*np.clip(.96+w.fx[:, 4]-.14*shock['budget'], .6, 1.15)[:, None]
    current = w.infra-retired+renewal+w.new_places
    staff_ratio = (w.jobs/w.job_openings.clip(.001)).clip(.02, 1)
    operations = np.clip(.98+.3*w.fx[:, 4]-.13*shock['budget']-.19*shock['disaster'], .45, 1)
    w.infrastructure_hours = np.broadcast_to(operations[:, None], w.infra.shape).copy()
    w.infrastructure_effective = current*staff_ratio[:, _INFRA_SECTOR]*w.infrastructure_hours
    w.load = needs(w)/w.infrastructure_effective.clip(.001)
    w.infra = current
    w.new_places.fill(0)


def _production(w, shock, rng):
    credit = np.clip(.045+w.regional_inflation+.035*shock['budget'], .025, .35)
    market_growth = (w.grp/w.base_grp/(w.pop/w.basepop))**.1-1
    shortfall = w.vacancy
    # Для трёх групп различаются каналы реакции на кредит, спрос и доступность кадров.
    stimulus = w.fx[:, [5, 9, 7]] + market_growth[:, None]*[.25, .16, .23]
    stimulus += shock['trade'][:, None]*[.03, .1, .09]
    stimulus -= shock['recession'][:, None]*[.14, .06, .13]
    stimulus -= credit[:, None]*[.75, .40, 1.20] + shortfall[:, None]*[.16, .13, .07]
    w.business = .82*w.business + .18*(1+stimulus).clip(.4, 1.65)
    w.business_rate = credit
    savings = .15+w.business @ np.array([.02, .025, .025])
    w.investment = w.output*savings[:, None]+w.uplift[:, None]*w.shares
    w.uplift.fill(0)
    w.capital = .93*w.capital+w.investment
    growth = .002+.006*w.automation+.015*w.fx[:, 9]+.012*w.fx[:, 3]+.009*w.fx[:, 5]
    growth += .02*shock['tech']-.01*shock['energy']+rng.normal(0, .004, 25)
    w.productivity *= np.exp(growth.clip(-.03, .045))[:, None]
    k = w.capital/w.base_capital
    l = w.jobs/np.maximum(1, w.work0[:, None]*w.shares)
    base = w.base_grp[:, None]*w.shares
    potential = base*w.productivity*k**.34*l**.66
    potential[:, 9:] = base[:, 9:]*l[:, 9:]*w.productivity[:, 9:]**.45
    demand = w.output*(1.053-.065*shock['recession']+.035*shock['trade'])[:, None]
    demand[:, 9:] = base[:, 9:]*(w.pop/w.basepop)[:, None]*w.productivity[:, 9:]**.45
    capacity = w.output*(1.08-.09*shock['energy']-.04*shock['disaster'])[:, None]
    desired = np.minimum(np.minimum(potential, demand), capacity)
    gross = (.5*w.output+.5*desired)/VA_SHARE
    # Пропорциональное нормирование спроса при временном дефиците видов сырья.
    # Предложение оценено по прошлогоднему выпуску и сценарию поставок.
    import_headroom = w.intermediate_import.sum(0)*1.12 + .05*w.gross_output.sum(0)
    disruption = np.stack([1-.04*shock['disaster']]*12, axis=1)
    disruption[:, 1] -= .16*shock['energy']
    disruption[:, 2] -= .11*shock['energy']
    disruption[:, 3] -= .22*shock['energy']
    supply = (w.gross_output*disruption).sum(0)+import_headroom
    ratios = np.minimum(1, supply/(gross.sum(0)@INPUTS.T).clip(1))
    bottleneck = np.where(INPUTS>0, ratios[:, None], 1).min(0)
    gross *= bottleneck
    w.output = gross*VA_SHARE
    w.grp = w.output.sum(1)
    _industry_accounts(w, gross)


def cycle(w, s, shock, rng):
    if not hasattr(w, 'labor_participation'):
        _initialize_details(w)
    _match_labor(w, s, shock)
    _infrastructure(w, shock)
    _production(w, shock, rng)
    productivity_per_person = w.grp/w.base_grp/(w.pop/w.basepop)
    w.wage *= np.clip(productivity_per_person**.35*(w.base_wage/w.wage)**.35*
                      (1+.04*w.vacancy-.025*w.unemployment), .94, 1.075)
    sector_pressure = (w.job_openings-w.jobs)/w.job_openings.clip(1)
    w.job_wage = w.wage[:, None]*(1+.25*(SKILL_NEED-.36)+.18*(sector_pressure-w.vacancy[:, None]))
    w.regional_inflation = np.clip(.7*w.regional_inflation+.3*(.04+.12*shock['inflation']+
                                .03*w.vacancy+.025*shock['energy']+.012*shock['disaster']), .005, .24)
    w.inflation = float(np.average(w.regional_inflation, weights=w.pop))
    w.regional_price *= 1+w.regional_inflation
    w.price *= 1+w.inflation
    w.deflator = w.price
    shortage = np.maximum(0, w.load[:, 0]-1)
    pressures = np.stack((.07*shock['energy']+.05*shock['disaster']+.035*shortage,
                          .09*shock['trade']+.055*shock['energy']), axis=1)
    w.regional_cost_pressure = (.72*w.regional_cost_pressure+.28*(1+pressures)).clip(.85, 1.6)
    real_wage = w.wage/w.regional_price
    w.retention = np.clip(w.retention*.96+.04*(.53+.12*np.log(real_wage/real_wage.mean())+
                          .2*w.fx[:, 3]+.4*w.fx[:, 6]), .18, .92)
