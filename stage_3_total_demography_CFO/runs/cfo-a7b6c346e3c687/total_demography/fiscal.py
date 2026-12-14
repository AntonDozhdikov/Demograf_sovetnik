"""Сценарные бюджеты трёх уровней и исключение внутренних проводок.

На входе наблюдается консолидированный бюджет субъекта. Разделение доходов
по уровням и видам, трансферты, остатки и долг — структурная калибровка.
"""
import numpy as np

from .common import require

_LOCAL_SHARE = .052
_SUBVENTION_SHARE = .032
_EQUAL_SHARE = .025


def initialize(w, d):
    observed = np.asarray(d['revenue'], float)[:18].copy()
    expense = np.asarray(d.get('expenditure', d['revenue']), float)[:18].copy()
    # Наблюдаемые/восстановленные совокупные суммы сохраняются отдельно от регистров.
    observed = np.maximum(1., observed)
    expense = np.where(np.isfinite(expense) & (expense > 0), expense, observed)
    w.fiscal_anchor = dict(consolidated_revenue=observed, consolidated_expenditure=expense)
    own = observed.copy()
    for _ in range(10):
        own = observed-_equalization_gap(own, w.pop[:18])
    w.base_rev = own/(1+_LOCAL_SHARE+_SUBVENTION_SHARE+_EQUAL_SHARE)
    w.revenue = w.base_rev.copy()
    # Дефицит базового года наблюдается, но не переносится целиком на все будущие годы.
    w.fiscal_obligation_rate = (.866+.16*(expense/observed-1)).clip(.82, .882)


def _equalization_gap(revenue, population):
    reference = np.median(revenue/population.clip(1))
    return .035*np.maximum(0, reference*population-revenue)


def budget(w):
    # Ленивый импорт только констант каталога сохраняет единый контракт с quote/plan.
    from .core import GATES, MAX, MONEY, UNIT

    grp = w.grp[:18]/w.base_grp[:18]
    n = w.pop[:18]/w.basepop[:18]
    jobs = w.jobs[:18].sum(1)/w.work0[:18].clip(1)
    payroll = jobs*w.wage[:18]/w.base_wage[:18]
    # Разные эластичности налогов на труд, прочих налогов и неналоговых доходов.
    w.regional_tax = w.base_rev*(.34*payroll**.67*n**.10*grp**.23+.56*grp**.84*n**.16)
    w.regional_nontax = .10*w.base_rev*grp**.65*n**.35
    w.revenue = w.regional_tax+w.regional_nontax
    w.committed = np.zeros(18)
    for project in w.queue:
        w.committed[project['r']] += project['reserved']
    consolidated_own = w.revenue*(1+_LOCAL_SHARE+_SUBVENTION_SHARE+_EQUAL_SHARE)
    w.equal = _EQUAL_SHARE*w.revenue+_equalization_gap(consolidated_own, w.pop[:18])
    w.subventions = _SUBVENTION_SHARE*w.revenue
    regional_inflation = getattr(w, 'regional_inflation', np.full(25, w.inflation))[:18]
    w.due_interest = w.debt*(.025+regional_inflation*.45)
    w.mandatory = w.revenue*getattr(w, 'fiscal_obligation_rate', .866)+w.subventions
    w.municipal = .085*w.revenue
    w.repay = np.minimum(w.debt, .026*w.revenue)
    available = (w.cash+w.revenue+w.equal+w.subventions-w.mandatory-w.municipal-
                 w.due_interest-w.repay-w.committed-w.revenue*.014)
    w.free = available.clip(0, .107*w.revenue)
    relative_price = getattr(w, 'regional_price', np.full(25, w.price))[:18]/w.price
    w.factor = (w.wage[:18]/70000).clip(.35, 3.8)**.72*(1+.5*w.vacancy[:18])*relative_price**.25
    labor = getattr(w, 'labor_available', w.work0)[:18]
    w.staff_cap = np.maximum(4, .014*labor*(1-w.unemployment[:18]))
    w.fund = min(w.grp.sum()*.0018, w.revenue.sum()*.02)
    w.fed_permit = (w.quality>.38)
    w.prices = w.factor[:, None]*UNIT
    cost_basis = _price_basis()
    pressure = getattr(w, 'regional_cost_pressure', np.ones((25, 2)))[:18]
    w.prices[:, cost_basis[0]] *= pressure[:, [0]]
    w.prices[:, cost_basis[1]] *= pressure[:, [1]]
    w.prices[:, MONEY] = UNIT[MONEY]

    w.capacity = np.broadcast_to(MAX, (18, len(MAX))).copy()
    factors = dict(birth_1=w.births[:18]*.46, birth_2=w.births[:18]*.36,
        large_family=w.pop[:18]*.035, student=w.students[:18],
        student_family=w.students[:18]*.047, childcare=w.age[:18, :, 1:7].sum((1, 2)),
        care=w.age[:18, :, 65:].sum((1, 2)), medical_posts=w.work0[:18]*.002,
        teacher_posts=w.work0[:18]*.002, foreign_employment=w.pop[:18]*.004*w.s['international'],
        training=labor*(w.unemployment[:18]+.012))
    for gate, count in factors.items():
        mask = GATES==gate
        w.capacity[:, mask] = np.minimum(w.capacity[:, mask], np.floor(count)[:, None])
    permits = ['sites', 'investment_contract', 'industry_partners', 'environmental_permit', 'aviation_clearance']
    w.capacity[np.ix_(w.quality<.46, np.isin(GATES, permits))] = 0.
    w.capacity[np.ix_(w.business[:18, 2]<.65, GATES=='finance_intermediary')] = 0.


def _price_basis():
    from .registry import ACTIONS

    basis = np.array([a['price_basis']['id'] for a in ACTIONS])
    return np.isin(basis, ['build', 'cofinance']), basis=='equipment'


def _register(start, debt, tax, nontax, transfers_in, operating, transfers_out, projects,
              interest, repay, foregone=0.):
    revenue = tax+nontax+transfers_in
    expenses = operating+transfers_out+projects+interest
    borrow = np.maximum(0, expenses+repay-revenue-start)
    cash = start+revenue-expenses+borrow-repay
    closing_debt = debt+borrow-repay
    return dict(start=start, debt_start=debt, tax=tax, nontax=nontax,
                transfers_in=transfers_in, transfers_out=transfers_out,
                operating=operating, interest=interest, projects=projects,
                revenue=revenue, expenses=expenses, repay=repay, borrow=borrow,
                other_financing=np.zeros_like(revenue), cash=cash, debt=closing_debt,
                foregone=foregone)


def _validate(ledger):
    scale = np.maximum(1, ledger['revenue'])
    cash_error = (ledger['cash']-ledger['start']-ledger['revenue']+ledger['expenses']-
                  ledger['borrow']+ledger['repay']-ledger['other_financing'])
    debt_error = ledger['debt']-ledger['debt_start']-ledger['borrow']+ledger['repay']
    error = float(np.max(np.maximum(abs(cash_error), abs(debt_error))/scale))
    require(error<1e-9 and np.all(ledger['cash']>=-.1) and np.all(ledger['debt']>=-.1),
            'Баланс денежных средств и долга')
    return error


def accounts(w, grants, spending, tax_credit, paid):
    require(grants.shape==(18, 3) and np.all(grants>=0) and grants.sum()<=w.fund+1e-4 and
            np.all(spending>=-.01) and np.all(tax_credit>=0) and
            paid.shape==(18, 18) and np.all(paid>=0) and not np.diag(paid).any(),
            'Недопустимая бюджетная проводка')
    support = w.equal+w.subventions+grants.sum(1)
    joint_in, joint_out = paid.sum(1), paid.sum(0)
    # _execute возвращает чистые расходы после возмещений между субъектами.
    # Возвращаем валовую стоимость проектов и показываем оба плеча отдельно.
    project_cost = spending+joint_in-joint_out
    require(np.all(project_cost>=-.01), 'Отрицательные расходы по проектам')
    tax = getattr(w, 'regional_tax', w.revenue*.90)
    nontax = getattr(w, 'regional_nontax', w.revenue*.10)
    require(np.all(tax_credit<=tax), 'Налоговая льгота превышает налоговые поступления')
    regional = _register(w.cash, w.debt, tax-tax_credit, nontax, support+joint_in,
                         w.mandatory, w.municipal+joint_out, project_cost,
                         w.due_interest, w.repay, tax_credit)
    local_own = _LOCAL_SHARE*w.revenue
    local_rev = local_own+w.municipal
    municipal = _register(w.mcash, w.mdebt, .88*local_own, .12*local_own, w.municipal,
                           .965*local_rev, np.zeros(18), np.zeros(18), w.mdebt*.05,
                           np.minimum(.012*local_rev, w.mdebt), np.zeros(18))
    federal_revenue = .18*w.grp.sum()
    federal = _register(w.fc, w.fd, .94*federal_revenue, .06*federal_revenue, 0.,
                        .865*federal_revenue, support.sum(), 0., w.fd*.05,
                        min(w.fd, .025*federal_revenue))
    registers = (regional, municipal, federal)
    total = {key: sum(np.sum(row[key]) for row in registers) for key in regional}
    require(np.isclose(total['transfers_in'], total['transfers_out'], rtol=1e-12),
            'Сверка отправителей и получателей трансфертов')
    total['revenue'] -= total['transfers_in']
    total['expenses'] -= total['transfers_out']
    total['transfers_in'] = total['transfers_out'] = 0.
    w.budget_error = max(_validate(row) for row in (*registers, total))
    require((regional['debt']<=w.revenue*1.1).all()
            and federal['debt']<w.grp.sum()
            and (municipal['debt']<=local_rev).all(), 'Сценарные пределы бюджетного долга')
    w.cash, w.debt = regional['cash'].copy(), regional['debt'].copy()
    w.mcash, w.mdebt = municipal['cash'].copy(), municipal['debt'].copy()
    w.fc, w.fd = federal['cash'], federal['debt']
    w.ledger = dict(year=w.year+1, unit='руб. базового года', deflator=w.price,
                    regional_deflator=getattr(w, 'regional_price', np.full(25, w.price))[:18].copy(),
                    regional=regional, municipal=municipal, federal=federal, consolidated=total,
                    transfers=dict(equalization=w.equal, subventions=w.subventions,
                      subsidies=grants[:, 0], competition=grants[:, 1], investment=grants[:, 2],
                      municipal=w.municipal, cooperation=paid))
