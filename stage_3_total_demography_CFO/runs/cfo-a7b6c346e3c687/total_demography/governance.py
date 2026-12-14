"""Годовые процедуры государства и обратная связь.

Пороги в этом модуле описывают сценарные правила. Компетенции и правовые
маршруты берутся из реестра. Один год допускает внутренние этапы процедуры.
"""

from copy import deepcopy

import numpy as np

from .registry import ACTIONS, INSTITUTIONS, PROJECT_REGISTRY

ROLES = INSTITUTIONS['roles']
PROCEDURES = INSTITUTIONS['institutional_actions']
AP = ROLES['presidential_administration']['functional_roles']
ENVOY = ROLES['envoy']['functional_roles']
DISTRICTS = INSTITUTIONS['federal_districts']
STAKEHOLDERS = INSTITUTIONS['stakeholders']
GROUPS = INSTITUTIONS['social_groups']
DISTRICT = np.r_[np.zeros(18, dtype=int), np.arange(1, 8)]
DISTRICT_REGIONS = [np.flatnonzero(DISTRICT == d) for d in range(8)]
MIGRATION_GATES = {'foreign_employment', 'federal_partners', 'resettlement_program'}
# Темы повестки совпадают с восемью направлениями губернаторского приоритета.
STAKEHOLDER_TOPICS = [3, 7, 5, 6, 6, 7, 3, 0, 7, 1, 2]
SOCIAL_TOPICS = [0, 0, 0, 6, 6, 6, 3, 3, 3, 3, 2, 1, 1, 5, 3, 4]
TARGETS = 'family health jobs edu housing productivity migration transport ecology tech culture governance'.split()
OUTCOMES = dict(zip(TARGETS, [0, 2, 3, 6, 5, 3, 1, 5, 5, 6, 5, 7]))
ACTION_OUTCOMES = {a['action_id']: OUTCOMES[a['target']] for a in ACTIONS}


def initialize(w):
    w.governance = {
        'year': w.year,
        'reform_stock': np.zeros(18),
        'regime': 'initial_model',
        'administration': np.zeros((25, 15)),
        'apparatus': np.zeros((8, 6)),
        'inspectors': np.zeros((18, 5)),
        'stakeholders': np.zeros((18, len(STAKEHOLDERS))),
        'groups': np.zeros((18, len(GROUPS))),
        'briefing': w.reported.copy(),
        'portfolio': np.zeros((25, 8)),
        'coordination': np.zeros(25),
        'implementation_coord': np.zeros(18),
        'protection': np.zeros(25),
        'verified': np.zeros(18, dtype=bool),
        'appeal_review': np.zeros(18),
        'findings': {},
        'docket': [],
        'acting_at_start': np.zeros(18, dtype=bool),
        'events': [],
        'reviews': [],
        'mandates': [],
        'agencies': {},
        'crisis': np.zeros(25),
    }


def _record(w, actor, procedure, status, scope, **details):
    row = {
        'year': w.year + 1, 'role': actor, 'procedure': procedure, 'status': status,
        'territories': [int(i) for i in scope],
    }
    row.update(details)
    w.governance['events'].append(row)
    return row


def _district_average(w, values):
    return np.array([np.average(values[ix], axis=0, weights=w.pop[ix]) for ix in DISTRICT_REGIONS])


def _channels(w):
    g = w.governance
    observed = g['briefing']
    service = np.maximum(0, w.load.mean(1) - 1)
    jobs = np.clip(w.unemployment * 3 + w.vacancy, 0, 1)
    education = np.clip((w.load[:, 2:6] - 1).mean(1), 0, 1)
    fiscal = np.r_[np.clip(w.debt / w.revenue, 0, 1), np.full(7, w.fd / w.grp.sum())]
    movement = np.clip(np.abs(w.net) / w.pop * 25, 0, 1)
    pressure = np.r_[w.petitions, np.minimum(.4, service[18:] / 3)]
    dispute = np.r_[w.relations.sum(1).clip(0, 3) / 3, np.zeros(7)]
    evidence = np.r_[g['inspectors'][:, 1], np.zeros(7)]
    measurement_gap = np.r_[np.abs(observed - w.reported).mean(1), np.zeros(7)]
    delayed = np.zeros(25)
    for p in w.queue:
        delayed[p['r']] += int(p['delay'] > 0 and p['age'] <= ACTIONS[p['j']]['lead_time'])
    delayed = np.minimum(1, delayed / 3)
    crisis = g['crisis']
    # AP: 15 независимых входов; доклады, экспертиза и сопровождение влияют через
    # выбор повестки, согласование, контроль сроков и качество данных.
    channels = [np.clip(.6 * delayed + .4 * dispute, 0, 1),
                (jobs + pressure) / 2, service, evidence, evidence * .7 + fiscal * .3,
                delayed, measurement_gap, dispute, service * .6 + jobs * .4,
                np.maximum(pressure, crisis), pressure, education, movement,
                np.maximum(crisis, w.load[:, 9] - 1), np.maximum(delayed, measurement_gap)]
    g['administration'] = np.clip(np.stack(channels, axis=1), 0, 1)
    ap = g['administration']
    g['apparatus'] = _district_average(w, np.stack([
        (ap[:, 1] + ap[:, 6] + ap[:, 9]) / 3,
        (ap[:, 2] + ap[:, 8] + ap[:, 11] + fiscal) / 4,
        (ap[:, 4] + ap[:, 5] + ap[:, 14]) / 3,
        (ap[:, 3] + ap[:, 0]) / 2,
        (ap[:, 8] + ap[:, 10]) / 2,
        (ap[:, 7] + ap[:, 12] + ap[:, 13]) / 3,
    ], axis=1))
    # Тематики получаются из групповых условий, без новых записей населения.
    group_pressure = np.clip(.5 - w.social, 0, 1)
    hh = np.clip(-observed[:, SOCIAL_TOPICS], 0, 1)
    g['groups'] = np.clip(group_pressure * .45 + hh * .55, 0, 1)
    g['stakeholders'] = np.clip(np.clip(-observed[:, STAKEHOLDER_TOPICS], 0, 1) * .55 +
                                np.stack([fiscal, pressure, service, measurement_gap, education, pressure,
                                          jobs, service, pressure, movement, service], axis=1)[:18] * .45, 0, 1)
    feedback = np.zeros((25, 8))
    for j in range(8):
        sidx = np.array(STAKEHOLDER_TOPICS) == j
        hidx = np.array(SOCIAL_TOPICS) == j
        feedback[:18, j] = (.55 * g['stakeholders'][:, sidx].mean(1) if sidx.any() else 0)
        if hidx.any():
            feedback[:18, j] += .45 * g['groups'][:, hidx].mean(1)
    feedback[18:, 1] = movement[18:]
    feedback[18:, 3] = jobs[18:]
    feedback[18:, 5] = np.minimum(1, service[18:])
    g['portfolio'] = feedback


def _scope(role):
    kind, _, target = role.partition(':')
    if kind == 'envoy':
        district = int(target) if target.isdigit() else 0
        return DISTRICT_REGIONS[district] if 0 <= district < 8 else np.array([], dtype=int)
    if kind == 'governor':
        return np.array([int(target)]) if target.isdigit() and int(target) < 18 else np.array([], dtype=int)
    return np.arange(25)


def _procedure(w, role, proc, orders, accepted):
    g = w.governance
    spec = PROCEDURES.get(proc)
    if not spec or role.split(':')[0] not in spec['actors']:
        return
    scope = _scope(role)
    regional = scope[scope < 18]
    topics = g['portfolio'][scope]
    readiness = g['apparatus'][DISTRICT[scope]]
    case = dict(result=spec['result'], sources=spec['law'])
    status = 'recorded'
    if proc in {'request_information', 'performance_monitoring'}:
        g['verified'][regional] = True
        case['verified_regions'] = regional.tolist()
        case['report_year'] = w.year
    elif proc in {'citizen_appeal', 'working_group', 'coordinating_meeting'}:
        agenda = [int(i) for i in np.argmax(topics, axis=1)] if len(topics) else []
        case['agenda'] = agenda
        if proc == 'citizen_appeal':
            g['appeal_review'][regional] = np.maximum(w.petitions[regional], g['appeal_review'][regional])
            status = 'referred' if np.any(w.petitions[regional] > 0) else 'no_registered_need'
        else:
            g['coordination'][scope] += .09 * (.35 + readiness[:, 0] + readiness[:, 4])
            g['protection'][scope] += .12 * (.35 + readiness[:, 1] + readiness[:, 5])
            status = 'protocol_referred'
    elif proc == 'conciliation':
        status = 'pending_documented_dispute'
    elif proc in {'sector_approval', 'envoy_concurrence'}:
        # Предварительный предметный разбор. Окончательный допуск относится
        # к конкретной заявке и проходит отдельную проверку project_review.
        g['protection'][scope] += .08 * readiness[:, 1]
        status = 'awaiting_project_documents'
    elif proc == 'agreement':
        parties = [list(p) for p in orders.get('agreements', []) if all(i in scope for i in p)
                   or (role.startswith('governor:') and any(i in scope for i in p))]
        case['agreements'] = parties
        status = 'recorded' if parties else 'awaiting_confirmed_parties'
    elif proc == 'law_initiative':
        status = 'awaiting_draft_and_required_fiscal_opinion'
    elif proc == 'appointment_review':
        status = 'awaiting_identified_post_or_award'
    elif proc == 'audit_or_inspection':
        findings = [int(r) for r in regional if str(r) in g['findings']]
        case['prior_material_regions'] = findings
        g['verified'][regional] = True
        status = 'scope_recorded'
    elif proc in {'warning_or_reprimand', 'dismissal', 'appoint_acting_governor'}:
        key = 'warn' if proc == 'warning_or_reprimand' else 'remove'
        case['territories_requested'] = [int(r) for r in orders.get(key, [])]
        status = 'pending_execution' if case['territories_requested'] else 'awaiting_statutory_ground'
    accepted.append(_record(w, role, proc, status, scope, **case))


def prepare(w, orders, coord):
    if not hasattr(w, 'governance'):
        initialize(w)
    g = w.governance
    w.procedures = []
    g['acting_at_start'] = w.acting.astype(bool)
    for key in ('events', 'reviews'):
        g[key] = []
    for key in ('coordination', 'protection', 'verified', 'appeal_review'):
        g[key].fill(0)
    _channels(w)
    ap = g['administration']
    apparatus = g['apparatus'][DISTRICT]
    g['coordination'] += .055 * (ap[:, [0, 6, 7, 8]].mean(1) + apparatus[:, :2].mean(1))
    g['protection'] += .34 * (ap[:, [5, 14]].mean(1) + apparatus[:, [2, 3, 5]].mean(1))
    focus = int(w.senior[0])
    track = g['portfolio'][:, focus] + g['apparatus'][DISTRICT, 1]
    priorities = np.argsort(-track[:18], kind='stable')[:3]
    current = {(m['region'], m['focus']) for m in g['mandates'] if m['status'] == 'open'}
    for r in priorities:
        if track[r] >= .22 and (int(r), focus) not in current:
            g['mandates'].append(dict(region=int(r), focus=focus, issued=w.year + 1,
                                      due=w.year + 2, status='open', issuer='president',
                                      executor='government', monitor='presidential_administration'))
    for role, proc in orders.get('procedures', []):
        _procedure(w, role, proc, orders, w.procedures)
    g['coordination'] = np.minimum(.14, g['coordination'])
    # За пределами кампании накопленный опыт реформ и цифровизация процедур
    # меняют способность согласовывать проекты. Это условная институциональная динамика.
    horizon=1-np.exp(-max(0,w.year-2049)/45.)
    g['regime']='scenario_transition' if horizon else 'initial_model'
    adaptation=horizon*(.09*w.automation[:18] + .10*g['reform_stock'] - .05*w.petitions)
    g['implementation_coord'] = np.clip(coord + g['coordination'][:18] + adaptation, 0, 1)
    return g['implementation_coord']


def grant_limit(w, default):
    """Минфин проверяет долговую нагрузку. Правительство использует подтверждённый лимит."""
    ratio = w.fd / max(1, w.grp.sum())
    factor = 1 - np.clip((ratio - .18) * 1.7, 0, .35)
    limit = float(min(default, w.fund) * factor)
    w.governance['agencies'] = {
        'minfin': dict(limit=limit, debt_ratio=float(ratio)),
        'government': dict(confirmed_contest_limit=limit),
        'central_bank': dict(credit_condition=float(np.clip(.045 + w.inflation, .025, .35)),
                             kind='scenario_input'),
    }
    return limit


def project_review(w, p):
    """Проверка предметного допуска и обеспеченности. Регистрация бюджетной заявки."""
    r, j = int(p['r']), int(p['j'])
    g = w.governance
    action = ACTIONS[j]
    project = PROJECT_REGISTRY[action['project_id']]
    backed = p['reserved'] <= w.free[r] + .00001
    eligible = p['scale'] <= w.capacity[r, j] and (not action['federal'] or w.fed_permit[r])
    owner = 'federal_ministries' if action['federal'] else 'governor'
    reason = 'conditions_confirmed'
    if not backed:
        owner, reason = 'treasury', 'unbacked_commitment'
    elif not eligible:
        reason = 'formal_eligibility_failed'
    elif action['gate'] in MIGRATION_GATES:
        owner = 'interior_ministry'
        if action['gate'] == 'foreign_employment' and w.s['international'] == 0:
            reason = 'employment_program_unavailable'
    elif action['gate'] == 'competition':
        owner = 'competition_service'
    elif action['project_id'] in {'G', 'EX'}:
        owner = 'mineconomy'
    approved = reason == 'conditions_confirmed'
    g['reviews'].append(dict(region=r, action_id=action['action_id'], actor=owner,
                             partner=project['federal_partner'], admitted=bool(approved), reason=reason))
    return bool(approved)


def project_delay(w, p, disaster, default):
    # До нового проекта используются только уже подготовленные схемы
    # взаимодействия; стихийное бедствие не исчезает из перехода.
    if disaster or not default:
        return int(default)
    r = p['r']
    g = w.governance
    ready = w.quality[r] + .11 * g['implementation_coord'][r] + .10 * g['protection'][r]
    return int(ready < .50)


def inspection_scope(w, orders):
    g = w.governance
    risk = .55 * np.minimum(1, w.petitions * 4) + .30 * w.audit + .15 * g['administration'][:18, 5]
    targeted = (w.audit > .65) | (risk > .40)
    for role, proc in orders.get('procedures', []):
        if role == 'envoy' and proc == 'audit_or_inspection':
            # Отбор документируется. Поручение полпреда не создаёт нарушения.
            targeted[np.argsort(-risk, kind='stable')[:3]] = True
    return targeted


def economy_inputs(w, shock):
    g = w.governance
    disaster = shock['disaster']
    if not disaster.any():
        return shock
    readiness = np.clip(g['protection'] + g['coordination'] + .25 * g['crisis'], 0, .35)
    recovery = disaster * readiness
    g['agencies']['emergency_ministry'] = {
        'response_territories': np.flatnonzero(disaster).tolist(),
        'estimated_disruption_avoided': recovery.tolist(),
    }
    return dict(shock, disaster=disaster - recovery)


def grounds(w, r, measure):
    """Материалы связаны с должностью, а не с территориальной статистикой."""
    state = getattr(w, 'governance', {})
    material = state.get('findings', {}).get(str(r))
    count = 2 if measure == 'dismissal' else 1
    return bool(material and material['office'] == w.office[r] and
                material['count'] >= count and w.audit[r] > (.65 if count == 2 else .45))


def _monitor(w, orders):
    g = w.governance
    decisions = {(n['region'], n['event']) for n in w.notices}
    prior = deepcopy(g['findings'])
    report = w.inspector_report
    for r in range(18):
        checked, finding, petition = report[r]
        key = str(r)
        material = prior.get(key, {})
        valid = material.get('office') == w.office[r]
        g['inspectors'][r] = (checked, finding, petition, w.audit[r], w.year + 1)
        if finding and not any(rr == r and event in {'resignation', 'term', 'leadership', 'loss_of_trust'}
                               for rr, event in decisions):
            g['findings'][key] = dict(office=int(w.office[r]), first=material.get('first', w.year + 1) if valid else w.year + 1,
                                      last=w.year + 1, count=int(w.violations[r]),
                                      evidence='inspector_material_checked', source='law_414')
            _record(w, 'inspector', 'audit_or_inspection', 'finding_referred', [r],
                    report_year=w.year + 1, evidence='synthetic_procedure_finding')
        elif not valid:
            g['findings'].pop(key, None)
        already_decided = any(rr == r for rr, _ in decisions)
        if orders.get('president_controlled') or already_decided or not finding:
            continue
        if w.violations[r] == 1 and grounds(w, r, 'warning'):
            w.notices.append(dict(region=r, event='warning', appeal=True))
        elif valid and w.senior[0] == 7 and grounds(w, r, 'dismissal'):
            # Повторный материал поступает в том же мандате после ранней
            # проверки. Решение принимает сценарная политика президента.
            w.replace(r, 'loss_of_trust')
            g['findings'].pop(key, None)
    for notice in w.notices:
        r = notice['region']
        event = notice['event']
        if event not in {'warning', 'reprimand', 'loss_of_trust', 'term', 'resignation', 'leadership'}:
            continue
        if event in {'warning', 'reprimand', 'loss_of_trust'}:
            old = prior.get(str(r), {})
            office = notice.get('outgoing_office', int(w.office[r]))
            current = g['findings'].get(str(r), {})
            evidence = old if old.get('office') == office else current
            count = max(evidence.get('count', 0), notice.get('findings', 0))
            notice.update(competent_actor='president', office_state='acting' if w.acting[r] else 'elected',
                          ground='loss_of_trust' if event == 'loss_of_trust' else 'documented_improper_performance',
                          published_year=w.year + 1, appeal_days=10,
                          evidence=dict(findings=int(count), source='inspector_material_checked'),
                          source='law_414')
            g['docket'].append(dict(region=r, office=office, publication_year=w.year + 1,
                                    action=event, evidence=int(count), state='appealable'))
            _record(w, 'president', event, 'decision_published', [r], office=office,
                    evidence=int(count), sources=['law_414'])
            if event == 'loss_of_trust':
                _record(w, 'president', 'appoint_acting_governor', 'acting_in_office', [r], sources=['law_414'])
        elif event == 'term':
            _record(w, 'election_commission', 'regular_succession', 'result_certified_and_oath_recorded', [r],
                    office=int(w.office[r]), sources=['law_414'])
        else:
            _record(w, 'president', event, 'office_transition_recorded', [r], office=int(w.office[r]),
                    practical_status='acting' if w.acting[r] else 'elected', sources=['law_414'])
    changed = {n['region'] for n in w.notices if n['event'] in {'resignation', 'term', 'leadership', 'loss_of_trust'}}
    for r in np.flatnonzero(g['acting_at_start']):
        if r in changed:
            continue
        # Один модельный год на выборы после досрочного прекращения полномочий.
        w.replace(int(r), 'term')
        g['findings'].pop(str(r), None)
        _record(w, 'election_commission', 'regular_succession', 'result_certified_and_oath_recorded', [r],
                office=int(w.office[r]), sources=['law_414'])
    for case in g['docket']:
        # Заявка следующего хода относится к внутреннему 10-дневному окну
        # после предыдущей публикации и не ждёт год до фактической подачи.
        if case['state'] != 'appealable' or case['publication_year'] != w.year:
            continue
        r = case['region']
        if r not in orders.get('appeal', []):
            case['state'] = 'appeal_window_closed'
            continue
        required = 2 if case['action'] == 'loss_of_trust' else 1
        decision = 'upheld' if case['evidence'] >= required else 'remanded_for_review'
        case.update(state=decision, court='Верховный Суд Российской Федерации', resolved_year=w.year + 1)
        _record(w, 'courts', 'judicial_review', decision, [r], sources=['constitution', 'law_414'],
                office=case['office'], publication_year=case['publication_year'])
        w.notices.append(dict(region=r, event='judicial_review', status=decision, competent_actor='courts'))
    g['docket'] = [case for case in g['docket'] if case['publication_year'] >= w.year - 1]


def finish(w, orders, shock):
    g = w.governance
    g['year'] = w.year + 1
    _monitor(w, orders)
    pressure=.35*shock['law'][:18]+.65*shock['reform'][:18]
    g['reform_stock']=np.clip(.95*g['reform_stock']+pressure*(w.quality-.55)-.04*w.petitions,-1.,1.)
    complete = np.zeros((25, 8), dtype=int)
    for r, _, action_id in w.completed:
        complete[r, ACTION_OUTCOMES[action_id]] += 1
    for m in g['mandates']:
        if m['status'] != 'open':
            continue
        if complete[m['region'], m['focus']]:
            m.update(status='verified_execution', resolved=w.year + 1)
        elif w.year + 1 >= m['due']:
            m.update(status='deadline_passed', resolved=w.year + 1)
    g['mandates'] = [m for m in g['mandates'] if m.get('resolved', w.year) >= w.year - 2]
    # Зарегистрированная потребность закрывается только после ввода относящейся
    # к ней услуги. Публикация отчёта и само обращение полезность не повышают.
    finished_service = complete[:18, [0, 2, 5, 6]].sum(1)
    resolved_pressure = np.minimum(w.petitions, g['appeal_review']) * np.minimum(.3, .08 * finished_service)
    w.petitions -= resolved_pressure
    checked = g['inspectors'][:, 0].astype(bool) | g['verified']
    g['briefing'] = np.where(checked[:, None], w.reported,
                             .6 * g['briefing'] + .4 * w.reported)
    g['crisis'] = np.maximum(.55 * g['crisis'], shock['disaster'])
    ledger = w.ledger
    agencies = g['agencies']
    regional = ledger['regional']
    transfers = ledger['transfers']
    disbursed = (transfers['subsidies'] + transfers['competition'] + transfers['investment']).sum()
    agencies.update(
        mineconomy={'completed_by_topic': complete.sum(0).tolist(),
                    'regional_job_gap': float(np.average(w.vacancy, weights=w.pop))},
        federal_ministries={'federal_applications': sum(bool(ACTIONS[j]['federal']) for _, j, _ in w.executed)
                           + sum(bool(ACTIONS[j]['federal']) for _, j in w.rejected),
                           'cofinancing_paid': float(disbursed)},
        tax_service={'tax_revenue': float(regional['tax'].sum()),
                     'tax_expenditure_recorded': float(regional['foregone'].sum())},
        treasury={'disbursed': float(disbursed), 'commitments_pending': float(sum(p['reserved'] for p in w.queue))},
        accounts_chamber={'max_relative_reconciliation_error': float(w.budget_error), 'sample': 'model_ledger'},
        interior_ministry={'reviewed_applications': sum(x['actor'] == 'interior_ministry' for x in g['reviews']),
                           'document_check_failed': sum(x['actor'] == 'interior_ministry' and not x['admitted']
                                                        for x in g['reviews'])},
        competition_service={'screened_applications': sum(x['actor'] == 'competition_service' for x in g['reviews'])},
        social_fund={'eligible_retirement_age_population': float(w.age[:, 0, 65:].sum() +
                                                                 w.age[:, 1, 60:].sum()),
                     'scope': 'demographic_proxy_for_benefit_coverage'},
        prosecutor={'materials_received': int(g['inspectors'][:, 1].sum()), 'scope': 'supervisory_screening'},
        courts={'completed_cases': sum(x.get('resolved_year') == w.year + 1 for x in g['docket'])},
        government=dict(agencies.get('government', {}), contest_disbursed=float(disbursed)),
    )
    for row in w.procedures:
        confirmed = {'warning_or_reprimand': {'warning', 'reprimand'}, 'dismissal': {'loss_of_trust'},
                     'appoint_acting_governor': {'loss_of_trust'}}
        if row['status'] == 'pending_execution':
            row['status'] = 'decision_published' if any(n['region'] in row['territories_requested'] and
                                                       n['event'] in confirmed[row['procedure']]
                                                       for n in w.notices) else 'no_competent_decision'
        if row['procedure'] == 'audit_or_inspection':
            row['completed_checks'] = [int(r) for r in row['territories'] if r < 18 and g['inspectors'][r, 0]]
            row['status'] = 'report_registered' if row['completed_checks'] else 'scope_recorded'


def observe(w, role_id):
    """Снимок завершённого года. Сведения ограничены юрисдикцией роли."""
    if not hasattr(w, 'governance'):
        return {}
    g = w.governance
    kind = role_id.split(':')[0]
    federal = kind in {'president', 'government', 'presidential_administration'}
    if not federal and kind not in {'envoy', 'governor'}:
        return {}
    scope = set(_scope(role_id).tolist())
    districts = sorted({int(DISTRICT[r]) for r in scope})
    regions = sorted(r for r in scope if r < 18)
    events = []
    for row in g['events']:
        relevant = sorted(scope.intersection(row['territories']))
        if not relevant:
            continue
        visible = dict(row, territories=relevant)
        for key in ('verified_regions', 'prior_material_regions', 'territories_requested', 'completed_checks'):
            if key in visible:
                visible[key] = sorted(scope.intersection(visible[key]))
        if 'agreements' in visible:
            visible['agreements'] = [p for p in visible['agreements'] if all(r in scope for r in p)]
        if 'agenda' in visible:
            visible['agenda'] = [topic for r, topic in zip(row['territories'], visible['agenda']) if r in scope]
        events.append(visible)
    result = dict(year=g['year'], regime=g['regime'], evidence_type='scenario_assumption', events=events,
                  mandates=[m for m in g['mandates'] if m['region'] in scope],
                  reviews=[row for row in g['reviews'] if row['region'] in scope],
                  stakeholders=dict(names=STAKEHOLDERS, regions=regions,
                                    pressure=g['stakeholders'][regions].tolist()),
                  households=dict(names=GROUPS, regions=regions, pressure=g['groups'][regions].tolist()))
    if federal or kind == 'envoy':
        result['districts'] = dict(names=[DISTRICTS[d] for d in districts], functions=ENVOY,
                                   briefings=g['apparatus'][districts].tolist())
        result['inspectors'] = dict(regions=regions, report=g['inspectors'][regions].tolist(),
                                    fields=['checked', 'finding', 'appeal_pressure', 'evidence_index', 'report_year'])
        result['briefing'] = dict(regions=regions, values=g['briefing'][regions].tolist())
    if federal:
        result['administration'] = dict(functions=AP, values=g['administration'].tolist())
        result['agencies'] = g['agencies']
    return deepcopy(result)
