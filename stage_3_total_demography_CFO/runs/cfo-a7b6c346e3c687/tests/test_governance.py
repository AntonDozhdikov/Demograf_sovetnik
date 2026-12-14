from pathlib import Path

import numpy as np
import pytest

from total_demography import governance
from total_demography.common import read
from total_demography.core import INDEX, World


@pytest.fixture(scope='module')
def initial():
    root = Path(__file__).resolve().parents[1]
    path = root / 'data/initial.json'
    if not path.is_file():
        path = root / 'work/test/data/initial.json'
    if not path.is_file():
        pytest.skip('Требуется исходное состояние модели')
    return read(path)


def test_district_meeting_targets_recovery_and_scopes_observations(initial):
    year = str(initial['year'] + 1)
    shock = np.zeros(25)
    shock[19] = 1
    base = World(initial, 55, {'stress': 0, 'events': {year: {'disaster': shock.tolist()}}})
    meeting = base.clone()
    base.advance()
    meeting.advance(orders={'procedures': [('envoy:2', 'coordinating_meeting')]})
    assert meeting.shocks == base.shocks
    assert meeting.governance['agencies']['emergency_ministry']['estimated_disruption_avoided'][19] > (
        base.governance['agencies']['emergency_ministry']['estimated_disruption_avoided'][19])
    assert np.array_equal(base.governance['implementation_coord'], meeting.governance['implementation_coord'])
    scope = governance.observe(meeting, 'envoy:2')
    assert scope['districts']['names'] == ['ЮФО']
    assert scope['inspectors']['regions'] == []
    assert scope['events'][0]['territories'] == [19]
    assert governance.observe(meeting, 'governor:0')['events'] == []
    assert len(governance.observe(meeting, 'president')['administration']['functions']) == 15
    meeting.advance()
    assert meeting.procedures == []


def test_information_updates_reports_without_erasing_appeals(initial):
    base = World(initial, 93, {'stress': 0})
    queried = base.clone()
    base.advance()
    queried.advance(orders={'procedures': [('presidential_administration', 'request_information')]})
    assert np.array_equal(base.petitions, queried.petitions)
    assert np.array_equal(base.pop, queried.pop)
    assert np.array_equal(queried.governance['briefing'], queried.reported)
    assert not np.array_equal(base.governance['briefing'], base.reported)
    assert 0 < governance.inspection_scope(World(initial), {
        'procedures': [('envoy', 'audit_or_inspection')]
    }).sum() < 18


def test_formal_review_and_finance_have_no_authority_to_expand_limits(initial):
    w = World(initial, 49, {'international': 0})
    w.fed_permit[0] = True
    j = INDEX['M05']
    w.capacity[0, j] = 10
    p = w.quote(0, j, 1)
    assert not governance.project_review(w, p)
    assert w.governance['reviews'][-1]['actor'] == 'interior_ministry'
    nominal_limit = w.fund * .7
    assert governance.grant_limit(w, nominal_limit) == nominal_limit
    w.fd = w.grp.sum() * .30
    assert governance.grant_limit(w, nominal_limit) < nominal_limit


def test_audit_warning_and_independent_appeal(initial):
    w = World(initial, 11, {'stress': 0})
    w.audit[0] = .92
    w.violations[0] = 1
    w.inspector_report[0] = [1, 1, .05]
    governance._monitor(w, {})
    assert governance.grounds(w, 0, 'warning')
    assert not governance.grounds(w, 0, 'dismissal')
    assert w.notices[0]['event'] == 'warning'
    assert w.notices[0]['appeal_days'] == 10
    w.year += 1
    w.notices = []
    w.inspector_report.fill(0)
    governance._monitor(w, {'appeal': [0], 'federal': {0: 7}, 'president_controlled': True})
    assert w.notices == [dict(region=0, event='judicial_review', status='upheld', competent_actor='courts')]
    assert w.office[0] == 0
