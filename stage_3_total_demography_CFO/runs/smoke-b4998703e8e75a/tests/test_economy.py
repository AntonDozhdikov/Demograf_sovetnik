"""Accounting and scenario checks through the shared world transition."""
import json
from pathlib import Path

import numpy as np
import pytest

from total_demography import economy, fiscal
from total_demography.core import INDEX, MIN, World


@pytest.fixture
def initial():
    root = Path(__file__).resolve().parents[1]
    for relative in ('data/initial.json', 'work/test/data/initial.json'):
        source = root / relative
        if source.is_file():
            return json.loads(source.read_text())
    pytest.skip('Тесту нужен экспорт data/initial.json')


def test_economic_anchors_and_sector_accounts(initial):
    w = World(initial)
    np.testing.assert_allclose(w.output.sum(1), initial['grp'])
    np.testing.assert_allclose(w.jobs.sum(1), initial['employment'])
    own_municipal = .052*w.revenue
    np.testing.assert_allclose(w.revenue+own_municipal+w.equal+w.subventions,
                               initial['revenue'][:18])
    w.advance()
    np.testing.assert_allclose(w.gross_output.sum(1), w.grp+w.intermediate.sum(1))
    np.testing.assert_allclose(w.output[:, 9:].sum(1), w.nonmarket_value_added)
    assert np.all(w.jobs <= w.job_openings+1e-8)
    assert np.all(w.skill_employment.sum(1) <= w.skill_supply+1e-8)
    np.testing.assert_allclose(w.labor_available.sum(), w.labor_force.sum())
    assert np.all(w.infrastructure_effective <= w.infra)
    assert np.all(w.intermediate_import >= -1e-4)
    assert (w.trade_flows.sum(1) > 0).any()


def test_regional_energy_shock_affects_costs_and_nominal_quote(initial):
    region = 4
    price = np.zeros(25)
    price[region] = 1.
    high = World(initial, sc={'events': {'2027': {'energy': price, 'inflation': price}}})
    low = World(initial, sc={'events': {'2027': {'energy': 0., 'inflation': 0.}}})
    for w in (high, low):
        w.advance()
    assert high.regional_price[region] > low.regional_price[region]
    assert high.regional_cost_pressure[region, 0] > low.regional_cost_pressure[region, 0]
    action = INDEX['F06']
    quote = high.quote(region, action, float(MIN[action]))
    assert quote['nominal'] == pytest.approx(quote['reserved']*high.regional_price[region])


def test_transfer_and_cooperation_postings_cancel(initial):
    w = World(initial)
    grants = np.zeros((18, 3))
    grants[0] = [120_000., 50_000., 80_000.]
    net_spending = np.zeros(18)
    net_spending[:2] = [900_000., 100_000.]
    relief = np.zeros(18)
    relief[2] = 100_000.
    paid = np.zeros((18, 18))
    paid[0, 1] = 100_000.
    fiscal.accounts(w, grants, net_spending, relief, paid)
    regional, consolidated = w.ledger['regional'], w.ledger['consolidated']
    assert regional['projects'][0] == 1_000_000.
    assert regional['projects'][1] == 0.
    assert regional['tax'][2] == pytest.approx(w.regional_tax[2]-relief[2])
    for scope in ('regional', 'municipal', 'federal', 'consolidated'):
        assert fiscal._validate(w.ledger[scope]) < 1e-9
    assert consolidated['revenue'] == pytest.approx(consolidated['tax']+consolidated['nontax'])
    assert consolidated['expenses'] == pytest.approx(
        consolidated['operating']+consolidated['interest']+consolidated['projects'])
    assert not consolidated['transfers_in']
    assert not consolidated['transfers_out']


def test_legacy_economic_state_acquires_new_accounts(initial):
    w = World(initial)
    del w.labor_participation
    del w.regional_price
    del w.fiscal_obligation_rate
    w.advance()
    assert np.isfinite(w.regional_price).all()
    assert w.gross_output.shape == (25, len(economy.SECTORS))
    assert w.budget_error < 1e-9
