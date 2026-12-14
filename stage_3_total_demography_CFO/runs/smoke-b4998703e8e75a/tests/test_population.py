from pathlib import Path
import json

import numpy as np
import pytest

from total_demography import population
from total_demography.core import SHOCKS, World


@pytest.fixture(scope="module")
def initial():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "data/initial.json", root / "work/test/data/initial.json"):
        if path.is_file():
            return json.loads(path.read_text())
    pop = np.linspace(600_000, 1_800_000, 25)
    return dict(year=2026, names=[f"Территория {i}" for i in range(25)],
                pop=pop, births=.009*pop, deaths=.013*pop, salary=np.linspace(50_000,90_000,25),
                grp=650_000*pop, revenue=95_000*pop, net=np.zeros(25), employment=.43*pop,
                age_sex=population.reconstruct(pop), edu_od=np.ones((25,25)))


def test_calibrated_profiles_do_not_modify_the_initial_arrays(initial):
    ages = np.array(initial["age_sex"])
    data = dict(initial, age_sex=ages)
    w = World(data)
    snapshot = population.households(w, 10_000, w.seed)

    cells = snapshot["region"] * 222 + snapshot["sex"] * 111 + snapshot["age"]
    restored = np.bincount(cells, snapshot["weight"], minlength=25 * 222).reshape(w.age.shape)
    np.testing.assert_allclose(restored, w.age)
    np.testing.assert_array_equal(ages, initial["age_sex"])
    np.testing.assert_allclose(
        (w.profiles["employee"] * w.age).sum((1, 2)), initial["employment"], rtol=2e-6
    )
    assert np.all(snapshot["migrant"][snapshot["forced"] | snapshot["international"]])


def test_flow_ledgers_and_open_age_group(initial):
    w = World(initial)
    before = w.pop.copy()
    w.advance()
    flows = w.flow_types
    np.testing.assert_allclose(
        sum(flows[k] for k in ("labor", "education", "returning", "forced")), w.od
    )
    assert (w.od > 0).sum() == 600
    assert np.isclose(w.od.sum(0).sum() - w.od.sum(1).sum(), 0, atol=1e-8)
    np.testing.assert_allclose(
        w.net, w.od.sum(0) - w.od.sum(1) + flows["international_in"] - flows["international_out"]
    )
    np.testing.assert_allclose(w.pop - before, w.births - w.deaths + w.net, atol=1.e-7)
    np.testing.assert_allclose(w.parenthood.sum(2), w.age[:, 1], atol=1.e-7)
    np.testing.assert_allclose((w.profiles["student"] * w.age).sum((1,2)), w.students)
    assert w.age[:, :, -1].sum() > 0 and np.all(w.births_order > 0)


def test_weighted_behavior_changes_outcomes(initial):
    reference = World(initial)
    family = reference.clone()
    education = reference.clone()
    family.profiles["housing"][:,:,:] = 0.1
    education.fx[:,3] = 0.4
    shock = {key: np.zeros(25) for key in SHOCKS}

    for w in (reference, family, education):
        population.transition(w, w.s, shock, w.rng)

    assert family.births.sum() < reference.births.sum()
    assert education.students.sum() > reference.students.sum()
    assert education.flow_types["education"].sum() > reference.flow_types["education"].sum()
    assert all(w.pop_error < 1.e-7 for w in (reference, family, education))


def test_future_education_observations_are_ignored(initial):
    d = dict(initial, edu_od_year=initial["year"]+1)
    w = World(d)
    assert np.count_nonzero(w.od_prior) == 0
