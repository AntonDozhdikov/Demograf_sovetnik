"""Cross-module regression tests for the exported environment."""
from pathlib import Path
import time
import numpy as np
import pytest
from total_demography import api,baselines,marl
from total_demography.common import read,write,digest
from total_demography.comparisons import delegation_probe,historical_replay
from total_demography.core import World


@pytest.fixture
def dataset():
    root=Path(__file__).resolve().parents[1]
    paths=[root/'data/initial.json',root/'work/test/data/initial.json']
    for path in paths:
        if path.exists():return read(path)
    pytest.skip('Требуется исходное состояние после стадии 02')


def test_projection_and_stable_reward_preferences(dataset):
    assert delegation_probe(dataset)['accepted']
    w=World(dataset)
    weights=w.weights.copy()
    marl.Env(w).step(np.eye(8)[np.arange(18)%8])
    np.testing.assert_array_equal(w.weights,weights)
    with pytest.raises(ValueError):w.plan(proposal=np.full((18,12),170))


def test_history_as_of_and_observations(dataset):
    current=np.ones((25,25))
    dataset['education_by_year']={'2018':{'matrix':current},'2023':{'matrix':current*2}}
    assert marl.history(dataset,2017)['edu_od'].sum()==0
    assert marl.history(dataset,2021)['edu_od'].sum()==625
    assert marl.history(dataset,2023)['revenue']==dataset['history']['2023']['revenue']
    report=historical_replay(dataset,73)
    assert report['rows'] and all(row['target']<=2024 for row in report['rows'])
    for row in report['rows']:
        assert 'observed' in row['series']['pop']
        assert all(q['status']=='fact' for q in row['series']['pop']['observed']['items'])


def test_pilot_shared_seeds_and_persistence(tmp_path,dataset):
    identity=dict(learning_rate=.00028)
    cfg=dict(seed=73,gamma=.982)
    chosen=marl.pilot(dataset,tmp_path,cfg,time.monotonic()+120,identity)
    assert chosen==marl.pilot(dataset,tmp_path,cfg,0,identity)
    assert list(map(len,read(tmp_path/'pilot.json')['rounds']))==[3,2]


def test_comparator_gate_and_restore(tmp_path,monkeypatch,dataset):
    monkeypatch.setattr(api,'ROOT',tmp_path)
    monkeypatch.setattr(api,'POOL',{})
    write(tmp_path/'data/initial.json',dataset)
    folder=tmp_path/'models/baselines'
    name='Rule-Based'
    result=baselines.run(name,lambda seed:marl.Env(marl.base_world(dataset,seed)),folder,steps=8)
    path=folder/result['checkpoint']
    result['sha256']=digest(path)
    report=dict(technical_smoke=True,returns={name:[0.]},status={name:result})
    write(tmp_path/'experiments/compare.json',report)
    with pytest.raises(api.DecisionError):api.initialize_world(dict(policy=name),73)
    report['technical_smoke']=False
    write(tmp_path/'experiments/compare.json',report)
    wid=api.initialize_world(dict(policy=name),73)['world_id']
    snapshot=api.save_game(wid)
    copy=api.load_game(snapshot)['world_id']
    assert api.resolve_year(wid,2026,0)['regions']==api.resolve_year(copy,2026,0)['regions']
    path.write_bytes(b'changed')
    with pytest.raises(api.DecisionError):api.load_game(snapshot)


def test_live_advisor_gate_refuses_invalid_or_wrong_region(tmp_path,dataset):
    from total_demography import llm
    write(tmp_path/'data/initial.json',dataset)
    assert not llm._exercise_tool(tmp_path,'{}')
    assert not llm._exercise_tool(tmp_path,'{"tool":"get_region_state","args":{"region":1}}')
    assert llm._exercise_tool(tmp_path,'{"tool":"get_region_state","args":{"region":0}}')


def test_local_allocations_reconcile_and_horizon_switch(dataset):
    from total_demography import local
    w=World(dataset,73,'metro')
    w.year=2049
    w.advance()
    assert w.governance['regime']=='initial_model'
    w.advance()
    assert w.governance['regime']=='scenario_transition'
    mask=w.muni_counts>0
    np.testing.assert_allclose(local.totals(w,w.muni_pop)[mask],w.pop[:18][mask])
    np.testing.assert_allclose(local.totals(w,w.muni_moves),np.zeros(18),atol=.001)
    assert np.max(abs(w.muni_moves))>0.
    assert not local.observe(w,17,[])
