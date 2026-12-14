import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from total_demography import api
from total_demography.common import read, write


@pytest.fixture
def campaign_root(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source = root / 'data/initial.json'
    if not source.exists():
        source = root / 'work/test/data/initial.json'
    if not source.is_file():
        pytest.skip('Тесту API нужен экспорт data/initial.json')
    (tmp_path / 'data').mkdir()
    shutil.copyfile(source, tmp_path / 'data/initial.json')
    monkeypatch.setattr(api, 'POOL', {})
    monkeypatch.setattr(api, 'ROOT', tmp_path)
    return tmp_path


def test_snapshot_role_permissions_and_retry(campaign_root):
    start = api.initialize_world({'players': {
        'governor': ['governor:0'], 'envoy': ['envoy'], 'other': ['governor:17'],
    }}, 47)
    world = start['world_id']
    with api.as_user('envoy'), pytest.raises(api.DecisionError) as error:
        api.get_observation(world, 'envoy')
    assert error.value.payload['code'] == 'forbidden'
    state = api.activate_federal_executive_mode(world, ['envoy'])
    turn = state['year'], state['revision']
    with api.as_user('governor'):
        invalid = {'limits': [], 'actions': []}
        with pytest.raises(api.DecisionError) as error:
            api.submit_decision(world, 'governor:0', invalid, *turn)
        assert error.value.payload['code'] == 'invalid_decision'
        api.submit_decision(world, 'governor:0', {'actions': [{'action_id': 'F06', 'scale': 20}]}, *turn)
    with api.as_user('other'), pytest.raises(api.DecisionError) as error:
        api.get_observation(world, 'governor:0')
    assert error.value.payload['code'] == 'forbidden'
    with api.as_user('envoy'):
        assert api.get_observation(world, 'envoy')['scope'] == 'envoy'
        with pytest.raises(api.DecisionError):
            api.submit_decision(world, 'envoy', {'remove': [0]}, *turn)
        api.submit_decision(world, 'envoy', {'procedures': ['coordinating_meeting']}, *turn)
        with pytest.raises(api.DecisionError):
            api.save_game(world)
    snapshot = api.save_game(world)
    restored = api.load_game(json.loads(json.dumps(snapshot, sort_keys=True)))['world_id']
    with api.as_user('governor'):
        assert api.get_observation(restored, 'governor:0')['pending']['actions'][0]['action_id'] == 'F06'
        with pytest.raises(api.DecisionError):
            api.get_observation(restored, 'governor:17')
    with ThreadPoolExecutor(2) as pool:
        first, retry = pool.map(lambda _: api.resolve_year(world, *turn), range(2))
    restored_result = api.resolve_year(restored, *turn)
    assert first == retry
    assert first['regions'] == restored_result['regions']
    assert api.get_observation(restored, 'governor:0')['queue']
    assert api.load_game(api.save_game(world))['year'] == first['year']
    snapshot['payload']['state']['year'] += 1
    with pytest.raises(api.DecisionError):
        api.load_game(snapshot)


def test_exported_mappo_controls_turn_and_resumes(campaign_root):
    import torch
    from safetensors.torch import save_file
    from total_demography.marl import Hierarchy

    weights = campaign_root / 'models/marl'
    weights.mkdir(parents=True)
    net = Hierarchy()
    # Тестовая сеть даёт узнаваемый результат в федеральном контуре.
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.federal.bias[7] = 1
    save_file(net.state_dict(), weights / 'best.safetensors')
    metrics = weights / 'metrics.json'
    write(metrics, {'trained': True, 'validation_gain': 0.1})
    learned = api.initialize_world({'policy': 'auto'}, 47)
    fixed = api.initialize_world({'policy': 'fixed'}, 47)
    assert learned['policy'] == 'mappo'
    for world in [learned, fixed]:
        api.resolve_year(world['world_id'], world['year'], world['revision'])
    state = api.save_game(learned['world_id'])
    fixed_state = api.save_game(fixed['world_id'])
    assert state['payload']['state']['senior']['__array__'] == [7] * 11
    assert fixed_state['payload']['state']['senior']['__array__'] != [7] * 11
    assert np.asarray(state['payload']['session']['hidden']['__array__']).shape == (245, 64)
    restored = api.load_game(state)['world_id']
    assert api.resolve_year(restored, 2027, 1)['regions'] == api.resolve_year(learned['world_id'], 2027, 1)['regions']
    write(metrics, {'trained': True, 'validation_gain': -0.1})
    assert api.initialize_world({'policy': 'auto'}, 47)['policy'] == 'fixed'
    assert api.initialize_world({'policy': 'mappo'}, 47)['policy'] == 'mappo'
    (weights / 'best.safetensors').write_bytes(b'changed')
    with pytest.raises(api.DecisionError, match='Версия весов изменилась'):
        api.load_game(state)


def test_schema_dispatch(campaign_root):
    jsonschema = pytest.importorskip('jsonschema')
    from total_demography.advisor import evidence
    from total_demography.factory import schema

    evidence(campaign_root)
    contract = schema()
    jsonschema.Draft202012Validator.check_schema(contract)
    validator = jsonschema.Draft202012Validator(contract)

    def command(method, **params):
        validator.validate({'method': method, 'params': params})
        response = getattr(api, method)(**params)
        response_schema = 'x-save-game-response' if method == 'save_game' else 'x-response'
        jsonschema.validate(response, contract[response_schema])
        return response

    initial = read(campaign_root / 'data/initial.json')
    start = command('initialize_world', config={'human_regions': [0]}, seed=47)
    world = start['world_id']
    assert start['year'] == initial['year']
    role = {'world_id': world, 'role_id': 'governor:0'}
    assert command('get_observation', **role)['status'] == 'ok'
    assert len(command('get_available_actions', **role)['actions']) == 170
    command('set_policy_mode', world_id=world, region_id=0, project_id='F', mode='human')
    weights = command('set_priority_weights', **role, weights=[1e308] * 8)
    assert weights['weights'] == [1 / 8] * 8
    command('submit_decision', **role, decision={'actions': [{'action_id': 'F06', 'scale': 20}]},
            year=weights['year'], revision=weights['revision'])
    result = command('resolve_year', world_id=world, expected_year=weights['year'], revision=weights['revision'])
    snapshot = command('save_game', world_id=world)
    assert command('forecast', world_id=world, scenario='inertia', horizon=result['year'] + 1, seed=47)['evidence_type'] == 'scenario'
    assert command('save_game', world_id=world) == snapshot
    assert command('load_game', snapshot=snapshot)['year'] == result['year']
    assert command('export_report', world_id=world, region_id=0, period=[2026, 2036])['records']
    assert command('ask_advisor', **role, question='Как повлияет детский сад F06?')['advice']
    assert command('activate_federal_executive_mode', world_id=world, roles=['envoy'])['status'] == 'ok'


def test_twelve_tools_and_unchanged_world(campaign_root):
    from total_demography import advisor, llm
    from total_demography.core import World
    from total_demography.common import dumps
    inputs=read(campaign_root/'data/initial.json')
    w=World(inputs,73)
    w.mode[0,:7]=0
    advisor.evidence(campaign_root)
    item=dict(action_id='F06',scale=20)
    requests={
        'get_region_state':{},'get_budget_balance':{},'get_migration_flows':{},
        'get_action_cost':item,'get_legal_constraints':dict(action_id='F06'),
        'get_demographic_forecast':dict(years=1),'simulate_scenario':dict(scenario='family',years=1),
        'estimate_action_effect':dict(**item,years=1),'compare_policy_packages':dict(packages=[[item],[]],years=1),
        'validate_decision':dict(actions=[item]),'retrieve_evidence':dict(query='демография'),
        'explain_marl_policy':{}
    }
    assert set(requests)==llm.TOOLS
    start=dumps(api._pack({k:v for k,v in vars(w).items() if k!='rng'}))
    seed=dumps(w.rng.bit_generator.state)
    for name,args in requests.items():
        call={'tool':name,'args':dict(region=0,**args)}
        assert llm._tool_valid(call)
        result=advisor.tool(w,0,json.dumps(call),campaign_root)
        assert dumps(result)
        call['args']['region']=1
        with pytest.raises(ValueError):
            advisor.tool(w,0,call,campaign_root)
    for call in ({'tool':'get_budget_balance','args':{}},
                 {'tool':'get_action_cost','args':{'region':0,'action_id':'UNKNOWN'}},
                 {'tool':'get_region_state','args':{'region':0,'delete':True}}):
        assert not llm._tool_valid(call)
    ans=advisor.answer(w,0,'Какова цена F06?',campaign_root)
    assert 'F06' in ans['explanation'] and ans['confirmation_required']
    assert ans['critic']['independent']['status']=='disabled'
    assert start==dumps(api._pack({k:v for k,v in vars(w).items() if k!='rng'}))
    assert seed==dumps(w.rng.bit_generator.state)


def test_federal_procedures_and_succession(campaign_root):
    start=api.initialize_world({},73)
    wid=start['world_id']
    api.activate_federal_executive_mode(wid,['president','envoy:1','envoy'])
    with pytest.raises(api.DecisionError):
        api.submit_decision(wid,'president',{'procedures':['dismissal']},2026,1)
    with pytest.raises(api.DecisionError):
        api.submit_decision(wid,'envoy',{'procedures':['working_group','working_group']},2026,1)
    assert api.get_observation(wid,'envoy:1')['observed']['name']=='СЗФО'
    w=api.POOL[wid]['w']
    w.violations[1]=2
    w.audit[1]=.9
    with pytest.raises(api.DecisionError):
        api.submit_decision(wid,'president',{'remove':[1]},2026,1)
    w.governance['findings']['1']=dict(office=0,count=2,first=2025,last=2026)
    api.submit_decision(wid,'president',{'remove':[1],'procedures':['dismissal','appoint_acting_governor']},2026,1)
    api.submit_decision(wid,'envoy:1',{'procedures':['working_group']},2026,1)
    result=api.resolve_year(wid,2026,1)
    assert len(result['procedures'])==3
    assert result['regions'][1]['office']==1
    assert any(n['event']=='loss_of_trust' and n['appeal'] for n in result['notices'])
    w=api.POOL[wid]['w']
    assert w.violations[1]==0 and w.audit[1]==0
