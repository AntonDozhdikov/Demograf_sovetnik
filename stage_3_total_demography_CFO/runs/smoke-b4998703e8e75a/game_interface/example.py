"""Из корня восстановленного комплекта после установки пакета."""
import json
from pathlib import Path

from total_demography import api


if __name__ == '__main__':
    api.bind(Path(__file__).resolve().parents[1])
    start = api.initialize_world({'players': {'player': ['governor:0']}}, seed=73)
    world = start['world_id']
    with api.as_user('player'):
        turn = api.get_observation(world, 'governor:0')
        api.submit_decision(world, 'governor:0',
                            {'actions': [{'action_id': 'F06', 'scale': 20}]},
                            turn['year'], turn['revision'])
    result = api.resolve_year(world, turn['year'], turn['revision'])
    print(json.dumps({'policy': start['policy'], 'region': result['regions'][0]}, ensure_ascii=False))
