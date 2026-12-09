"""The race server (spec 14: §108 to §113): sessions over WebSocket, sampling,
records, statistics, security and the pool job. No torch: the ghosts here are
scripted."""
import json
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

pytest.importorskip('fastapi')

from game import Game, Level
from game.level import level_hash
from game.replay import rle_encode, simulate
from game.rules import restart_keep_clock
from rl.ghosts import store_level

from dashboard_helpers import WRITE_HEADERS, client, wait_for

NOOP, RIGHT, RIGHT_JUMP = 0, 2, 5
URL = 'ws://127.0.0.1:8765/api/race/play'
ORIGIN = {'origin': 'http://127.0.0.1:8765'}


def level():
    """Two rooms on one floor, an enemy standing in the first and the gem in
    the second."""
    return Level.from_dict({
        'version': 1, 'name': 'race test', 'width': 480, 'height': 160,
        'player_spawn': [16, 128], 'gem': [440, 132], 'platforms': [[0, 144, 480, 16]],
        'hazards': [], 'max_steps': 900,
        'movers': [{'kind': 'enemy', 'from': [120, 132], 'to': [120, 132], 'size': [12, 12],
                    'speed': 1}],
        'metadata': {'generator': {'kind': 'pcg_rooms'},
                     'rooms': [{'box': [0, 0, 30, 20]}, {'box': [30, 0, 30, 20]}]}})


def pilot(x, deaths):
    """Walks into the enemy once, then jumps over it."""
    return RIGHT_JUMP if deaths and 90 <= x <= 130 else RIGHT


def expected_game(lv):
    """What the engine does with ``pilot``, without the server."""
    game, deaths, actions, rooms = Game(lv), 0, [], [0, None]
    while not (game.is_won or game.is_timeout):
        a = pilot(game.player.x, deaths)
        game.step(a)
        actions.append(a)
        if game.is_dead:
            deaths += 1
            restart_keep_clock(game)
        elif rooms[1] is None and game.player.x + 6 >= 240:
            rooms[1] = game.step_count
    return game, deaths, actions, rooms


def add_ghost(runs, preset, seed, wait=0, model_id='net', lv=None):
    """A synthetic ghost: waits ``wait`` env steps, then plays like ``pilot``."""
    lv = lv or level()
    out = runs / 'race'
    store_level(out, lv, preset, seed)
    _, _, actions, _ = expected_game(lv)
    # in env steps of one frame, so that it is exactly ``pilot``
    rle = rle_encode([NOOP] * wait + actions)
    t = simulate(lv, rle, frame_skip=1, respawn='start')
    ghost = {'schema': 1, 'model_id': model_id, 'preset': preset, 'seed': seed,
             'level_hash': level_hash(lv), 'frame_skip': 1, 'respawn': 'start', 'actions': rle,
             'outcome': t.result, 'frames': t.engine_steps, 'deaths': t.deaths,
             'gem_frame': t.gem_step, 'room_frames': list(t.room_frames), 'rooms': 2,
             'verified': True}
    folder = out / 'ghosts' / model_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{preset}_{seed}.json').write_text(json.dumps(ghost))
    (out / 'models.json').write_text(json.dumps(
        {'default': model_id, 'models': [{'id': model_id, 'label': 'Net', 'path': 'x'}]}))
    return ghost


def make_client(runs, **options):
    runs.mkdir(parents=True, exist_ok=True)
    return client(runs, race_options={'countdown_s': 0.0, 'lockstep': True, **options})


def connect(c, headers=ORIGIN, token='tok'):
    # a copy: the test client writes the handshake headers into the dict it gets
    return c.websocket_connect(URL, headers=dict(headers), subprotocols=['gtg', f'token.{token}'])


def start(ws, preset='rooms_mv_4', seed=77000000, mode='sample', player='ana', model_id='net'):
    ws.send_json({'type': 'start', 'preset': preset, 'seed': seed, 'model_id': model_id,
                  'mode': mode, 'player': player, 'client': {'ua': 'pytest'}})
    return ws.receive_json()


def play_through(ws):
    """Drive a started race to its end with ``pilot``; returns (frames, end)."""
    assert [ws.receive_json()['n'] for _ in range(3)] == [3, 2, 1]
    x, deaths, seq, frames = 16, 0, 0, []
    while True:
        action = pilot(x, deaths)
        seq += 1
        ws.send_json({'type': 'keys', 'seq': seq, 'left': False, 'right': True,
                      'jump': action == RIGHT_JUMP})
        frame = ws.receive_json()
        assert frame['type'] == 'frame' and frame['keys_seq'] == seq
        frames.append(frame)
        deaths = frame['deaths']
        x = 16 if frame.get('died') else frame['x']
        if frame['flags'] & 8:
            return frames, ws.receive_json()


# -- a whole race ------------------------------------------------------------------

@pytest.mark.parametrize('wait,winner', [(40, 'human'), (0, 'tie')])
def test_a_scripted_race_is_exact_verified_and_judged_against_the_ghost(tmp_path, wait, winner):
    lv = level()
    ghost = add_ghost(tmp_path, 'rooms_mv_4', 77000000, wait=wait)
    game, deaths, actions, rooms = expected_game(lv)
    assert game.is_won and deaths == 1 and ghost['outcome'] == 'won'
    c, app = make_client(tmp_path)
    with c, connect(c) as ws:
        assert ws.accepted_subprotocol == 'gtg'
        ready = start(ws)
        assert ready['type'] == 'ready' and ready['attempt'] == 1
        assert ready['level']['hash'] == level_hash(lv)
        assert ready['ghost']['trajectory']['engine_steps'] == ghost['frames']
        assert ready['ghost']['room_frames'] == ghost['room_frames']
        frames, end = play_through(ws)
    assert len(frames) == game.step_count
    assert sum(bool(f.get('died')) for f in frames) == 1
    assert [f['split'] for f in frames if 'split' in f] == [{'room': 2, 'frame': rooms[1]}]
    assert end['type'] == 'end' and end['verified'] is True
    assert (end['result'], end['frames'], end['deaths']) == ('won', game.step_count, 1)
    assert end['head_to_head'] == winner
    assert end['delta_frames'] == game.step_count - ghost['frames']
    assert end['room_frames'] == rooms and end['late_steps'] == 0

    saved = c.get(f"/api/race/races/{end['race_id']}").json()
    assert saved['actions'] == rle_encode(actions) and saved['frame_skip'] == 1
    assert saved['player'] == 'ana' and saved['seed_range'] == 'pool' and saved['verified']
    row = json.loads((tmp_path / 'race' / 'rows' / 'ana' / 'rooms_mv_4_77000000.json').read_text())
    assert (row['outcome'], row['frames'], row['deaths'], row['rooms_reached']) == (
        'won', game.step_count, 1, 2)
    # the race and the ghost can be watched in the replay player
    for rid in (f"_race/{end['race_id']}", '_ghost/net~rooms_mv_4~77000000'):
        meta = c.get(f'/api/replays/{rid}').json()
        assert meta['env']['respawn'] == 'start'
        traj = c.get(f'/api/replays/{rid}/trajectory?cam=follow').json()
        assert traj['result'] == 'won' and len(traj['cam']) == len(traj['xy'])
        assert c.get(f"/api/levels/by-hash/{meta['level']['hash']}").status_code == 200
    traj = c.get(f"/api/race/races/{end['race_id']}/trajectory").json()
    assert traj['engine_steps'] == game.step_count
    assert 'race' not in [r['name'] for r in c.get('/api/runs').json()['runs']]


def test_a_slower_human_loses(tmp_path):
    lv = level()
    add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    fast, _ = make_client(tmp_path)
    with fast, connect(fast) as ws:
        start(ws)
        assert [ws.receive_json()['type'] for _ in range(3)] == ['countdown'] * 3
        for seq in range(1, 31):                       # half a second standing still
            ws.send_json({'type': 'keys', 'seq': seq, 'left': False, 'right': False,
                          'jump': False})
            ws.receive_json()
        x, deaths = 16, 0
        while True:
            ws.send_json({'type': 'keys', 'seq': 31, 'left': False, 'right': True,
                          'jump': pilot(x, deaths) == RIGHT_JUMP})
            frame = ws.receive_json()
            deaths, x = frame['deaths'], 16 if frame.get('died') else frame['x']
            if frame['flags'] & 8:
                break
        end = ws.receive_json()
    game = expected_game(lv)[0]
    assert end['head_to_head'] == 'ghost' and end['delta_frames'] == end['frames'] - game.step_count
    assert end['delta_frames'] > 0 and end['verified']


def test_leaving_abandons_the_race_and_counts_as_an_attempt(tmp_path):
    add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    c, app = make_client(tmp_path)
    with c:
        with connect(c) as ws:
            race_id = start(ws)['race_id']
            for _ in range(3):
                ws.receive_json()
            ws.send_json({'type': 'keys', 'seq': 1, 'left': False, 'right': True, 'jump': False})
            ws.receive_json()
        records = app.state.race.records
        assert wait_for(lambda: records.get(race_id)['ended_at'] is not None)
        saved = records.get(race_id)
        assert (saved['result'], saved['frames'], saved['steps']) == ('abandoned', None, 1)
        assert saved['head_to_head'] is None and saved['verified']
        assert not (tmp_path / 'race' / 'rows').exists()
        with connect(c) as ws:
            ready = start(ws, mode='repeat')
            assert ready['attempt'] == 2
            ws.send_json({'type': 'abort'})
            while (message := ws.receive_json())['type'] != 'end':
                pass
            assert message['result'] == 'abandoned'


def test_a_race_that_does_not_resimulate_is_not_verified(tmp_path):
    from dashboard.race import Session, race_stats
    session = Session(level())
    for _ in range(20):
        session.step(False, True, False)
    assert session.finish()['verified'] is True
    session.deaths += 1                                  # a bug in the live game
    assert session.finish()['verified'] is False
    record = {'preset': 'rooms_mv_4', 'seed': 1, 'player': 'ana', 'result': 'won', 'frames': 10,
              'verified': False, 'attempt': 1, 'head_to_head': 'human', 'delta_frames': -1,
              'ghost': {'outcome': 'won', 'frames': 11}}
    total = race_stats([record], [record])['total']
    assert total['unverified'] == 1 and total['finished'] == 0 and total['races'] == 0


def test_the_pool_refuses_a_map_that_changed_and_training_seeds(tmp_path):
    ghost = add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    add_ghost(tmp_path, 'rooms_mv_4', 3000001)
    cached = tmp_path / 'race' / 'levels' / f"{ghost['level_hash'].split(':')[1]}.json"
    data = json.loads(cached.read_text())
    data['gem'] = [430, 132]
    cached.write_text(json.dumps(data))
    c, app = make_client(tmp_path)
    assert (('rooms_mv_4', 3000001)) not in app.state.race.pool.ghosts('net')
    assert c.get('/api/race/next?player=ana&preset=rooms_mv_4').json()['map'] is None
    assert 'level hash' in (tmp_path / 'race' / 'rejected.jsonl').read_text()
    maps = c.get('/api/race/pool?preset=rooms_mv_4').json()['maps']
    assert [(m['seed'], m['playable'], m['reason']) for m in maps] == [
        (3000001, False, 'training seed'), (77000000, False, 'level rejected')]
    with c, connect(c) as ws:
        assert start(ws)['type'] == 'error'


# -- sampling ----------------------------------------------------------------------

def test_sampling_serves_maps_in_seed_order_and_records_skips(tmp_path):
    for seed in (77000002, 77000000, 77000001, 70000000):
        add_ghost(tmp_path, 'rooms_mv_4', seed)
    c, app = make_client(tmp_path)

    def nxt(preset='rooms_mv_4'):
        return c.get(f'/api/race/next?player=Ana&preset={preset}').json()['map']

    def skip(seed):
        return c.post('/api/race/skip', headers=WRITE_HEADERS,
                      json={'player': 'ana', 'preset': 'rooms_mv_4', 'seed': seed,
                            'model_id': 'net'})
    assert nxt() == {'preset': 'rooms_mv_4', 'seed': 77000000}
    assert skip(77000001).status_code == 409                 # only the next one
    assert skip(77000000).json()['result'] == 'skipped'
    assert nxt()['seed'] == 77000001
    with c:
        with connect(c) as ws:
            assert start(ws, seed=77000002)['code'] == 'not_next'
        with connect(c) as ws:
            assert start(ws, seed=77000002, mode='repeat')['code'] == 'not_played'
        with connect(c) as ws:
            assert start(ws, seed=77000001)['attempt'] == 1
            play_through(ws)
        assert nxt()['seed'] == 77000002
        with connect(c) as ws:
            assert start(ws, seed=77000001, mode='repeat')['attempt'] == 2
            play_through(ws)
    presets = c.get('/api/race/pool?player=ana').json()['presets']['rooms_mv_4']
    # 70000000 is playable in "Libre" but is not part of the human pool
    assert (presets['playable'], presets['pool'], presets['unplayed']) == (4, 3, 1)
    stats = c.get('/api/race/stats?player=ana&mode=sample').json()
    assert stats['total']['skipped'] == 1 and stats['total']['finished'] == 1
    everything = c.get('/api/race/stats?player=ana&first_only=false').json()
    assert everything['total']['finished'] == 2
    assert [p['attempt'] for p in everything['learning']['maps'][0]['points']] == [1, 2]
    text = c.get('/api/race/export.csv?player=ana').text.splitlines()
    assert text[0].startswith('race_id,player,mode,preset,seed') and len(text) == 4
    exported = c.get('/api/race/export.json?player=ana&result=won').json()['races']
    assert len(exported) == 2 and all(r['actions'] for r in exported)


def test_mix_rotates_between_presets_in_a_fixed_order(tmp_path):
    for preset in ('rooms_mv_8', 'rooms_mv_4'):
        for seed in (77000000, 77000001):
            add_ghost(tmp_path, preset, seed)
    c, _ = make_client(tmp_path)
    served = []
    for _ in range(4):
        m = c.get('/api/race/next?player=ana&preset=mix').json()['map']
        served.append((m['preset'], m['seed']))
        with c, connect(c) as ws:
            start(ws, preset=m['preset'], seed=m['seed'])
            ws.send_json({'type': 'abort'})
            while ws.receive_json()['type'] != 'end':
                pass
    assert served == [('rooms_mv_4', 77000000), ('rooms_mv_8', 77000000),
                      ('rooms_mv_4', 77000001), ('rooms_mv_8', 77000001)]


def test_player_names_are_folder_safe(tmp_path):
    from dashboard.race import RaceError, player_name
    assert player_name(' Héctor ') == 'héctor'
    for bad in ('', '..', 'a/b', '_x', 'x' * 33, None):
        with pytest.raises(RaceError):
            player_name(bad)
    c, _ = make_client(tmp_path)
    assert c.get('/api/race/next?player=../x&model_id=net').status_code in (404, 422)


# -- statistics ------------------------------------------------------------------------

def test_statistics_on_known_data():
    from dashboard.race import head_to_head, race_stats
    assert head_to_head('won', 90, 'won', 100) == ('human', -10)
    assert head_to_head('won', 100, 'won', 100) == ('tie', 0)
    assert head_to_head('timeout', 500, 'won', 100) == ('ghost', None)
    assert head_to_head('won', 100, 'timeout', 500) == ('human', None)
    assert head_to_head('timeout', 500, 'timeout', 500) == ('both_timeout', None)
    assert head_to_head('abandoned', None, 'won', 100) == (None, None)

    def race(seed, result, frames, ghost_frames, ghost='won'):
        winner, delta = head_to_head(result, frames, ghost, ghost_frames)
        return {'preset': 'rooms_mv_4', 'seed': seed, 'player': 'ana', 'attempt': 1,
                'result': result, 'frames': frames, 'verified': True, 'head_to_head': winner,
                'delta_frames': delta, 'ghost': {'outcome': ghost, 'frames': ghost_frames}}
    # the human completes 6 of 8: beats the network twice, is slower four times
    records = [race(1, 'won', 90, 100), race(2, 'won', 80, 100)]
    records += [race(3 + i, 'won', 120 + 10 * i, 100) for i in range(4)]
    records += [race(7, 'timeout', 900, 100), race(8, 'timeout', 900, 100)]
    records += [race(9, 'abandoned', None, 100),
                dict(race(10, 'abandoned', None, 100), result='skipped', verified=None)]
    s = race_stats(records, records)['total']
    assert (s['finished'], s['abandoned'], s['skipped'], s['maps']) == (8, 1, 1, 9)
    assert (s['human']['k'], s['human']['n'], s['ghost']['k']) == (6, 8, 8)
    assert s['human']['lo'] == pytest.approx(0.4093, abs=1e-4)      # Wilson 6/8
    assert s['human']['hi'] == pytest.approx(0.9285, abs=1e-4)
    assert s['human_frames']['median'] == 125 and s['ghost_frames']['median'] == 100
    assert (s['h2h']['wins'], s['h2h']['losses'], s['h2h']['ties']) == (2, 6, 0)
    assert s['h2h']['p'] == pytest.approx(2 * (1 + 8 + 28) / 256)
    assert (s['delta']['n'], s['delta']['median']) == (6, 25)
    assert s['delta']['p'] == pytest.approx(2 * (1 + 6 + 15) / 64)


# -- limits and security ---------------------------------------------------------------

def test_at_most_two_races_at_once(tmp_path):
    add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    c, _ = make_client(tmp_path)
    with c, connect(c) as a, connect(c) as b:
        assert start(a, mode='free')['type'] == 'ready'
        assert start(b, mode='free')['type'] == 'ready'
        with connect(c) as third:
            assert third.receive_json()['code'] == 'busy'
        for ws in (a, b):
            ws.send_json({'type': 'abort'})
            while ws.receive_json()['type'] != 'end':
                pass


@pytest.mark.parametrize('headers,token', [
    ({'origin': 'http://evil.example'}, 'tok'),
    ({}, 'tok'),
    (ORIGIN, 'wrong'),
    ({'host': 'evil.example', 'origin': 'http://evil.example'}, 'tok'),
])
def test_the_socket_needs_loopback_origin_and_token(tmp_path, headers, token):
    from starlette.websockets import WebSocketDisconnect
    add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    c, _ = make_client(tmp_path)
    with pytest.raises(WebSocketDisconnect) as refused:
        with connect(c, headers=headers, token=token) as ws:
            ws.receive_json()
    assert refused.value.code == 1008
    assert not (tmp_path / 'race' / 'human').exists()


def test_skipping_needs_the_token(tmp_path):
    add_ghost(tmp_path, 'rooms_mv_4', 77000000)
    c, _ = make_client(tmp_path)
    body = {'player': 'ana', 'preset': 'rooms_mv_4', 'seed': 77000000, 'model_id': 'net'}
    assert c.post('/api/race/skip', json=body).status_code == 403
    assert not (tmp_path / 'race' / 'human').exists()


def test_the_pool_job_only_passes_flags_the_generator_has(tmp_path):
    from dashboard import job_schema
    from rl.ghosts import parse_args
    args = job_schema.validate('race-pool', {'model_id': 'net', 'num': 5, 'workers': 2,
                                             'start_seed': 77000000,
                                             'presets': 'rooms_mv_4,rooms_mv_8_hard'})
    argv = job_schema.argv('race-pool', args, sys.executable, str(tmp_path))
    assert argv[:3] == [sys.executable, '-m', 'rl.ghosts']
    parsed = parse_args(argv[3:])
    assert (parsed.model_id, parsed.num, parsed.out) == ('net', 5, str(tmp_path / 'race'))
    assert job_schema.validate('race-pool', {'model_id': 'net'})['presets'].startswith('rooms_mv_4')
    for bad in ({}, {'model_id': 'net', 'model': '/tmp'}, {'model_id': 'net', 'out': '/tmp'},
                {'model_id': 'net', 'presets': 'rooms_mv_4;rm'},
                {'model_id': 'net', 'start_seed': 3000000}):
        with pytest.raises(job_schema.JobError):
            job_schema.validate('race-pool', bad)
    c, _ = make_client(tmp_path)
    r = c.post('/api/jobs', headers=WRITE_HEADERS,
               json={'kind': 'race-pool', 'args': {'model_id': 'nobody'}})
    assert r.status_code in (404, 409, 503)
