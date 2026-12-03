"""PPO baseline smoke test: a few tiny updates run end to end on the CPU and
write their outputs; learning itself is measured by the runs, not by tests."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from rl import ppo  # noqa: E402


@pytest.mark.parametrize('extra', [['--levels', '4'],
                                   ['--preset', 'tiny', '--num-levels', '3',
                                    '--eval-levels', '3'],
                                   ['--levels', '4', '--recurrent', '--compact-encoder',
                                    '--sequence-length', '8']])
def test_ppo_runs_end_to_end(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args([*extra, '--total-steps', '128', '--num-envs', '4',
                           '--num-steps', '16', '--minibatches', '2', '--epochs', '1',
                           '--eval-episodes', '2', '--eval-envs', '2', '--eval-every', '1',
                           '--device', 'cpu', '--threads', '1', '--name', 'smoke'])
    result = ppo.train(args)
    out = tmp_path / 'runs' / 'smoke'
    # status.json and metrics.jsonl are always written (observable training);
    # the four original files keep their format.
    assert {p.name for p in out.iterdir()} == {'config.json', 'progress.csv',
                                               'eval.json', 'model.pt',
                                               'status.json', 'metrics.jsonl'}
    assert json.loads((out / 'status.json').read_text())['state'] == 'finished'
    assert json.loads((out / 'eval.json').read_text()) == result
    rows = (out / 'progress.csv').read_text().splitlines()
    assert len(rows) == 1 + 2                       # header + one row per update
    from rl.rollout import builtin_ref, load_policy, run_episodes, verify

    policy = load_policy(out / 'model.pt')
    assert (policy.agent.memory is not None) == args.recurrent
    if args.recurrent:
        refs = [builtin_ref(4)] * 2
        episodes = run_episodes(policy, refs, greedy=True, n_envs=1)
        assert episodes[0].actions == episodes[1].actions
        for episode in episodes:
            verify(episode, policy.frame_skip)


def test_gae_does_not_bootstrap_across_episode_ends():
    # One env, three steps; the episode ends at t=1. With gamma=lambda=1 the
    # advantage at t=0 sums rewards 0..1 only, never the next episode's value.
    rew = torch.tensor([[1.0], [2.0], [4.0]])
    done = torch.tensor([[0.0], [1.0], [0.0]])
    adv = ppo.compute_gae(rew, done, torch.zeros(3, 1), torch.tensor([10.0]), 1.0, 1.0)
    assert adv.squeeze().tolist() == [3.0, 2.0, 14.0]


def test_rnd_and_gem_events_use_terminal_observation_before_reset():
    import numpy as np

    obs = {'grid': np.array([[[[0]]], [[[1]]]])}
    info = {'final_obs': {'grid': np.array([[[[2]]], [[[0]]]])},
            'gem_collected_event': np.array([False, True]),
            'final_info': {'gem_collected_event': np.array([True, False])}}
    done = np.array([True, False])
    assert ppo.transition_grids(obs, info, done).reshape(-1).tolist() == [2, 1]
    assert ppo.gem_events(info, done).tolist() == [True, True]
    assert obs['grid'].reshape(-1).tolist() == [0, 1]


def test_rnd_checkpoint_resumes_curiosity_and_preserves_target(tmp_path):
    args = ['--runs-dir', str(tmp_path), '--name', 'rnd', '--levels', '4',
            '--threads', '1', '--device', 'cpu', '--num-envs', '2', '--num-steps', '4',
            '--minibatches', '1', '--epochs', '1', '--eval-episodes', '1']
    ppo.train(ppo.parse_args([*args, '--compact-encoder', '--rnd-coef', '0.25',
                             '--total-steps', '8', '--ckpt-every', '1']))
    resume = ppo.parse_args([*args, '--resume', '--total-steps', '16'])
    resume._explicit = {'total_steps'}
    ppo.train(resume)
    ckpt = tmp_path / 'rnd' / 'ckpt'
    first, second = [torch.load(ckpt / f'update_{i:06d}.pt', weights_only=False)['rnd']
                     for i in (1, 2)]
    assert first['normalization']['count'] == 8
    assert second['normalization']['count'] == 16
    for key, value in first['model'].items():
        if key.startswith('target.'):
            assert torch.equal(value, second['model'][key])
    assert not torch.equal(first['model']['predictor.2.weight'], second['model']['predictor.2.weight'])


def test_recurrent_sequence_matches_step_features_across_resets():
    torch.set_num_threads(1)
    agent = ppo.Agent((5, 21, 31), 12, 6, compact=True, recurrent=True)
    grid = torch.randint(2, (4, 3, 5, 21, 31), dtype=torch.uint8)
    vec = torch.rand(4, 3, 12)
    memory = torch.randn_like(agent.initial_memory(3))
    resets = torch.tensor([[True, False, False], [False, False, True],
                           [False, False, False], [False, True, False]])
    expected = []
    carry = memory
    for t in range(4):
        z, carry = agent.step_features(grid[t], vec[t], carry.masked_fill(resets[t, :, None], 0))
        expected.append(z)
    actual = agent.sequence_features(grid, vec, memory, resets)
    torch.testing.assert_close(actual, torch.stack(expected))
    actual[-1].sum().backward()
    assert agent.memory.weight_hh_l0.grad.abs().sum() > 0


def test_detached_critic_updates_only_its_head():
    agent = ppo.Agent((5, 21, 31), 12, 6)
    grid, vec = torch.ones(2, 5, 21, 31), torch.ones(2, 12)
    _, logp, _, value = agent.act(grid, vec, detach_critic=True)
    value.sum().backward()
    assert agent.critic.bias.grad is not None
    assert all(p.grad is None for p in agent.body.parameters())
    logp.sum().backward()
    assert agent.body[0].weight.grad.abs().sum() > 0


def test_gae_discounts_with_gamma_and_lambda():
    rew = torch.tensor([[0.0], [1.0]])
    val = torch.tensor([[0.5], [0.25]])
    adv = ppo.compute_gae(rew, torch.zeros(2, 1), val, torch.tensor([2.0]), 0.5, 0.5)
    d1 = 1.0 + 0.5 * 2.0 - 0.25          # 1.75
    d0 = 0.0 + 0.5 * 0.25 - 0.5          # -0.375
    assert adv.squeeze().tolist() == pytest.approx([d0 + 0.25 * d1, d1])


def test_init_from_uses_only_model_weights(tmp_path):
    from rl.rollout import load_policy

    torch.set_num_threads(1)
    source = tmp_path / 'source.pt'
    source_model = ppo.Agent((5, 21, 31), 12, 6)
    torch.save({'model': source_model.state_dict(), 'config': {'gamma': 0.1},
                'update': 12}, source)
    # A zero learning rate lets us compare every exported weight after training.
    args = ppo.parse_args(['--init-from', str(source), '--runs-dir', str(tmp_path),
                           '--name', 'fresh', '--levels', '1', '--threads', '1',
                           '--device', 'cpu', '--num-envs', '2', '--num-steps', '4',
                           '--total-steps', '8', '--minibatches', '1', '--epochs', '1',
                           '--eval-episodes', '1', '--lr', '0', '--discounted-shaping'])
    ppo.train(args)
    run = tmp_path / 'fresh'
    policy = load_policy(run / 'model.pt')
    for k, v in policy.agent.state_dict().items():
        assert torch.equal(v, source_model.state_dict()[k])
    assert policy.config['init_from'] == str(source)
    assert policy.env_kwargs()['shaping_gamma'] == args.gamma
    assert json.loads((run / 'status.json').read_text())['update'] == 1
    with pytest.raises(SystemExit, match='fresh output'):
        ppo.train(args)


def test_coarse_transfer_preserves_policy_then_learns_and_reloads(tmp_path):
    from rl.rollout import builtin_ref, load_policy, run_episodes

    torch.set_num_threads(1)
    torch.manual_seed(41)
    old = ppo.Agent((5, 21, 31), 12, 6)
    expanded = ppo.Agent((10, 21, 31), 12, 6)
    expanded.initialise_from(old.state_dict())
    grid = torch.randint(2, (3, 10, 21, 31), dtype=torch.uint8)
    vec = torch.rand(3, 12)
    local = old._features(grid[:, :5], vec)
    dual = expanded._features(grid, vec)
    torch.testing.assert_close(expanded.actor(dual), old.actor(local))
    torch.testing.assert_close(expanded.critic(dual), old.critic(local))
    source = tmp_path / 'local.pt'
    torch.save({'model': old.state_dict()}, source)
    args = ppo.parse_args(['--coarse-view', '--init-from', str(source), '--runs-dir', str(tmp_path),
                           '--name', 'dual', '--levels', '1', '--threads', '1', '--device', 'cpu',
                           '--num-envs', '2', '--num-steps', '8', '--total-steps', '16',
                           '--minibatches', '1', '--epochs', '1', '--eval-episodes', '1'])
    ppo.train(args)
    policy = load_policy(tmp_path / 'dual' / 'model.pt')
    assert torch.count_nonzero(policy.agent.cnn[0].weight[:, 5:]) > 0
    assert len(run_episodes(policy, [builtin_ref(1)], greedy=True)) == 1


def test_mix_preset_allocates_training_slots_and_keeps_primary_evaluation():
    args = ppo.parse_args(['--preset', 'large', '--mix-preset', 'small'])
    primary = ppo.level_source(args)
    secondary = ppo.LevelDistribution(ppo.PRESETS['small'], args.start_seed, args.num_levels)
    for other, expected in [(secondary, [480, 480, 960, 960, 960]), (None, [960] * 5)]:
        envs = ppo.make_vec_env(primary, 5, args, secondary=other)
        try:
            for seed in (1, 2):
                envs.reset(seed=seed)
                assert [env.level.width for env in envs.envs] == expected
        finally:
            envs.close()


def _tiny(tmp_path, name, *extra):
    return ppo.parse_args(['--runs-dir', str(tmp_path), '--name', name, '--levels', '1',
                           '--threads', '1', '--device', 'cpu', '--num-envs', '2',
                           '--num-steps', '8', '--minibatches', '1', '--epochs', '2',
                           '--eval-episodes', '1', *extra])


def test_value_warmup_trains_only_the_critic_head(tmp_path):
    from rl.rollout import load_policy

    torch.set_num_threads(1)
    source = tmp_path / 'source.pt'
    start = ppo.Agent((5, 21, 31), 12, 6)
    torch.save({'model': start.state_dict()}, source)
    ppo.train(_tiny(tmp_path, 'warm', '--init-from', str(source), '--total-steps', '32',
                    '--value-warmup', '2', '--lr', '1e-2'))
    trained = load_policy(tmp_path / 'warm' / 'model.pt').agent.state_dict()
    for k, v in start.state_dict().items():
        assert torch.equal(v, trained[k]) == (not k.startswith('critic')), k


def test_kickstart_pulls_the_policy_towards_the_teacher(tmp_path):
    from rl.rollout import load_policy

    torch.set_num_threads(1)
    torch.manual_seed(5)
    teacher, student = ppo.Agent((5, 21, 31), 12, 6), ppo.Agent((5, 21, 31), 12, 6)
    with torch.no_grad():
        teacher.actor.weight.normal_(0, 1.0)         # a confident, different policy
    for agent, name in ((teacher, 'teacher.pt'), (student, 'student.pt')):
        torch.save({'model': agent.state_dict()}, tmp_path / name)
    args = _tiny(tmp_path, 'kick', '--init-from', str(tmp_path / 'student.pt'),
                 '--kickstart', str(tmp_path / 'teacher.pt'), '--kickstart-coef', '50',
                 '--ent-coef', '0', '--total-steps', '64', '--lr', '1e-3')
    envs = ppo.make_vec_env(ppo.level_source(args), 2, args)
    obs, _ = envs.reset(seed=1)
    frames = [ppo.to_tensors(obs, 'cpu')]
    for _ in range(15):                         # states like the ones it trains on
        obs, *_ = envs.step(envs.action_space.sample())
        frames.append(ppo.to_tensors(obs, 'cpu'))
    envs.close()
    grid = torch.cat([g for g, _ in frames])
    vec = torch.cat([v for _, v in frames])

    def kl(agent):
        with torch.no_grad():
            t = torch.log_softmax(teacher.actor(teacher._features(grid, vec)), -1)
            s = torch.log_softmax(agent.actor(agent._features(grid, vec)), -1)
        return (t.exp() * (t - s)).sum(-1).mean().item()

    ppo.train(args)
    after = load_policy(tmp_path / 'kick' / 'model.pt').agent
    assert kl(after) < 0.7 * kl(student)


def test_training_door_sampler_uses_real_placement_and_preserves_ref():
    from types import SimpleNamespace
    import numpy as np

    class Sequence:
        def __init__(self):
            self.n = 0

        def sample(self, rng):
            self.n += 1
            self.last_ref = {'seed': self.n}
            return SimpleNamespace(metadata={'generator': {'config': {'door': 'route'}},
                                             'door_waypoint': (self.n - 1) % 2})

    for fraction in (0., 1.):
        sampler = ppo.DoorLayoutSampler(Sequence(), fraction)
        rng = np.random.default_rng(11)
        for _ in range(5):
            level = sampler.sample(rng)
            assert bool(level.metadata['door_waypoint']) == bool(fraction)
            assert sampler.last_ref['seed'] % 2 == int(not fraction)
        assert (sampler.total_count, sampler.route_count) == (5, int(5*fraction))


def test_training_door_sampler_leaves_evaluation_distribution_natural():
    from pcg import LevelDistribution
    args = ppo.parse_args(['--preset', 'v2_huge', '--num-levels', '0', '--train-route-fraction', '.75'])
    assert isinstance(ppo.level_source(args, test=True), LevelDistribution)
    assert isinstance(ppo.level_source(args), LevelDistribution)
    with pytest.raises(SystemExit):
        ppo.parse_args(['--preset', 'huge', '--train-route-fraction', '.75'])
