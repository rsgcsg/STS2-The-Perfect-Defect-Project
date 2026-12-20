"""Fast-chain launcher: layout -> placement, run profile, preflight decisions, readout."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

pytest.importorskip('fcntl', reason='Friday tools target POSIX Slurm')
FASTCHAIN = Path(__file__).resolve().parents[2] / 'tools/friday/fastchain'
PROFILE = FASTCHAIN / 'rl5-fastchain.toml'
SITE = FASTCHAIN / 'site.example.toml'


def load_fastchain():
    """The launcher's modules import each other by plain name (as launch.py does from its
    own directory). Load them as one set, then take the plain names back out of
    sys.modules and sys.path so they cannot shadow same-named modules of other tests."""
    names = ('run_profile', 'learner_config', 'layout', 'preflight', 'launch', 'readout',
             'cp_retention', 'supervise')
    saved_path = list(sys.path)
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(FASTCHAIN))
    try:
        loaded = [importlib.import_module(name) for name in names]
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        sys.path[:] = saved_path
    return loaded


run_profile, learner_config, layout, preflight, launch, readout, cp_retention, supervise = \
    load_fastchain()


def probe_row(node='gpu-a', gpus=3, free=3, cores=128, mem_g=500):
    return {'node': node, 'state': 'mixed', 'gpus': gpus, 'gpus_free': free,
            'cores_idle': cores, 'mem_free_g': mem_g}


def knobs(**changes):
    values = run_profile.values(run_profile.load_profile(PROFILE))
    values.update(changes)
    return values


def plan_for(cards=3, layout_spec=None, smoke=False, probe=None, env_cores=None,
             probe_only=True, long_run=False, **changes):
    return launch.build_plan('t1', knobs(**changes), run_profile.load_site(SITE), cards=cards,
                             card_type='A100-40', layout_spec=layout_spec, env_cores=env_cores,
                             smoke=smoke, probe_rows=probe or [probe_row()],
                             probe_only=probe_only, long_run=long_run)


FROZEN = json.loads((Path(__file__).resolve().parents[1] / 'configs/rl5.json').read_text())


def gate_base():
    """A gate learner-base.json as the cluster has it: the frozen recipe, levers off."""
    base = copy.deepcopy(FROZEN)
    for key in ('prepared_compile', 'prepared_kernels', 'prepared_bucket_rows'):
        base['performance'].pop(key)
    base.update({'max_versions': 100000, 'peer': {'kind': 'archive'}})
    base['segments']['warmup_artifact_id'] = 'f' * 64
    return base


def with_hp(config, coef, scope='combat_ticket'):
    """A learner config (gate base or frozen recipe) with c_hp = `coef` and its scope."""
    config = copy.deepcopy(config)
    config['loss']['hp_advantage_coef'] = coef
    config['loss']['hp_advantage_scope'] = scope
    return config


def gate_without_hp(*keys, config=None):
    """A gate learner-base.json (or `config`) from before the HP score (without c_hp and
    its scope)."""
    base = copy.deepcopy(config) if config is not None else gate_base()
    for key in keys or ('hp_advantage_coef', 'hp_advantage_scope'):
        del base['loss'][key]
    return base


# The RL5 model's state_dict bytes (hwcheck 11-19 budget: 16 x model = 0.32 GiB).
MODEL_BYTES = 21_474_836


def good_facts(plan):
    k = plan['knobs']
    return {'src_rev': f'{k["env_pkg_build"]}{"0" * 32}',
            'src_features': {name: True for name in launch.FEATURES},
            'src_checkout': {'git': True, 'head': 'c' * 40, 'dirty': False},
            'frozen_recipe': FROZEN, 'gate_learner_base': gate_base(),
            'gate_dataplane': {}, 'model_bytes': MODEL_BYTES,
            'compile_warmup_dumps': {p: True for p in plan['site']['compile_warmup_dumps']},
            'warmup_artifact': {'id': 'f' * 64, 'present': True, 'package_sha256': 'e' * 64},
            'start_model': {'package_sha256': 'e' * 64, 'training_identity': None},
            'env_pkg_rev': k['env_pkg_build'] + 'cdbd192d (int tip)',
            'gpu_test_start_seconds': 0.0, 'seeds_file_count': 10_000_000,
            'queue': {'fairshare': 0.5, 'priority_estimate': 15000, 'partitions': {
                'gpu': {'name': 'GPU-PARTITION', 'pending': 3, 'above': 0},
                'prep': {'name': 'CPU-PARTITION', 'pending': 2, 'above': 0}}},
            'env_candidate_sha256': k['env_candidate_artifact_sha256'] + '0' * 48,
            'secret_files': {'/x/auth.hex': 0o600, '/x/prep-auth.hex': 0o600}}


def by_name(results):
    return {r.name: r for r in results}


# ---------------- layout ----------------

def test_three_current_layouts_place_roles_on_the_planned_cards():
    one = layout.place('shared', 1, 'A100-40', service_cores=40, rank_cores=8)
    assert (one.service_card, one.train_cards, one.learner_visible, one.learner_device) == \
        (0, (0,), (0,), 'cuda')
    assert one.shared_inference_card and one.name == '1卡 · 推理训练共用 · A100-40'
    two = layout.place('1i+1t', 2, 'A100-40', service_cores=40, rank_cores=8)
    # single rank sees only its own card (c2b refused "cuda:1"; c2a landed on card 0)
    assert (two.service_card, two.learner_visible, two.learner_device, two.ranks) == \
        (0, (1,), 'cuda', 1)
    assert not two.shared_inference_card and two.gpu_cores == 48
    three = layout.place('1i+2t', 3, 'A100-80', service_cores=40, rank_cores=8)
    assert (three.train_cards, three.learner_visible, three.learner_device, three.ranks) == \
        ((1, 2), (0, 1, 2), 'cuda:1', 2)
    assert three.name == '3卡 · 1推理+2训练 · A100-80' and three.gpu_cores == 56
    explicit = layout.place('inference,train,train', 3, 'A100-40', service_cores=40,
                            rank_cores=8)
    assert explicit.learner_device == 'cuda:1'


@pytest.mark.parametrize('spec,cards,message', [
    ('shared', 2, "is one card"),
    ('1i+1t', 3, 'names 2 cards'),
    ('2i+1t', 3, 'exactly one inference'),
    ('inference', 1, 'no training card'),
    ('train,inference,train', 3, 'contiguous'),
    ('inference+train,train', 2, 'data-parallel rank on the inference card'),
    ('gpu,train', 2, 'each card is a'),
])
def test_invalid_layouts_are_refused(spec, cards, message):
    with pytest.raises(layout.LayoutError, match=message):
        layout.place(spec, cards, 'A100-40', service_cores=40, rank_cores=8)


def test_targets_attach_to_card_count_and_perfect_packing():
    assert layout.target(1, {'1': 14_000_000, '3': 30_000_000}, {})['target_rows_h'] == 14_000_000
    two = layout.target(2, {'1': 14_000_000, '3': 30_000_000}, {})
    assert two['target_rows_h'] is None and 'loss table' in two['note']
    assert round(layout.perfect_packing(3, 42_500_000, 18_500_000)) == 38_668_033


# ---------------- run profile ----------------

def test_repository_profile_and_example_site_validate():
    profile = run_profile.load_profile(PROFILE)
    assert set(profile) == set(run_profile.KNOBS)
    assert all(k['why'].strip() and k['measured'].strip() for k in profile.values())
    site = run_profile.load_site(SITE)
    assert set(site['gpu_types']) == {'A100-40', 'A100-80', 'a30'}


def test_site_refuses_every_top_level_key_outside_site(tmp_path):
    """A bare [eval_baselines] (or any other top-level key) was silently ignored."""
    baselines = (f'a0 = {{ plan = "/b/a0/plan.json", sha256 = "{"a" * 64}" }}\n'
                 f'a10 = {{ plan = "/b/a10/plan.json", sha256 = "{"b" * 64}" }}\n')
    site = tmp_path / 'site.toml'
    site.write_text(SITE.read_text() + '\n[site.eval_baselines]\n' + baselines)
    assert set(run_profile.load_site(site)['eval_baselines']) == {'a0', 'a10'}
    site.write_text(SITE.read_text() + '\n[eval_baselines]\n' + baselines)
    with pytest.raises(run_profile.ProfileError,
                       match=r'eval_baselines: top-level .*write it as \[site.eval_baselines\]'):
        run_profile.load_site(site)
    site.write_text('note = "x"\n' + SITE.read_text())
    with pytest.raises(run_profile.ProfileError, match='note: top-level key outside'):
        run_profile.load_site(site)


def test_gc_refreeze_threshold_is_a_knob_that_needs_gc_freeze():
    """F: the profile lowers the re-freeze threshold (online recompiles); the code
    default 200000 is the earlier constant and needs no source feature."""
    profile = run_profile.load_profile(PROFILE)
    assert profile['sgd_gc_refreeze_objects']['default'] == 200_000
    assert profile['sgd_gc_refreeze_objects']['value'] == 40_000
    assert preflight.required_features(plan_for(cards=3))['gc_refreeze']
    assert 'gc_refreeze' not in preflight.required_features(
        plan_for(cards=3, sgd_gc_refreeze_objects=200_000))
    with pytest.raises(run_profile.ProfileError, match='needs sgd_gc_freeze'):
        run_profile.load_profile(PROFILE, ['sgd_gc_freeze=false'])
    assert run_profile.values(run_profile.load_profile(PROFILE, [
        'sgd_gc_freeze=false', 'sgd_gc_refreeze_objects=200000']))['sgd_gc_freeze'] is False
    with pytest.raises(run_profile.ProfileError, match='sgd_gc_refreeze_objects'):
        run_profile.load_profile(PROFILE, ['sgd_gc_refreeze_objects=0'])


def test_overrides_are_validated_and_recorded():
    profile = run_profile.load_profile(PROFILE, ['services=4'])
    assert profile['services']['value'] == 4 and profile['services']['overridden_from'] == 6
    with pytest.raises(run_profile.ProfileError, match='unknown knob'):
        run_profile.load_profile(PROFILE, ['no_such=1'])
    with pytest.raises(run_profile.ProfileError, match='--set services'):
        run_profile.load_profile(PROFILE, ['services=many'])


def test_profile_refuses_unknown_missing_and_undocumented_knobs(tmp_path):
    text = PROFILE.read_text()
    bad = tmp_path / 'p.toml'
    bad.write_text(text + '\n[knobs.extra]\nvalue = 1\ndefault = 1\nwhy = "x"\nmeasured = "x"\n')
    with pytest.raises(run_profile.ProfileError, match='extra: unknown knob'):
        run_profile.load_profile(bad)
    line = next(x for x in text.splitlines() if x.startswith('services = '))
    bad.write_text(text.replace(line + '\n', ''))
    with pytest.raises(run_profile.ProfileError, match='services: missing'):
        run_profile.load_profile(bad)
    why = line[line.index('why = '):line.index(', measured')]
    bad.write_text(text.replace(line, line.replace(why, 'why = ""')))
    with pytest.raises(run_profile.ProfileError, match='services: why'):
        run_profile.load_profile(bad)
    bad.write_text(text.replace(line, line.replace('value = 6', 'value = "six"')))
    with pytest.raises(run_profile.ProfileError, match='services.value'):
        run_profile.load_profile(bad)


def test_env_lines_quote_and_encode():
    lines = run_profile.env_lines({'levers': True, 'service_kwargs': {'a': 1}, 'run': 'x y'})
    assert "export FC_LEVERS=1" in lines
    assert "export FC_SERVICE_KWARGS='{\"a\":1}'" in lines
    assert "export FC_RUN='x y'" in lines


# ---------------- launcher plan ----------------

def test_parse_probe_and_test_only():
    text = ('gpu-a mixed gpu:a100:3(S:0-1) gpu:a100:1(IDX:0) 20/108/0/128 515000 115000\n'
            'gpu-a mixed gpu:a100:3(S:0-1) gpu:a100:1(IDX:0) 20/108/0/128 515000 115000\n'
            'gpu-b drained gpu:a100:2 gpu:a100:0 0/64/0/64 250000 0\n')
    rows = launch.parse_probe(text, 'a100')
    assert rows[0] == {'node': 'gpu-a', 'state': 'mixed', 'gpus': 3, 'gpus_free': 2,
                       'cores_idle': 108, 'mem_free_g': 390}
    assert len(rows) == 2 and rows[1]['gpus_free'] == 0
    import time
    now = time.mktime(time.strptime('2026-11-13T10:00:00', '%Y-%m-%dT%H:%M:%S'))
    msg = 'sbatch: Job 1 to start at 2026-11-13T10:05:00 using 8 processors'
    assert launch.parse_test_only(msg, now) == 300
    assert launch.parse_test_only('sbatch: error: no', now) is None


def test_env_nodes_spread_evenly_and_slow_nodes_count_half():
    assert launch.balanced_env_nodes(19, 2, 6) == 18
    assert launch.balanced_env_nodes(19, 3, 6) == 18
    assert launch.balanced_env_nodes(5, 4, 6) == 3
    assert launch.split_slow(10, 0) == (10, 0)
    assert launch.split_slow(10, 4) == (8, 4)


def test_build_plan_derives_memory_guard_from_job_limit_and_falls_back():
    for cards in (1, 2, 3):
        plan = plan_for(cards=cards)
        limit = plan['job_mem_g'] * preflight.GIB
        assert plan['mem_guard_bytes'] == int(0.85 * limit)
        assert plan['mem_hard_bytes'] == int(0.95 * limit)
        assert plan['mem_guard_bytes'] < plan['mem_hard_bytes'] < limit
        # Non-reclaimable bound (learner budget) leaves >= 20% of the job below the guard.
        assert preflight.memory_estimate(plan, {}, MODEL_BYTES)['counted'] \
            <= 0.8 * plan['mem_guard_bytes']
    two = plan_for(cards=2)
    smaller = plan_for(cards=2, job_mem_g={'1': 160, '2': 100, '3': 240})
    assert smaller['mem_guard_bytes'] == int(0.85 * 100 * preflight.GIB)
    high = plan_for(cards=2, mem_guard_fraction=0.96)
    assert not preflight.check_memory(high, good_facts(high)).ok
    assert two['placement']['learner_device'] == 'cuda'
    assert (two['env_nodes_max'] * two['knobs']['env_aggregators']) % two['knobs']['services'] == 0
    none = plan_for(cards=3, probe=[probe_row(free=1)])
    assert none['gpu_nodes_free_now'] == [] and none['placement']['cards'] == 3
    fell = launch.build_plan('t1', knobs(), run_profile.load_site(SITE), cards=3,
                             card_type='A100-40', layout_spec=None, env_cores=None, smoke=False,
                             probe_rows=[probe_row(free=1)], fallback=True)
    assert fell['placement']['cards'] == 1 and fell['name'].startswith('1卡')
    smoke = plan_for(cards=3, smoke=True)
    assert smoke['wall_seconds'] == smoke['knobs']['smoke_wall_seconds']
    k = smoke['knobs']
    assert smoke['env_nodes_max'] == k['services'] // math.gcd(k['env_aggregators'],
                                                                k['services'])


def test_commands_and_job_env_carry_layout_without_secrets():
    plan = plan_for(cards=3)
    cmds = launch.commands(plan)
    assert '--gres=gpu:a100:3' in cmds['gpu']
    assert any(c == f'--export=ALL,FC_RUN={plan["run"]}' for c in cmds['gpu'])
    # The card type is partition + gres + constraint, never a node pinned from sinfo.
    assert '--constraint=A100-40-NODE-FEATURE' in cmds['gpu']
    assert not any(c.startswith('--nodelist') for c in cmds['gpu'])
    # One array per prep group, one single-node element per host (never heterogeneous,
    # never one multi-node job); no dependency here (submit adds them).
    assert list(cmds) == ['gpu', 'prep-0', 'prep-1', 'env']
    for i, group in enumerate(plan['knobs']['prep_groups']):
        prep = cmds[f'prep-{i}']
        assert ':' not in prep and f'--constraint={group["type"]}' in prep
        assert prep[-2] == f'--export=ALL,FC_RUN={plan["run"]},FC_PREP_GROUP={i}'
        assert prep[-1].endswith('/prep.sh') and '--nodes=1' in prep
        assert f'--array=0-{group["nodes"] - 1}' in prep
        assert f'--cpus-per-task={group["cpus"]}' in prep
        assert not any(c.startswith('--dependency') for c in prep)
    env = launch.job_env(plan)
    assert 'export FC_LEARNER_DEVICE=cuda:1' in env and 'export FC_RANKS=2' in env
    assert 'STPD_' not in env


# ---------------- preflight (login side) ----------------

def test_preflight_passes_a_consistent_plan():
    plan = plan_for(cards=3, wall_seconds=2400)
    results = preflight.checks(plan, good_facts(plan))
    assert all(r.ok for r in results), preflight.report(results)
    assert preflight.report(results).endswith('preflight: ok')


@pytest.mark.parametrize('change,facts_change,failing', [
    ({'levers': False}, {}, 'speed_switches'),
    ({'remote_prepare_codec': 'none'}, {}, 'speed_switches'),
    ({'env_machine_types': ['fc430', 'c6220']}, {}, 'machine_types'),
    ({'env_memo': {}}, {}, 'env_package'),
    ({}, {'env_pkg_rev': 'deadbeef built'}, 'env_package'),
    ({}, {'env_candidate_sha256': 'ffff'}, 'env_package'),
    ({}, {'src_features': {'shards': False}}, 'shards'),
    ({'env_candidate_artifact_sha256': ''}, {}, 'env_package'),
    ({'env_candidate_artifact_sha256': 'b77f5139'}, {}, 'env_package'),
    ({}, {'src_checkout': {'git': False}}, 'producer_identity'),
    ({}, {'src_checkout': {'git': True, 'head': 'c' * 40, 'dirty': True}}, 'producer_identity'),
    ({'max_versions': 100000}, {}, 'frozen_recipe'),
    ({}, {'gate_learner_base': None}, 'frozen_recipe'),
    # a key the gate has stays the gate's: c_hp other than the frozen value is drift
    ({}, {'gate_learner_base': with_hp(gate_base(), 0.003)}, 'frozen_recipe'),
    # neither the gate nor the frozen config (a source before #538) has c_hp and its scope
    ({}, {'gate_learner_base': gate_without_hp(),
          'frozen_recipe': gate_without_hp(config=FROZEN)}, 'hp_score'),
    # c_hp > 0 agreed by gate and frozen recipe, but segment format 3
    ({}, {'gate_learner_base': with_hp(gate_base(), 0.003),
          'frozen_recipe': with_hp(FROZEN, 0.003)}, 'hp_score'),
    ({}, {'frozen_recipe': {
        **FROZEN, 'lr': 0.0002}}, 'frozen_recipe'),
    ({}, {'compile_warmup_dumps': {'/x/missing.pt': False}}, 'compile_warmup'),
    ({}, {'compile_warmup_dumps': {}}, 'compile_warmup'),
    ({}, {'warmup_artifact': {'id': 'f' * 64, 'present': False}}, 'warmup_artifact'),
    ({'prepared_batches': 40}, {}, 'prepared_batch_cap'),  # V4 smoke-h1c
    ({'service_cores': 4}, {}, 'service_cpus'),
    ({'remote_prepare_connections': 35}, {}, 'shards'),
    ({}, {'src_rev': 'feedface' * 5}, 'env_package'),
    ({}, {'secret_files': {'/x/auth.hex': 0o644}}, 'secret_files'),
    ({}, {'secret_files': {'/x/auth.hex': None}}, 'secret_files'),
])
def test_preflight_refuses_each_failure(change, facts_change, failing):
    plan = plan_for(cards=3, wall_seconds=2400, **change)
    facts = {**good_facts(plan), **facts_change}
    results = by_name(preflight.checks(plan, facts))
    assert not results[failing].ok
    assert 'REFUSED' in preflight.report(list(results.values()))


def test_preflight_refuses_bad_site_and_plan_edits():
    plan = plan_for(cards=3)
    shared = copy.deepcopy(plan)
    shared['site']['gpu_local_tmp'] = '/scratch/x'
    assert not preflight.check_hot_path(shared).ok
    prep = copy.deepcopy(plan)
    prep['site']['prep_scratch'] = {'r640': '/data/x'}
    assert not preflight.check_prep_scratch(prep).ok  # fc430 missing, r640 shared
    overlap = copy.deepcopy(plan)
    overlap['env_node_index_ranges'] = {'fast': [0, 10], 'c8220': [5, 4]}
    assert not preflight.check_identity(overlap).ok
    guard = copy.deepcopy(plan)
    guard['mem_guard_bytes'] = guard['job_mem_g'] * preflight.GIB + 1
    assert not preflight.check_memory(guard, good_facts(guard)).ok
    cores = copy.deepcopy(plan)
    cores['env_cores_max'] = cores['core_cap']
    assert not preflight.check_cores(cores).ok
    uneven = copy.deepcopy(plan)
    uneven['env_nodes_max'] += 1
    assert not preflight.check_shards(uneven, good_facts(plan)).ok
    nonode = plan_for(cards=3, probe=[probe_row(free=0)])
    request = preflight.check_gpu_request(nonode, good_facts(nonode))
    assert request.ok and request.warn and 'will pend' in request.detail  # printed only


def test_prepared_batch_cap_is_printed_and_keeps_its_headroom():
    plan = plan_for(cards=1)
    result = preflight.check_prepared_batch_cap(plan)
    assert result.ok and 'per-batch cap 1.249 GB' in result.detail  # 38.4 GiB / 33
    tight = preflight.check_prepared_batch_cap(plan_for(cards=1, prepared_batches=40))
    assert not tight.ok and 'per-batch cap 1.006 GB' in tight.detail
    assert not preflight.check_prepared_batch_cap(
        plan_for(cards=1, prepared_batch_expected_max_gb=1.1)).ok


def test_service_cpus_never_short_and_sharing_is_a_warning():
    for workers in range(1, 17):
        for cores in range(workers, 65):
            cpus = list(range(cores))
            for index in range(8):
                assert len(layout.service_cpus(cpus, workers, index)) == workers
    distinct = preflight.check_service_cpus(plan_for(cards=1, service_cores=48))
    assert distinct.ok and not distinct.warn
    for cores in (14, 16, 30):  # h1b, h1c, the profile value
        shared = preflight.check_service_cpus(plan_for(cards=1, service_cores=cores))
        assert shared.ok and shared.warn and 'of 6 services share CPUs' in shared.detail
    assert not preflight.check_service_cpus(plan_for(cards=1, service_cores=7)).ok


def test_input_cause_names_the_innermost_error():
    h1c = {'operation': 'dataplane_shard', 'shard': 0, 'failure': {
        'operation': 'prepare', 'code': 'INVALID_PACKET', 'producer_error_type': 'RuntimeError',
        'error': 'binary_remote_assembly_failed: ValueError: '
                 'prepared_batch_exceeds_current_plus_next_byte_budget'}}
    assert learner_config.input_cause(h1c) == (
        'dataplane_shard 0 / prepare INVALID_PACKET: binary_remote_assembly_failed: '
        'ValueError: prepared_batch_exceeds_current_plus_next_byte_budget')
    assert learner_config.input_cause({'operation': 'source_prefetch', 'code': 'INVALID_PACKET',
                                       'error_type': 'OSError'}) == \
        'source_prefetch INVALID_PACKET: OSError'
    assert learner_config.input_cause(None) is None


def test_old_build_keeps_the_two_worker_workaround_only():
    """Without #523 a437612d the SGD budget counts idle local pools: gate workers refuse,
    the 2/2 workaround (and no scratch flag) passes; with the commit the gate values pass."""
    plan = plan_for(cards=3, wall_seconds=2400)
    old = {**good_facts(plan), 'src_features': {
        name: name != 'budget_counts_remote' for name in launch.FEATURES}}
    assert plan['knobs']['preparation_workers'] == 12
    assert preflight.check_features(plan, old).warn  # owner 11-14: a warning only
    workaround = plan_for(cards=3, wall_seconds=2400, preparation_workers=2,
                          assembly_workers=2, prep_scratch_min_free=False)
    assert not preflight.check_features(workaround, old).warn
    assert preflight.check_features(plan, good_facts(plan)).ok


def test_zero_or_too_few_env_nodes_refuse():
    plan = plan_for(cards=3, wall_seconds=2400, env_cores=20)  # < one balanced step
    assert plan['env_nodes_max'] == 0
    shards = preflight.check_shards(plan, good_facts(plan))
    assert not shards.ok and 'env nodes' in shards.detail
    assert 'env' not in launch.commands(plan)


def test_placeholder_producer_needs_smoke_or_probe_only():
    fake = {'producer_identity': 'placeholder'}
    plan = plan_for(cards=3, wall_seconds=2400, probe_only=False, **fake)
    assert plan['checkpoints_void'] and not plan['probe_only']
    assert not preflight.check_producer(plan, good_facts(plan)).ok
    assert preflight.check_producer(plan_for(cards=3, smoke=True, probe_only=False, **fake),
                                    good_facts(plan)).ok
    assert preflight.check_producer(plan_for(cards=3, probe_only=True, **fake),
                                    good_facts(plan)).ok
    real = plan_for(cards=3, probe_only=False)  # the profile default: checkout
    assert not real['checkpoints_void'] and real['producer_identity'] == 'checkout'
    assert preflight.check_producer(real, good_facts(real)).ok


def test_table_knobs_and_nan_are_validated():
    with pytest.raises(run_profile.ProfileError, match='prepared_gib'):
        run_profile.load_profile(PROFILE, ['prepared_gib=nan'])
    with pytest.raises(run_profile.ProfileError, match='service_kwargs'):
        run_profile.load_profile(PROFILE, ['service_kwargs={ no_such = 1 }'])
    with pytest.raises(run_profile.ProfileError, match='env_memo'):
        run_profile.load_profile(PROFILE, ['env_memo={ projection = "x" }'])
    with pytest.raises(run_profile.ProfileError, match='sgd_switch_interval_seconds'):
        run_profile.load_profile(PROFILE, ['sgd_switch_interval_seconds=1.0'])
    check = run_profile.SITE_KEYS['partition_max_minutes']
    assert check({'debug': 60}) is None and check({'debug': '60'}) is not None
    assert run_profile.SITE_KEYS['prep_scratch']({'r640': 1}) is not None
    twice = run_profile.load_profile(PROFILE, ['services=4', 'services=3'])
    assert twice['services']['value'] == 3 and twice['services']['overridden_from'] == 6


def scancel_log(failing=()):
    """A run_scancel for submit/cancel_all: records each call; ids in `failing` fail."""
    calls = []

    def run(ids):
        calls.append(list(ids))
        bad = bool(set(ids) & set(failing))
        return subprocess.CompletedProcess(ids, 1 if bad else 0, '',
                                           'scancel: error: Socket timed out' if bad else '')
    return calls, run


def prep_started(elements, limit, run, **kw):
    """A wait_prep for submit: every prep host runs and is ready at once (epoch start)."""
    return time.time()


def test_submit_queues_prep_first_and_the_gpu_job_after_every_prep_host(tmp_path):
    """hwcheck 11-19: the GPU job queues only once every prep host runs; env after the GPU
    job; a later failure cancels env, then GPU, then prep (dependents first)."""
    plan = plan_for(cards=3, wall_seconds=2400)
    cmds = launch.commands(plan)
    sent, waited, prep_waited = [], [], []
    cancelled, run_scancel = scancel_log()
    ids = iter(['11', '12', '13', '14'])

    def run_cmd(cmd):
        sent.append(cmd)
        return next(ids)

    def wait(job, limit, run, check=None):
        beat = run / 'launcher-alive'  # touched before the first submit, kept fresh meanwhile
        waited.append((job, limit, beat.exists() and time.time() - beat.stat().st_mtime < 60))
        assert callable(check)  # prep hosts: every GPU poll checks them

    def wait_prep(elements, limit, run, ready_limit):
        prep_waited.append((elements, limit, ready_limit, (run / 'gpu-job.txt').read_text()))
        return time.time()

    jobs = launch.submit(tmp_path, plan, cmds, run_cmd=run_cmd, wait=wait, wait_prep=wait_prep,
                         run_scancel=run_scancel)
    assert jobs == {'prep-0': '11', 'prep-1': '12', 'gpu': '13', 'env': '14'}
    groups = plan['knobs']['prep_groups']
    elements = [f'11_{i}' for i in range(groups[0]['nodes'])] + \
        [f'12_{i}' for i in range(groups[1]['nodes'])]
    assert len(elements) == plan['prep_hosts'] == 8
    assert sent[0] == cmds['prep-0'] and sent[1] == cmds['prep-1']  # no dependency
    assert sent[2] == [*cmds['gpu'][:-1], '--dependency=after:' + ':'.join(elements),
                       cmds['gpu'][-1]]
    assert sent[3] == [*cmds['env'][:-1], '--dependency=after:13', cmds['env'][-1]]
    assert (tmp_path / 'gpu-job.txt').read_text() == '13\n'
    assert prep_waited == [(elements, plan['prep_pending_max_seconds'],
                            plan['prep_wait_seconds'], '13\n')]
    # the GPU queue bound is the smaller of gpu_pending_max and the prep hosts' lead left
    assert plan['prep_lead_seconds'] < plan['gpu_pending_max_seconds']
    (job, limit, beat), = waited
    assert job == '13' and beat and plan['prep_lead_seconds'] - 5 < limit \
        <= plan['prep_lead_seconds'] and not cancelled
    assert json.loads((tmp_path / 'jobs.json').read_text()) == jobs

    # prep hosts that started long ago leave the GPU job only what they can still serve
    waited.clear()
    ids = iter(['15', '16', '17', '18'])
    launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids), wait=wait,
                  wait_prep=lambda *a, **k: time.time() - plan['prep_lead_seconds'] - 50,
                  run_scancel=run_scancel)
    assert waited[0][1] == 0.0

    ids = iter(['21', '22', '23'])

    def env_fails(cmd):
        if cmd[-1].endswith('env.sh'):
            raise launch.subprocess.CalledProcessError(1, cmd)
        return next(ids)

    with pytest.raises(launch.subprocess.CalledProcessError):
        launch.submit(tmp_path, plan, cmds, run_cmd=env_fails, wait=lambda *a, **k: None,
                      wait_prep=prep_started, run_scancel=run_scancel)
    # GPU before the prep jobs it depends on (after: holds once they are cancelled).
    assert cancelled == [['23'], ['21', '22']]
    assert "cancelled ['23', '21', '22']" in (tmp_path / 'submit-failed.txt').read_text()

    cancelled.clear()
    ids = iter(['31', '32', '33', '34'])
    with pytest.raises(SystemExit, match='prep hosts still PENDING'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids),
                      wait=lambda *a, **k: pytest.fail('no GPU wait after a prep bound'),
                      wait_prep=lambda *a, **k: (_ for _ in ()).throw(
                          SystemExit('prep hosts still PENDING after 7200 s')),
                      run_scancel=run_scancel)
    assert cancelled == [['34'], ['33'], ['31', '32']]

    cancelled.clear()

    def interrupted(*args, **kw):
        raise KeyboardInterrupt

    ids = iter(['41', '42', '43', '44'])
    with pytest.raises(KeyboardInterrupt):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids), wait=interrupted,
                      wait_prep=prep_started, run_scancel=run_scancel)
    assert cancelled == [['44'], ['43'], ['41', '42']]


def test_without_prep_hosts_the_gpu_job_goes_first(tmp_path):
    plan = plan_for(cards=3, wall_seconds=2400, remote_prepare=False, preparation_workers=24,
                    assembly_workers=24)
    cmds = launch.commands(plan)
    sent, waited = [], []
    ids = iter(['11', '12'])
    jobs = launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: sent.append(cmd) or next(ids),
                         wait=lambda job, limit, run, check: waited.append((job, limit, check)),
                         wait_prep=lambda *a: pytest.fail('no prep hosts to wait for'))
    assert jobs == {'gpu': '11', 'env': '12'} and sent[0] == cmds['gpu']
    assert sent[1] == [*cmds['env'][:-1], '--dependency=after:11', cmds['env'][-1]]
    assert waited == [('11', plan['gpu_pending_max_seconds'], None)]
    assert plan['prep_minutes'] == plan['gpu_minutes'] and plan['prep_lead_seconds'] == 0


def test_prep_start_wait_bounds_the_queue_and_never_reads_an_ended_host_as_started(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch.time, 'sleep', lambda s: None)
    monkeypatch.setattr(launch, 'pending_jobs', lambda: launch.parse_pending(
        '7_1|9000|Resources|PREP\n'))
    elements = ['7_0', '7_1', '8_0']
    ready = tmp_path / 'prep-ready'
    ready.mkdir()
    for n in range(3):
        (ready / f'ready-{n}').write_text('endpoint\n')

    def scripted(answers):
        seen = iter(answers)
        return lambda arrays: (arrays == ['7', '8'] or pytest.fail(arrays)) and next(seen)

    def st(**kw):
        return {k[1:].replace('e', '_'): v for k, v in kw.items()}

    # S2: the scheduler's start time (%S) is the start; a failed squeue (None) is read again;
    # CONFIGURING counts as running; an unreadable %S falls back to the last PENDING read.
    states = scripted([st(e7e0=('PENDING', None), e7e1=('PENDING', None),
                          e8e0=('RUNNING', 1000.0)), None,
                       st(e7e0=('CONFIGURING', 1500.0), e7e1=('PENDING', None),
                          e8e0=('RUNNING', 1000.0)),
                       st(e7e0=('RUNNING', 1500.0), e7e1=('RUNNING', None),
                          e8e0=('RUNNING', 1000.0))] + [None] * 5)
    assert launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=60, poll=10,
                                  states=states) == 1000.0
    assert '1 of 3 hosts running' in capsys.readouterr().out
    before = time.time()
    first = launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=60, states=scripted([
        st(e7e0=('PENDING', None), e7e1=('PENDING', None), e8e0=('PENDING', None)),
        st(e7e0=('RUNNING', None), e7e1=('RUNNING', None), e8e0=('RUNNING', None))]))
    assert before <= first <= time.time()  # the last read that still showed PENDING
    # an element that ended (or is no longer listed) before the GPU job started
    for gone in (st(e7e0=('FAILED', None), e7e1=('RUNNING', 1.0), e8e0=('RUNNING', 1.0)),
                 st(e7e1=('RUNNING', 1.0), e8e0=('RUNNING', 1.0))):
        with pytest.raises(SystemExit, match='prep element 7_0 ended before the GPU job'):
            launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=60,
                                   states=scripted([gone]))
    # still PENDING at the bound: the queue position, no GPU, not resubmitted
    with pytest.raises(SystemExit) as error:
        launch.wait_prep_start(elements, 0, tmp_path, ready_limit=60, states=lambda arrays: st(
            e7e0=('RUNNING', 1.0), e7e1=('PENDING', None), e8e0=('RUNNING', 1.0)))
    text = str(error.value)
    assert 'prep hosts still PENDING after 0 s (prep_pending_max_seconds): 2 of 3' in text
    assert 'job 7_1 PENDING, Reason=Resources' in text and 'never started' in text
    # S6: squeue unreadable at the bound is said so, never "still PENDING"
    with pytest.raises(SystemExit, match='not seen running after 0 s .*squeue unreadable at '
                       'the deadline'):
        launch.wait_prep_start(elements, 0, tmp_path, ready_limit=60, states=lambda a: None)
    # M1: all running is not enough: every host must write prep-ready/ready-*
    (ready / 'ready-2').unlink()
    (ready / 'ready-2.tmp').write_text('half written\n')
    running = st(e7e0=('RUNNING', 1.0), e7e1=('RUNNING', 1.0), e8e0=('RUNNING', 1.0))
    reads = []

    def becomes_ready(arrays):
        reads.append(1)
        if len(reads) == 4:
            (ready / 'ready-2').write_text('endpoint\n')
        return running
    assert launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=3600,
                                  states=becomes_ready) == 1.0 and len(reads) == 4
    (ready / 'ready-2').unlink()
    with pytest.raises(SystemExit, match=r'prep hosts not ready 0 s after all ran '
                       r'\(remote_prepare_wait_seconds\): 2 of 3 wrote'):
        launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=0,
                               states=lambda a: running)
    # a host that ends while the others get ready, or refuses, ends the wait at once
    with pytest.raises(SystemExit, match='prep element 8_0 ended'):
        launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=3600, states=scripted([
            running, st(e7e0=('RUNNING', 1.0), e7e1=('RUNNING', 1.0), e8e0=('FAILED', 1.0))]))
    (tmp_path / 'prep-refused').mkdir()
    (tmp_path / 'prep-refused' / '2').write_text('host-x scratch too small\n')
    with pytest.raises(SystemExit, match='prep host refused before the GPU job started: '
                       'host-x scratch too small'):
        launch.wait_prep_start(elements, 3600, tmp_path, ready_limit=60,
                               states=lambda arrays: {})


def test_element_states_reads_array_elements_and_the_scheduler_start(monkeypatch):
    def fake(cmd, **kw):
        assert cmd == ['squeue', '-h', '-r', '-j', '7,8', '-o', '%i|%T|%S']
        return subprocess.CompletedProcess(
            cmd, 0, '7_0|RUNNING|2026-11-19T10:00:00\n7_1|PENDING|N/A\n', '')
    monkeypatch.setattr(launch.subprocess, 'run', fake)
    start = time.mktime((2026, 11, 19, 10, 0, 0, 0, 0, -1))
    assert launch.element_states(['7', '8']) == {'7_0': ('RUNNING', start),
                                                 '7_1': ('PENDING', None)}
    monkeypatch.setattr(launch.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, '', 'slurm_load_jobs error: Socket timed out'))
    assert launch.element_states(['7']) is None


def test_a_prep_host_refusing_or_ending_during_the_gpu_wait_cancels_the_run(
        tmp_path, monkeypatch):
    """Review #619 M1: while the GPU job pends, every poll checks prep-refused and the prep
    elements; either cancels env, GPU, prep (dependents first) and says why."""
    plan = plan_for(cards=3, wall_seconds=2400)
    cmds = launch.commands(plan)
    monkeypatch.setattr(launch, 'gpu_state', lambda job: 'PENDING')
    monkeypatch.setattr(launch, 'pending_jobs', lambda: [])
    monkeypatch.setattr(launch.time, 'sleep', lambda s: None)
    reads = []

    def gpu_wait(job, limit, run, check):
        return launch.wait_gpu_start(job, 3600, run, poll=0, check=check)

    def refuse_on_third(arrays):
        reads.append(arrays)
        if len(reads) == 3:
            (tmp_path / 'prep-refused').mkdir(exist_ok=True)
            (tmp_path / 'prep-refused' / '4').write_text('host-y env sha differs\n')
        return {f'{a}_{i}': ('RUNNING', 1.0) for a in arrays for i in range(5)}
    monkeypatch.setattr(launch, 'element_states', refuse_on_third)
    cancelled, run_scancel = scancel_log()
    ids = iter(['71', '72', '73', '74'])
    with pytest.raises(SystemExit, match='refused before the GPU job started: host-y env sha'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids), wait=gpu_wait,
                      wait_prep=prep_started, run_scancel=run_scancel)
    assert reads[0] == ['71', '72'] and len(reads) == 3
    assert cancelled == [['74'], ['73'], ['71', '72']]
    assert 'host-y env sha differs' in (tmp_path / 'submit-failed.txt').read_text()
    (tmp_path / 'prep-refused' / '4').unlink()

    monkeypatch.setattr(launch, 'element_states', lambda arrays: {'81_0': ('RUNNING', 1.0)})
    cancelled.clear()
    ids = iter(['81', '82', '83', '84'])
    with pytest.raises(SystemExit, match='prep element 81_1 ended before the GPU job started '
                       r'\(no longer listed\)'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids), wait=gpu_wait,
                      wait_prep=prep_started, run_scancel=run_scancel)
    assert cancelled == [['84'], ['83'], ['81', '82']]
    # once gpu.sh confirmed its start the prep hosts are the learner's to watch
    (tmp_path / 'gpu-started').write_text('91 now\n')
    launch.wait_gpu_start('91', 3600, tmp_path, poll=0,
                          check=lambda: pytest.fail('no prep check after the start'))


def test_a_failed_gpu_sbatch_cancels_the_prep_jobs(tmp_path):
    """Review #619 S5: the GPU sbatch fails after the prep arrays were queued: they are
    cancelled, nothing is resubmitted, submit-failed.txt says so."""
    plan = plan_for(cards=3, wall_seconds=2400)
    cmds = launch.commands(plan)
    cancelled, run_scancel = scancel_log()
    ids = iter(['61', '62'])

    def gpu_fails(cmd):
        if cmd[-1].endswith('gpu.sh'):
            raise launch.subprocess.CalledProcessError(1, cmd)
        return next(ids)
    with pytest.raises(launch.subprocess.CalledProcessError):
        launch.submit(tmp_path, plan, cmds, run_cmd=gpu_fails,
                      wait=lambda *a, **k: pytest.fail('no GPU job'),
                      wait_prep=lambda *a, **k: pytest.fail('no wait'),
                      run_scancel=run_scancel)
    assert cancelled == [['61', '62']]
    assert not (tmp_path / 'gpu-job.txt').exists()
    assert "cancelled ['61', '62']" in (tmp_path / 'submit-failed.txt').read_text()


@pytest.mark.parametrize('sig', ['SIGTERM', 'SIGHUP'])
def test_submit_cancels_on_sigterm_and_sighup_and_restores_the_handlers(tmp_path, sig):
    plan = plan_for(cards=3, wall_seconds=2400)
    cmds = launch.commands(plan)
    cancelled, run_scancel = scancel_log()
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    ids = iter(['51', '52', '53', '54'])

    def killed_while_pending(job, limit, run, **kw):
        os.kill(os.getpid(), getattr(signal, sig))
        time.sleep(5)  # the handler raises before this returns

    with pytest.raises(SystemExit, match=f'launcher got {sig}'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids),
                      wait=killed_while_pending, wait_prep=prep_started,
                      run_scancel=run_scancel)
    assert cancelled == [['54'], ['53'], ['51', '52']]
    assert {s: signal.getsignal(s) for s in before} == before


def test_a_failed_scancel_says_which_jobs_may_still_be_alive(tmp_path):
    plan = plan_for(cards=3, wall_seconds=2400)
    cancelled, run_scancel = scancel_log(failing={'61'})
    assert launch.cancel_all({'gpu': '61', 'env': '62'}, run_scancel=run_scancel) == (
        "SCANCEL FAILED (scancel 61: rc 1 scancel: error: Socket timed out), jobs may "
        "still be alive: ['62', '61']")
    assert cancelled == [['62'], ['61']]
    cancelled.clear()
    assert launch.cancel_all({'prep-0': '60', 'gpu': '61', 'env': '62'},
                             run_scancel=run_scancel).startswith('SCANCEL FAILED')
    assert cancelled == [['62'], ['61'], ['60']]
    ids = iter(['63', '64', '61', '65'])
    with pytest.raises(SystemExit):
        launch.submit(tmp_path, plan, launch.commands(plan), run_cmd=lambda cmd: next(ids),
                      wait=lambda *a, **k: (_ for _ in ()).throw(SystemExit('bound')),
                      wait_prep=prep_started, run_scancel=run_scancel)
    text = (tmp_path / 'submit-failed.txt').read_text()
    assert 'SCANCEL FAILED' in text and 'cancelled' not in text


PENDING = ('x|20000|None|GPU-PARTITION\n11|10167|Priority|GPU-PARTITION\n'
           'y|10300|Priority|GPU-PARTITION\nz|9000|Priority|GPU-PARTITION\n'
           'w|50000|Priority|CPU-PARTITION\n')


def test_gpu_start_waits_for_gpu_sh_and_never_reads_a_dead_job_as_started(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch, 'pending_jobs', lambda: launch.parse_pending(PENDING))
    # None = squeue failed once (read again); RUNNING without gpu.sh's confirmation waits.
    states = iter(['PENDING', None, 'PENDING', 'CONFIGURING', 'RUNNING', 'confirm'])

    def state(job):
        s = next(states)
        if s == 'confirm':
            (tmp_path / 'gpu-started').write_text('11 now\n')
            return 'RUNNING'
        return s
    monkeypatch.setattr(launch, 'gpu_state', state)
    launch.wait_gpu_start('11', 3600, tmp_path, poll=0)
    assert next(states, 'all read') == 'all read'
    assert ('Reason=Priority, priority 10167, 2 of 4 pending jobs in GPU-PARTITION rank '
            'above') in capsys.readouterr().out
    (tmp_path / 'gpu-started').unlink()
    for dead in ('', 'CANCELLED', 'FAILED', 'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL',
                 'OUT_OF_MEMORY', 'COMPLETED', 'COMPLETING'):
        monkeypatch.setattr(launch, 'gpu_state', lambda job, s=dead: s)
        with pytest.raises(SystemExit, match='ended before gpu.sh started the run'):
            launch.wait_gpu_start('11', 3600, tmp_path, poll=0)
    (tmp_path / 'STOP').write_text('launcher gone before GPU start: heartbeat 400 s old\n')
    monkeypatch.setattr(launch, 'gpu_state', lambda job: 'COMPLETED')
    with pytest.raises(SystemExit, match='COMPLETED; STOP: launcher gone'):
        launch.wait_gpu_start('11', 3600, tmp_path, poll=0)
    (tmp_path / 'gpu-started').write_text('11 now\n')  # it started, then ended: started
    launch.wait_gpu_start('11', 3600, tmp_path, poll=0)


def test_gpu_pending_bound_reports_the_queue_and_never_resubmits(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'pending_jobs', lambda: launch.parse_pending(PENDING))
    monkeypatch.setattr(launch, 'gpu_state', lambda job: 'PENDING')
    with pytest.raises(SystemExit, match='still PENDING after 0 s: job 11 PENDING, '
                       'Reason=Priority, priority 10167, 2 of 4 .*not resubmitted'):
        launch.wait_gpu_start('11', 0, tmp_path, poll=0)
    monkeypatch.setattr(launch, 'gpu_state', lambda job: None)
    with pytest.raises(SystemExit, match='squeue unreadable at the deadline'):
        launch.wait_gpu_start('11', 0, tmp_path, poll=0)
    # Through submit: the bound cancels every job of the run and nothing is sent again.
    plan = plan_for(cards=3, wall_seconds=2400, smoke=True)
    assert plan['gpu_pending_max_seconds'] == plan['knobs']['smoke_gpu_pending_max_seconds']
    assert plan_for(cards=3)['gpu_pending_max_seconds'] == \
        plan['knobs']['gpu_pending_max_seconds'] > plan['gpu_pending_max_seconds']
    sent = []
    cancelled, run_scancel = scancel_log()
    monkeypatch.setattr(launch, 'gpu_state', lambda job: 'PENDING')
    cmds = launch.commands(plan)
    ids = iter(str(n) for n in range(41, 50))
    with pytest.raises(SystemExit, match='still PENDING'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: sent.append(cmd) or next(ids),
                      wait=lambda job, limit, run, **k: launch.wait_gpu_start(job, 0, run,
                                                                               poll=0),
                      wait_prep=prep_started, run_scancel=run_scancel)
    assert len(sent) == len(cmds) == 4  # prep-0 41, prep-1 42, GPU 43, env 44
    assert cancelled == [['44'], ['43'], ['41', '42']]
    assert 'still PENDING' in (tmp_path / 'submit-failed.txt').read_text()


def test_gpu_running_without_gpu_sh_confirmation_is_bounded(tmp_path, monkeypatch):
    """Review #540 S2: RUNNING for ack_limit s without gpu-started cancels the run loudly;
    a requeue starts that bound again; a started job is never read as still PENDING."""
    now = [0.0]

    def clock():
        return now[0]

    def answers(*seq):
        it = iter(seq)

        def state(job):
            now[0] += 100
            s = next(it)
            if s == 'confirm':
                (tmp_path / 'gpu-started').write_text('11 now\n')
                return 'RUNNING'
            return s
        return state, it
    monkeypatch.setattr(launch.time, 'monotonic', clock)
    monkeypatch.setattr(launch, 'pending_jobs', lambda: launch.parse_pending(PENDING))
    state, it = answers(*['RUNNING'] * 4, 'never read')
    monkeypatch.setattr(launch, 'gpu_state', state)
    (tmp_path / 'STOP').write_text('learner exited\n')
    with pytest.raises(SystemExit, match='RUNNING for 250 s but gpu.sh never confirmed its '
                       r'start \(gpu-started missing.*; STOP: learner exited\); see '):
        launch.wait_gpu_start('11', 10_000, tmp_path, poll=0, ack_limit=250)
    assert next(it) == 'never read'
    (tmp_path / 'STOP').unlink()
    # requeued after 200 s RUNNING: the bound counts from the next RUNNING (7 reads, not 4)
    state, it = answers('RUNNING', 'RUNNING', 'PENDING', *['RUNNING'] * 4, 'never read')
    monkeypatch.setattr(launch, 'gpu_state', state)
    with pytest.raises(SystemExit, match='RUNNING for 250 s'):
        launch.wait_gpu_start('11', 10_000, tmp_path, poll=0, ack_limit=250)
    assert next(it) == 'never read'
    # the pending bound has passed, then the job runs and squeue fails: still waiting
    state, it = answers('CONFIGURING', None, 'RUNNING', None, None, 'confirm')
    monkeypatch.setattr(launch, 'gpu_state', state)
    launch.wait_gpu_start('11', 0, tmp_path, poll=0, ack_limit=10_000)
    assert next(it, 'all read') == 'all read'
    (tmp_path / 'gpu-started').unlink()
    # through submit: every job of the run is cancelled, dependents first
    plan = plan_for(cards=3, wall_seconds=2400, smoke=True)
    cancelled, run_scancel = scancel_log()
    state, _ = answers(*['RUNNING'] * 4)  # the fake clock moves on each read
    monkeypatch.setattr(launch, 'gpu_state', state)
    cmds = launch.commands(plan)
    ids = iter(str(n) for n in range(41, 50))
    with pytest.raises(SystemExit, match='never confirmed its start'):
        launch.submit(tmp_path, plan, cmds, run_cmd=lambda cmd: next(ids),
                      wait=lambda job, limit, run, **k: launch.wait_gpu_start(
                          job, limit, run, poll=0, ack_limit=250),
                      wait_prep=prep_started, run_scancel=run_scancel)
    assert cancelled == [['44'], ['43'], ['41', '42']]
    assert 'never confirmed' in (tmp_path / 'submit-failed.txt').read_text()


def test_gpu_state_decides_on_stdout_only(monkeypatch):
    answers = {'noise': (0, 'RUNNING\n', 'slurm_receive_msg: Socket timed out, retrying\n'),
               'purged': (1, '', 'slurm_load_jobs error: Invalid job id specified\n'),
               'down': (1, '', 'slurm_load_jobs error: Unable to contact slurm controller\n'),
               'gone': (0, '', '')}
    monkeypatch.setattr(launch.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, *answers[cmd[3]]))
    assert [launch.gpu_state(k) for k in answers] == ['RUNNING', '', None, '']


def test_queue_facts_parse_slurm_output(monkeypatch):
    answers = {'sshare': '0.016700\n', 'sprio': 'Weights|10000|10000\n',
               'squeue': '1|20000|Priority|gpu\n2|10300|Priority|gpu\n3|10100|Resources|cpu\n'
                         '4|10200|Priority|cpu,gpu\n'}
    monkeypatch.setattr(launch, '_stdout', lambda cmd: answers[cmd[0]])
    assert launch.queue_facts({'gpu': 'gpu', 'prep': 'cpu'}) == {
        'fairshare': 0.0167, 'priority_estimate': 10167, 'partitions': {
            'gpu': {'name': 'gpu', 'pending': 3, 'above': 3},
            'prep': {'name': 'cpu', 'pending': 2, 'above': 1}}}
    answers['sprio'] = 'garbage\n'
    assert launch.queue_facts({'gpu': 'gpu'})['partitions']['gpu']['above'] is None
    monkeypatch.setattr(launch, '_stdout', lambda cmd: None)  # squeue/sshare failed
    assert launch.queue_facts({'gpu': 'gpu'}) == {
        'fairshare': None, 'priority_estimate': None,
        'partitions': {'gpu': {'name': 'gpu', 'pending': None, 'above': None}}}
    assert launch.queue_position('9', None) == 'job 9: squeue unreadable'
    assert launch.queue_position('9', []) == 'job 9 is not pending'
    assert launch.parse_fairshare('x\n') is None


def test_site_card_type_is_a_constraint_and_a_pin_only_when_set(tmp_path):
    text = SITE.read_text()
    site = run_profile.load_site(SITE)
    assert site['gpu_types']['A100-40']['constraint'] == 'A100-40-NODE-FEATURE'
    assert 'nodelist' not in site['gpu_types']['A100-40']
    pinned = tmp_path / 'site.toml'
    pinned.write_text(text.replace('# nodelist = "GPU-NODE-2"', 'nodelist = "GPU-NODE-2"'))
    plan = launch.build_plan('t1', knobs(), run_profile.load_site(pinned), cards=3,
                             card_type='A100-80', layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[probe_row()])
    assert '--nodelist=GPU-NODE-2' in launch.commands(plan)['gpu']
    old = tmp_path / 'old.toml'
    old.write_text(text.replace('constraint = "A100-40-NODE-FEATURE"\n', ''))
    with pytest.raises(run_profile.ProfileError, match='gpu_types.A100-40: missing constraint'):
        run_profile.load_site(old)
    # An empty constraint while A100-80 shares partition + gres: either card could come.
    twin = tmp_path / 'twin.toml'
    twin.write_text(text.replace('"A100-40-NODE-FEATURE"', '""'))
    with pytest.raises(run_profile.ProfileError, match='A100-40: empty constraint, but '
                       'A100-80 has the same partition and gres'):
        run_profile.load_site(twin)
    none = tmp_path / 'none.toml'
    none.write_text(text.replace('"A100-40-NODE-FEATURE"', '""').replace(
        'partition = "GPU-PARTITION"\nconstraint = "A100-80', 'partition = "GPU-80"\n'
        'constraint = "A100-80'))
    plan = launch.build_plan('t1', knobs(), run_profile.load_site(none), cards=3,
                             card_type='A100-40', layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[probe_row()])
    assert not any(c.startswith('--constraint') for c in launch.commands(plan)['gpu'])


def test_start_order_adds_the_prep_wait_to_the_gpu_prep_and_env_jobs():
    """Prep first, GPU once every prep host runs, env after the GPU start: the learner's
    prep wait (host start) comes before its wall, the services and env nodes wait for the
    learner; a prep host may wait prep_lead_seconds for the GPU start, then outlives it."""
    plan = plan_for(cards=3, wall_seconds=2400)
    k = plan['knobs']
    wait = k['remote_prepare_wait_seconds']
    assert plan['prep_wait_seconds'] == wait
    assert plan['gpu_minutes'] == (2400 + 240 + wait) // 60 + 1
    assert plan['prep_minutes'] == plan['gpu_minutes'] + math.ceil(k['prep_lead_seconds'] / 60)
    assert plan['prep_pending_max_seconds'] == k['prep_pending_max_seconds']
    assert plan['env_wait_seconds'] == k['env_wait_seconds'] + wait
    assert plan['env_minutes'] == (k['env_wait_seconds'] + wait + 2400 + 600) // 60
    assert f'export FC_WAIT_N={(k["env_wait_seconds"] + wait) // 5}' in launch.job_env(plan)
    local = plan_for(cards=3, wall_seconds=2400, remote_prepare=False, preparation_workers=24,
                     assembly_workers=24)
    assert local['prep_wait_seconds'] == 0 and local['gpu_minutes'] == (2400 + 240) // 60 + 1
    assert not any(name.startswith('prep') for name in launch.commands(local))


FAKE_SQUEUE = """#!/bin/bash
n=$(( $(cat "$SQ_COUNT" 2>/dev/null || echo 0) + 1 )); echo $n > "$SQ_COUNT"
answer=$(sed -n "${n}p" "$SQ_SCRIPT"); [ -n "$answer" ] || answer=$(tail -1 "$SQ_SCRIPT")
case $answer in
  fail) echo "slurm_load_jobs error: Socket timed out on send/recv operation" >&2; exit 1 ;;
  stopfail) touch "$RUN/STOP"; exit 1 ;;
  purged) echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1 ;;
  noisy) echo "slurm_receive_msg: Socket timed out, retrying" >&2; echo RUNNING ;;
  empty) exit 0 ;;
  *) echo "$answer" ;;
esac
"""


def run_block(tmp_path, script, start, end, answers, env=(), prefix='', suffix=''):
    """One marked block of a job script as it runs, with a scripted squeue and no sleep."""
    text = (FASTCHAIN / script).read_text()
    block = text[text.index(start):text.index(end)]
    run = tmp_path / 'run'
    run.mkdir(parents=True, exist_ok=True)
    (run / 'gpu-job.txt').write_text('77\n')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / 'squeue').write_text(FAKE_SQUEUE)
    (bin_dir / 'squeue').chmod(0o755)
    (tmp_path / 'answers').write_text('\n'.join(answers) + '\n')
    out = subprocess.run(
        ['bash', '-c', prefix + block.replace('sleep 15', 'true').replace('sleep 5', 'true')
         + suffix + 'echo "block done RC=${RC:-}"'],
        env={'PATH': f'{bin_dir}:/usr/bin:/bin', 'RUN': str(run), 'H': str(FASTCHAIN),
             'SQ_SCRIPT': str(tmp_path / 'answers'), 'SQ_COUNT': str(tmp_path / 'count'),
             'FC_LAUNCHER_STALE_SECONDS': '120', **dict(env)},
        capture_output=True, text=True, timeout=60)
    count = tmp_path / 'count'
    return out, int(count.read_text()) if count.exists() else 0


def run_prep_serve(tmp_path, answers, beat_age=0, launcher_age=None):
    """The serve loop of prep.sh; load.txt (gpu.sh's heartbeat) is `beat_age` s old. With
    `launcher_age` the GPU job has not confirmed its start (no gpu-started) and
    launcher-alive is that old ('missing': absent)."""
    run = tmp_path / 'run'
    run.mkdir(parents=True)
    (run / 'load.txt').write_text('1 load\n')
    os.utime(run / 'load.txt', (time.time() - beat_age,) * 2)
    if launcher_age is None:
        (run / 'gpu-started').write_text('77 now\n')
    elif launcher_age != 'missing':
        (run / 'launcher-alive').touch()
        os.utime(run / 'launcher-alive', (time.time() - launcher_age,) * 2)
    out, calls = run_block(tmp_path, 'prep.sh', '# --- serve:', '# --- end serve ---', answers,
                           env={'FC_PREP_GROUP': '0'},
                           prefix=f'source {FASTCHAIN}/gpu_job.sh; GPU=77; sleep() {{ :; }}\n')
    assert out.returncode == 0, out.stderr
    return out.stdout, calls


def test_prep_serve_loop_reads_squeue_stdout_only_and_falls_back_to_the_gpu_heartbeat(
        tmp_path):
    out, calls = run_prep_serve(tmp_path / 'a', ['RUNNING', 'fail', 'fail', 'RUNNING',
                                                 'COMPLETED'])
    assert calls == 5 and out.count('squeue cannot answer') == 2 and 'gone' in out
    assert out.strip().endswith('RC=0')
    out, calls = run_prep_serve(tmp_path / 'b', ['RUNNING', 'purged'])
    assert calls == 2 and 'Invalid job id' in out and out.strip().endswith('RC=0')
    out, calls = run_prep_serve(tmp_path / 'c', ['empty'])
    assert calls == 1 and 'gone: rc=0 out=[]' in out
    # stderr noise at rc 0 and PENDING/REQUEUED/SUSPENDED are not gone
    out, calls = run_prep_serve(tmp_path / 'd', ['noisy', 'PENDING', 'REQUEUED', 'SUSPENDED',
                                                 'noisy', 'empty'])
    assert calls == 6 and out.count('gone') == 1
    # a long slurmctld outage with a live GPU heartbeat keeps serving (until STOP)
    out, calls = run_prep_serve(tmp_path / 'e', ['fail'] * 60 + ['stopfail'])
    assert calls == 61 and out.strip().endswith('RC=0')
    assert not (tmp_path / 'e/run/prep-stopped-0').exists()
    # squeue cannot answer AND the heartbeat is stale: stop loudly, with a marker
    out, calls = run_prep_serve(tmp_path / 'f', ['RUNNING', 'fail'], beat_age=700)
    assert calls == 2 and out.strip().endswith('RC=4')
    assert 'prep group 0 stopped' in (tmp_path / 'f/run/prep-stopped-0').read_text()


def test_prep_hosts_leave_on_a_stale_launcher_before_the_gpu_start(tmp_path):
    """Review #619 M3: before gpu-started the launcher's heartbeat decides, by gpu.sh's
    rule (stale past FC_LAUNCHER_STALE_SECONDS, read again after 30 s); an squeue outage
    then never stops the hosts on load.txt (the GPU job has not written it yet)."""
    for name, age in (('a', 500), ('b', 'missing')):
        out, calls = run_prep_serve(tmp_path / name, ['RUNNING'] * 3, launcher_age=age)
        assert calls == 0 and out.strip().endswith('RC=4')
        assert 'read again in 30 s' in out
        assert 'launcher gone before the GPU start' in \
            (tmp_path / name / 'run/prep-stopped-0').read_text()
    # fresh launcher, squeue down, an old load.txt: keep serving until squeue says gone
    out, calls = run_prep_serve(tmp_path / 'c', ['fail'] * 40 + ['PENDING', 'COMPLETED'],
                                beat_age=700, launcher_age=5)
    assert calls == 42 and out.count('before the GPU start, launcher heartbeat') == 40
    assert out.strip().endswith('RC=0') and not (tmp_path / 'c/run/prep-stopped-0').exists()
    # the same rule as gpu.sh's launcher check
    gpu, prep = ((FASTCHAIN / f).read_text() for f in ('gpu.sh', 'prep.sh'))
    assert '-gt $FC_LAUNCHER_STALE_SECONDS' in gpu and '-gt $FC_LAUNCHER_STALE_SECONDS' in prep
    assert 'sleep 30; cat $RUN/launcher-alive' in prep


def run_drain_watch(root, answers, grace=60):
    """env.sh's drain watch (no sleep): returns (stdout, squeue calls, gpu-gone.txt or None)."""
    out, calls = run_block(root, 'env.sh', '# --- drain watch:', '# --- end drain watch ---',
                           answers, env={'FC_ENV_GPU_GONE_GRACE_SECONDS': str(grace),
                                         'O': str(root / 'o')},
                           prefix=f'source {FASTCHAIN}/gpu_job.sh; sleep() {{ :; }}; '
                           f'mkdir -p $O; pids=()\n', suffix='drain_watch\n')
    assert out.returncode == 0, out.stderr
    gone = root / 'o' / 'gpu-gone.txt'
    return out.stdout, calls, gone.read_text() if gone.exists() else None


def test_env_node_leaves_when_the_gpu_job_stays_gone_and_never_on_a_failed_squeue(tmp_path):
    """#586 delta review 2: drivers live until DRAIN, so a GPU job that died without STOP
    (and no supervise to cancel) would hold env cores until --time."""
    # gone for 2 checks (60 s at one check per 30 s): leave, loudly, with the marker
    out, calls, gone = run_drain_watch(tmp_path / 'a', ['RUNNING', 'empty', 'COMPLETED'])
    assert calls == 3 and gone.startswith('GPU job gone from the queue for 2 checks (>= 60 s)')
    assert 'rc=0 out=[COMPLETED]' in gone and 'drain file' not in out
    # a failed squeue is unknown, never gone, and restarts the count; so does a live answer
    out, calls, gone = run_drain_watch(tmp_path / 'b', ['empty', 'fail', 'empty', 'RUNNING',
                                                        'empty', 'fail', 'empty', 'purged'])
    assert calls == 8 and 'Invalid job id' in gone
    # squeue down for a long stretch, then a live GPU job that writes STOP: never "gone"
    out, calls, gone = run_drain_watch(tmp_path / 'c', ['fail'] * 30 + ['RUNNING', 'stopfail'])
    assert calls == 32 and gone is None and 'drain file' in out
    # DRAIN before any check: leave on the file
    (tmp_path / 'd' / 'run').mkdir(parents=True)
    (tmp_path / 'd' / 'run' / 'DRAIN').write_text('1\n')
    out, calls, gone = run_drain_watch(tmp_path / 'd', ['empty'])
    assert calls == 0 and gone is None and 'drain file' in out
    # a longer grace needs more checks in a row (300 s = 10)
    out, calls, gone = run_drain_watch(tmp_path / 'e', ['empty'] * 9 + ['fail'] + ['empty'] * 10,
                                       grace=300)
    assert calls == 20 and 'for 10 checks (>= 300 s)' in gone
    # the job's end: exit 6 with a loud line when it left for this reason
    text = (FASTCHAIN / 'env.sh').read_text()
    assert 'if [ -e $O/gpu-gone.txt ]; then' in text and 'LEFT BECAUSE THE GPU JOB IS GONE' \
        in text and 'exit 6' in text


def test_env_node_leaves_within_a_minute_when_the_gpu_job_is_gone(tmp_path):
    def join_wait(root, answers):
        out, calls = run_block(root, 'env.sh', '# --- join wait:', '# --- end join wait ---',
                               answers, env={'FC_WAIT_N': '30'}, prefix='have() { false; }\n')
        assert out.returncode == 0, out.stderr
        return out.stdout, calls

    out, calls = join_wait(tmp_path / 'a', ['CANCELLED'])  # a cancelled run's stray
    assert calls == 1 and 'GPU job gone before this node joined' in out
    assert 'block done' not in out
    out, calls = join_wait(tmp_path / 'b', ['RUNNING', 'noisy', 'empty'])  # every 12 x 5 s
    assert calls == 3 and 'gone before this node joined: rc=0 out=[]' in out
    out, calls = join_wait(tmp_path / 'c', ['fail'])  # unknown is not gone: the wait runs out
    assert calls == 3 and 'block done' in out


def test_gpu_sh_refuses_to_start_when_the_launcher_heartbeat_is_stale(tmp_path):
    """A stale (or missing) heartbeat is read once more after `sleep 30` (S1, NFS attribute
    cache) and refused only if still stale; `sleep` here records the call instead."""
    def check(root, age, during_sleep=''):
        run = root / 'run'
        run.mkdir(parents=True)
        if age is not None:
            (run / 'launcher-alive').touch()
            os.utime(run / 'launcher-alive', (time.time() - age,) * 2)
        out, _ = run_block(root, 'gpu.sh', 'stop_once() {', '# --- end launcher check ---',
                           [], env={'FC_LAUNCHER_STALE_SECONDS': '120'},
                           prefix=f'sleep() {{ echo "slept $1"; {during_sleep} :; }}\n')
        return out, run

    out, run = check(tmp_path / 'fresh', 5)
    assert out.returncode == 0 and 'block done' in out.stdout and 'slept' not in out.stdout
    assert 'launcher heartbeat 5 s old' in (run / 'gpu-started').read_text()
    assert not (run / 'STOP').exists()
    for name, age, said in (('stale', 300, 'heartbeat 30'), ('missing', None,
                                                              'heartbeat missing')):
        out, run = check(tmp_path / name, age)
        assert out.returncode == 3 and not (run / 'gpu-started').exists(), name
        assert 'reading it again in 30 s' in out.stdout and 'slept 30' in out.stdout, name
        assert (run / 'STOP').read_text().startswith(
            f'launcher gone before GPU start: {said}'), name
    # the second reading sees the launcher's latest touch (a cached mtime refreshed)
    out, run = check(tmp_path / 'cached', 300, 'touch "$RUN/launcher-alive";')
    assert out.returncode == 0 and 'slept 30' in out.stdout, out.stdout + out.stderr
    assert 'launcher heartbeat 0 s old' in (run / 'gpu-started').read_text()
    assert not (run / 'STOP').exists()


def test_prep_min_free_bytes_and_new_switches_reach_the_jobs():
    plan = plan_for(cards=3, wall_seconds=2400)
    env = launch.job_env(plan)
    assert 'export FC_PREP_MIN_FREE_BYTES=15000000000' in env
    assert plan['knobs']['prepared_kernels'].endswith('+residual')
    assert plan['knobs']['diagnostics_every'] == 512
    off = launch.job_env(plan_for(cards=3, prep_scratch_min_free=False))
    assert 'export FC_PREP_MIN_FREE_BYTES=0' in off


def test_time_limits_refuse_a_prep_job_longer_than_its_partition_allows():
    plan = plan_for(cards=3)
    assert plan['partition_max_minutes'] == {'gpu': 0, 'env': 0, 'prep': 0}
    assert preflight.check_time_limits(plan).ok
    capped = copy.deepcopy(plan)
    capped['partition_max_minutes']['prep'] = 60
    assert not preflight.check_time_limits(capped).ok  # 50 min wall + margins > 60
    unknown = copy.deepcopy(plan)
    unknown['partition_max_minutes']['env'] = None
    assert 'no entry' in preflight.check_time_limits(unknown).detail
    long = plan_for(cards=2, long_run=True)
    assert long['wall_seconds'] == 72000 and long['gpu_minutes'] > 1200
    assert preflight.check_time_limits(long).ok
    long['partition_max_minutes']['gpu'] = 48 * 60
    assert preflight.check_time_limits(long).ok  # 20 h fits a 48 h partition
    nojoin = plan_for(cards=2, env_min_join_seconds=3000)
    assert 'join window' in preflight.check_time_limits(nojoin).detail


def test_time_limits_refuse_drivers_that_end_by_design_before_the_gpu_wall():
    """#586 review M2: driver_steady_seconds 4800 made every driver leave a 20 h run after
    ~83 min with no DRAIN; env_lost would then stop the chain."""
    long = plan_for(cards=2, long_run=True)
    assert long['knobs']['driver_warm_seconds'] + long['knobs']['driver_steady_seconds'] \
        >= long['wall_seconds'] == 72000  # the shipped profile can run the 20 h wall
    old = plan_for(cards=2, long_run=True, driver_steady_seconds=4800)
    result = preflight.check_time_limits(old)
    assert not result.ok and 'drivers end by design' in result.detail and '4980 s' in result.detail
    assert preflight.check_time_limits(plan_for(cards=2, driver_steady_seconds=4800)).ok  # 3000 s


def test_memory_budget_with_shards_counts_remote_clients_not_local_pools():
    remote = plan_for(cards=3)
    local = plan_for(cards=3, remote_prepare=False, preparation_workers=24,
                     assembly_workers=24)
    est_remote = preflight.memory_estimate(remote, {}, MODEL_BYTES)
    est_local = preflight.memory_estimate(local, {}, MODEL_BYTES)
    assert est_local['workers'] > est_remote['workers']
    assert preflight.check_memory(remote, good_facts(remote)).ok



HWCHECK = FASTCHAIN / 'rl5-long-run-1-hwcheck.toml'


def hwcheck_plan(cards=2, job_mem=200, **changes):
    values = run_profile.values(run_profile.load_profile(HWCHECK))
    values.update(changes)
    values['job_mem_g'] = {**values['job_mem_g'], str(cards): job_mem}
    return launch.build_plan('t1', values, run_profile.load_site(SITE), cards=cards,
                             card_type='A100-80', layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[probe_row(gpus=cards, free=cards)],
                             probe_only=True, long_run=True)


def learner_budget(plan, gate_dataplane, model_bytes, monkeypatch):
    """The learner's own budget for this plan: the dataplane roles.py writes and the
    inputs SegmentLearner._start_sgd_process computes, through the learner's functions."""
    from dataclasses import dataclass

    from stpd.rl import sgd_process
    from stpd.rl.dataplane_shards import shard_budget
    from stpd.rl.segment_learner import binary_preparer_arguments

    @dataclass(frozen=True)
    class Settings:  # the SegmentConfig fields these functions read
        prepared_bytes: int
        preparation_workers: int = 1
        preparation_threads: int = 1
        capacity_rows: int = 1000
        capacity_limit_rows: int | None = None
        terminal_games: int = 8
        hp_battles: int = 8

    k, p = plan['knobs'], plan['placement']
    settings = Settings(int(k['prepared_gib'] * 1024**3))
    source = k['source_gb'] * 1024**3
    dataplane = {**gate_dataplane, 'sgd_process': True, 'source_bytes': source,
                 'prepare_source_bytes': source, 'preparation_workers': k['preparation_workers'],
                 'assembly_workers': k['assembly_workers'],
                 'wal_max_bytes': k['wal_max_gib'] * 1024**3}
    if k['shards']:
        dataplane['shards'] = k['shards']
    if k['remote_prepare']:
        dataplane['remote_prepare'] = (
            {'client_processes': k['remote_prepare_client_processes']}
            if k['remote_prepare_client_processes'] else {})
    if p['ranks'] > 1:
        dataplane['sgd_data_parallel'] = {'world': p['ranks'], 'backend': 'nccl'}
    dataplane.setdefault('memory_limit_bytes', plan['job_mem_g'] * 1024**3)
    batches = k['prepared_batches']
    if k['shards']:
        own = binary_preparer_arguments(
            {**dataplane, 'persistent_pools': False, 'remote_prepare': None,
             'preparation_workers': 1, 'assembly_workers': 1, 'label_workers': 1},
            settings, batches)
        prepare_source, prepared, shard_workers = shard_budget(dataplane, settings, batches,
                                                               k['shards'])
    else:
        own = binary_preparer_arguments(dataplane, settings, batches)
        prepare_source, prepared, shard_workers = own['max_source_bytes'], \
            settings.prepared_bytes, 0
    tmpfs = plan['site']['gpu_local_tmp'].startswith('/dev/shm')
    monkeypatch.setattr(sgd_process, '_filesystem', lambda _path: 'tmpfs' if tmpfs else 'xfs')
    budget = sgd_process.memory_budget(
        options=sgd_process.sgd_options(dataplane), device=p['learner_device'],
        model_bytes=model_bytes, source_bytes=source, prepare_source_bytes=prepare_source,
        prepared_bytes=prepared, pinned_bytes=settings.prepared_bytes,
        wal_bytes=dataplane['wal_max_bytes'],
        workers=own['workers'] + own['assembly_workers'] + own['label_workers'] + 4
        + shard_workers, paths={'sources': Path('s'), 'arenas': Path('a'), 'wal': Path('w')})
    return budget


DUMP = {'sgd_offline_dump_every': 50}


@pytest.mark.parametrize('plan_args,gate', [
    ({}, DUMP),  # the hwcheck: 3 shards, remote prepare, SGD offline dump on
    ({}, {}),
    ({'shards': 0}, {}),  # unsharded: the local pools count, remote prepare or not
    ({'shards': 0, 'remote_prepare': False}, DUMP),
    ({'shards': 2, 'remote_prepare': False}, {'label_workers': 3}),
    ({'shards': 1}, {'memory_budget': {'worker_process': 2 * 1024**3},
                     'memory_headroom_fraction': 0.1}),
    ({'cards': 3}, DUMP),  # two data-parallel ranks
    ({'tmpfs': True}, {}),
])
def test_preflight_memory_is_the_learners_own_budget(plan_args, gate, monkeypatch):
    """hwcheck 11-19: the learner refused at 87.13 GiB what preflight passed at 78 GiB
    (no offline-dump term, its own worker/controller formula). Same items, same bytes.
    `learner_budget` copies by hand the input composition of `_start_sgd_process` and the
    dataplane keys roles.py writes: drift in those two places is not covered here."""
    pytest.importorskip('torch')
    args = dict(plan_args)
    cards, tmpfs = args.pop('cards', 2), args.pop('tmpfs', False)
    plan = hwcheck_plan(cards=cards, **args)
    if tmpfs:
        plan['site']['gpu_local_tmp'] = '/dev/shm/fc'
    learner = learner_budget(plan, gate, MODEL_BYTES, monkeypatch)
    est = preflight.memory_estimate(plan, gate, MODEL_BYTES)
    assert {row['item']: row['bytes'] for row in learner['items'] if row['counted']} \
        == est['items']
    assert (learner['counted_bytes'], learner['usable_bytes'], learner['limit_bytes']) \
        == (est['counted'], est['usable'], est['limit'])


def test_preflight_refuses_a_job_the_learner_refuses_with_the_numbers():
    """The hwcheck's 87.13 GiB with the dump on: refused at a 100 GiB job (usable 80);
    the same job passes without the dump (67.77 GiB)."""
    plan = hwcheck_plan(job_mem=100)
    on = preflight.check_memory(plan, {**good_facts(plan), 'gate_dataplane': DUMP})
    assert not on.ok
    assert 'learner budget 87.1' in on.detail and '> usable 80.00 GiB' in on.detail
    assert 'offline_dump 19.36' in on.detail and 'sgd_process_memory_budget_exceeded' \
        in on.detail
    off = preflight.check_memory(plan, good_facts(plan))
    assert off.ok and 'learner budget 67.7' in off.detail and 'offline_dump' not in off.detail
    missing = preflight.check_memory(plan, {**good_facts(plan), 'gate_dataplane': None})
    assert not missing.ok and 'no gate dataplane.json' in missing.detail
    unknown = preflight.check_memory(plan, {**good_facts(plan), 'model_bytes': None})
    assert unknown.ok and unknown.warn and 'model bytes unknown' in unknown.detail


def test_preflight_refuses_unix_socket_paths_over_the_af_unix_limit():
    """hwcheck 11-19: the learner died binding <work_root>/run-<tag>/handoff.sock at 111
    bytes (`OSError: AF_UNIX path too long`); the limit is 107 (sun_path 108 with NUL)."""
    plan = plan_for(cards=2)
    ok = preflight.check_unix_sockets(plan)
    assert ok.ok and 'handoff' in ok.detail
    long = copy.deepcopy(plan)
    long['run'] = '/' + 'w' * (111 - len('/handoff.sock') - 1)
    assert len(preflight.unix_socket_paths(long)['handoff']) == 111
    result = by_name(preflight.checks(long, good_facts(long)))['unix_sockets']
    assert not result.ok and 'handoff socket' in result.detail and '111 bytes' in result.detail
    assert 'limit 107 bytes' in result.detail
    env = copy.deepcopy(plan)
    env['site']['env_tmp_root'] = '/' + 'e' * 90
    result = preflight.check_unix_sockets(env)
    assert not result.ok and 'aggregator socket' in result.detail
    assert 'admission socket' in result.detail and 'handoff' not in result.detail
    # Exactly at the limit binds: a real bind on this OS for a path within both limits.
    import socket
    import tempfile
    with tempfile.TemporaryDirectory(dir='/tmp') as root:
        path = os.path.join(root, 'h.sock')
        assert len(path) <= preflight.UNIX_PATH_MAX
        server = socket.socket(socket.AF_UNIX)
        server.bind(path)
        server.close()


def test_learner_setup_failure_ends_the_process_with_threads_left_running(tmp_path):
    """hwcheck 11-19: the learner failed in setup after SegmentLearner was built (its
    threads and child processes never closed); the process did not exit, so gpu.sh's
    `wait` and the job held the cards until a scancel. It now ends with rc 6, report and
    STOP written."""
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'effective-profile.json').write_text(json.dumps({'knobs': {}}))
    script = tmp_path / 'drive.py'
    script.write_text(f"""
import ast, sys, threading
sys.argv = ['roles.py', 'learner', {str(run)!r}]
source = open({str(FASTCHAIN / 'roles.py')!r}).read()
tree = ast.parse(source)
main = [n for n in tree.body if isinstance(n, ast.If)]
body = [n for n in tree.body if not isinstance(n, ast.If)]
space = {{'__name__': 'roles', '__file__': {str(FASTCHAIN / 'roles.py')!r}}}
exec(compile(ast.Module(body, []), 'roles.py', 'exec'), space)
def learner():  # a built learner whose worker thread never ends, then a failing bind
    threading.Thread(target=threading.Event().wait, name='left-running').start()
    raise OSError('AF_UNIX path too long')
space['learner'] = learner
space['__name__'] = '__main__'
exec(compile(ast.Module(main, []), 'roles.py', 'exec'), space)
""")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          timeout=30)
    assert done.returncode == 6, done.stderr
    report = json.loads((run / 'learner-report.json').read_text())
    assert report['setup_failure'] and 'AF_UNIX path too long' in report['failure']
    assert (run / 'STOP').read_text().startswith('learner failure setup OSError')


# ---------------- preflight (job side) ----------------

def test_job_side_pure_helpers():
    assert preflight.scratch_ok(31 * 10**9, 15)[0]
    assert not preflight.scratch_ok(29 * 10**9, 15)[0]
    assert preflight.local_fs('tmpfs') and preflight.local_fs('xfs')
    assert preflight.local_fs('ext2/ext3') and preflight.local_fs('btrfs')
    for other in ('nfs4', 'lustre', 'unknown', 'UNKNOWN (0x19830326)', 'beegfs', ''):
        assert not preflight.local_fs(other)


# ---------------- readout ----------------

def jsonl_text(records):
    """JSON lines as the roles write them: every line ends with a newline."""
    return ''.join(json.dumps(record) + '\n' for record in records)


def write_run(run, cards=3):
    plan = plan_for(cards=cards)
    run.mkdir()
    (run / 'plan.json').write_text(json.dumps(plan))
    t0 = 1000.0
    events = [{'t': t0, 'kind': 'training_started'}]
    events += [{'t': t0 + i, 'kind': 'progress', 'stepped': True, 'rows': 8000,
                'terminal_rows': 600, 'hp_rows': 400, 'seconds': 1.0} for i in range(1, 1300)]
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    status = [{'t': t0 + i, 'queued_rows': 50_000, 'timing': {
        'preparation_wait_seconds': 0.1 * i, 'sgd_stage_wait_seconds': 0.05 * i,
        'optimizer_attempt_seconds': 0.8 * i},
        'fast_chain': {'learner': {'admitted_rows': 8100 * i, 'capacity_dropped_rows': 10 * i}}}
        for i in range(0, 1300, 10)]
    (run / 'learner-status.jsonl').write_text(jsonl_text(status))
    service = [{'t': t0 + i, 'handoff_q': 3, 'service': {'rows': 2000 * i,
                'device_seconds': 0.7 * i}, 'handoff': {'written': i, 'dropped': 0}}
               for i in range(0, 1300, 5)]
    (run / 'service-status-0.jsonl').write_text(jsonl_text(service))
    (run / 'gpu.csv').write_text('\n'.join(
        f'{int((t0 + i) * 1000)}, {c}, {90 if c else 70}, 30000'
        for i in range(0, 1300, 2) for c in range(cards)))
    return plan


def test_readout_edge_table_target_and_loss_table(tmp_path):
    run = tmp_path / 'run-t1'
    write_run(run)
    result = readout.build(run, 1200)
    assert result['name'] == '3卡 · 1推理+2训练 · A100-40'
    # incl. aux = td + terminal + hp (9,000/s); td only shown beside it
    assert result['training']['rows_h'] == pytest.approx(9000 * 3600, rel=0.01)
    assert result['training']['td_rows_h'] == pytest.approx(8000 * 3600, rel=0.01)
    assert result['training']['aux_share'] == pytest.approx(1000 / 9000, rel=0.01)
    assert result['verdict'] == 'meets target'  # 3,240万 > 3,000万 (td only would fail)
    assert result['training']['prepare_wait_pct'] == pytest.approx(10, abs=0.5)
    assert result['services'][0]['rows_s'] == pytest.approx(2000)
    assert result['gpu']['1']['busy_pct'] == 90
    table = result['loss_table']
    assert table[0]['cause'].startswith('ideal') and table[1]['cause'] == 'measured'
    text = readout.render(result)
    assert 'target: 3,000万' in text and 'loss table' in text and 'infer 0' in text
    assert 'incl. aux' in text and 'td only' in text


# Value sums (learning_diagnostics.FIELDS) of two rows: targets 0.2/0.4, predictions
# 0.25/0.35 -> EV 0.75, MSE 0.0025; HP: one row, error 0.02 -> MAE 2 HP points.
TD_SUMS = [2.0, 0.6, 0.2, 0.0, 0.005, 0.1]
HP_SUMS = [1.0, 0.5, 0.25, 0.02, 0.0004, 0.02]
NONE_SUMS = [0.0] * 6


def write_record_inputs(run):
    """Adds what the run record reads to a write_run directory: learner diagnostics,
    boundary sections, checkpoints, driver lines and the identity files."""
    t0 = 1000.0
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    heads = {'td': TD_SUMS, 'terminal': NONE_SUMS, 'hp': HP_SUMS}
    for event in events:
        if event['kind'] != 'progress':
            continue
        i = round(event['t'] - t0)
        event.update(first_use=7000 * i, first_use_multi=3000 * i, entropy=1.5,
                     approx_kl_mu_theta=0.01, clip_fraction=0.1, value_statistics={
                         'all': heads, 'act1': heads, 'act2': {h: NONE_SUMS for h in heads},
                         'act3': {h: NONE_SUMS for h in heads},
                         'boss_floor': {h: NONE_SUMS for h in heads}})
        if i % 100 == 1:
            event['advantage_raw'] = {'multi_rows': 100, 'mean': 0.01, 'std': 0.2}
            event['sgd_timing'] = {'boundary_sections': {'gather': 0.5, 'assemble': 1.5},
                                   'boundary_sections_cpu': {'gather': 0.4},
                                   'boundary_seconds': 2.0}
    events += [{'t': t0 + 1300, 'kind': 'progress', 'stepped': False, 'kl_stopped': True},
               {'t': t0 + 1301, 'kind': 'checkpoint_published',
                'checkpoint_artifact_id': 'cp-1', 'sequence': 1},
               {'t': t0 + 1302, 'kind': 'checkpoint_published',
                'checkpoint_artifact_id': 'cp-2', 'sequence': 2},
               {'t': t0 + 1303, 'kind': 'fast_handoff_lost'}]
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    (run / 'effective-profile.json').write_text(json.dumps({'knobs': {
        'replay_k': {'value': 4}, 'segment_format': {'value': 'stpd/rl-fast-segment-4',
                           'overridden_from': 'stpd/rl-fast-segment-3'},
        'ascension_mix': {'value': {'0': 0.5, '10': 0.5}},
        'exploration_ladder': {'value': [0.0, 0.1]},
        'hp_combat_weights': {'value': {'normal': 1.0, 'elite': 1.0, 'boss': 0.3}}}}))
    (run / 'facts.json').write_text(json.dumps({
        'src_rev': 'abc123def4567890', 'src_checkout': {'git': True, 'dirty': False}}))
    (run / 'learner').mkdir()
    (run / 'learner' / 'learner.json').write_text(json.dumps({'loss': {
        'hp_coef': 0.1, 'hp_advantage_coef': 0.005,
        'hp_advantage_scope': 'combat_ticket'}}))
    driver = run / 'env-n0' / 'p0'
    driver.mkdir(parents=True)

    def closed(ref, t, floor, ascension=0, terminal='defeat', **changes):
        return {'event': 'closed', 't': t, 'game_ref': ref, 'reason': 'terminal',
                'arm': 'control', 'start': 'new_run', 'floor': floor, 'replay_k': 1,
                'group': ref, 'ascension': ascension, 'terminal': terminal, **changes}
    lines = [{'event': 'admission', 'game_ref': ref, 'ok': True, 'code': None}
             for ref in ('a', 'b', 'c', 'd', 'e', 'f')]
    lines += [{'event': 'admission', 'game_ref': 'g', 'ok': False, 'code': 'protocol'},
              closed('a', 1_000, 17), closed('b', 2_000, 34),
              closed('c', 3_000, 48, terminal='victory'), closed('d', 4_000, 49, ascension=10),
              closed('e', 5_000, 40, arm='explore'), closed('f', 6_000, 40, start='replay'),
              closed('g', 7_000, 40), closed('h', 8_000, 12, reason='timeout',
                                             detail='episode_seconds', terminal=None),
              {'event': 'open_refused', 'reason': 'no_slot'}, {'event': 'slot_failed'}]
    (driver / 'driver.jsonl').write_text(jsonl_text(lines))


def test_readout_run_record_carries_identity_learning_games_and_incidents(tmp_path, capsys):
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    r = readout.build(run, 1200)
    assert r['schema'] == readout.SCHEMA == 'spireagent/friday-fastchain-run-record-1'
    i = r['identity']
    assert i['name'] == '3卡 · 1推理+2训练 · A100-40' and i['source_revision'] == 'abc123def4567890'
    assert i['source_dirty'] is False and len(i['profile_sha256']) == 64
    assert i['overridden_knobs'] == {'segment_format': 'stpd/rl-fast-segment-4'}
    assert i['recipe'] == {'exploration_ladder': [0.0, 0.1], 'ascension_mix': {
        '0': 0.5, '10': 0.5}, 'replay_k': 4, 'save_starts': None,
        'segment_format': 'stpd/rl-fast-segment-4',
        'hp_coef': 0.1, 'c_hp': 0.005, 'c_hp_scope': 'combat_ticket', 'explore_ratio_floor': 0.0,
        'hp_combat_weights': {'normal': 1.0, 'elite': 1.0, 'boss': 0.3},
        'hp_potion_mode': None,  # a plan without the knob (ticket H)
        'kl_stop_scope': None, 'lr_warmup_steps': None}  # nor the ticket K knobs
    p = r['throughput']
    assert p['run_training_rows_per_h_incl_aux'] == pytest.approx(9000 * 3600, rel=1e-3)
    assert p['run_training_rows_per_h_td_only'] == pytest.approx(8000 * 3600, rel=1e-3)
    assert p['latest_training_rows_per_h_incl_aux'] == pytest.approx(9000 * 3600, rel=0.01)
    assert p['first_use_rows_per_h'] == pytest.approx(7000 * 3600, rel=1e-3)
    assert p['first_use_ratio_of_admitted'] == pytest.approx(7000 / 8100, rel=0.01)
    assert p['admitted_rows_total'] == 8100 * 1290 and p['kl_stopped_attempts'] == 1
    for part in ('latest', 'run_mean'):
        x = r['learning'][part]
        assert x['value']['all']['td']['explained_variance'] == pytest.approx(0.75)
        assert x['value']['all']['td']['mse'] == pytest.approx(0.0025)
        assert x['value']['all']['hp']['mae'] == pytest.approx(2.0)  # HP points
        assert x['value']['all']['terminal']['explained_variance'] is None
        assert x['value']['act3']['td']['rows'] == 0
        assert x['entropy'] == pytest.approx(1.5) and x['clip_fraction'] == pytest.approx(0.1)
    assert r['learning']['run_mean']['advantage_raw']['datasets'] == 13
    assert r['learning']['run_mean']['advantage_raw']['std'] == pytest.approx(0.2)
    games = r['training_games']
    every = games['rolling']['all']
    assert every['games'] == 4 and every['mean_floor'] == 37 and every['win_rate'] == 0.25
    assert every['reward_undefined_games'] == 1  # A10 floor-49 loss has no reward class
    a0 = games['run']['A0']
    assert a0['mean_reward_v21'] == pytest.approx(
        (0.5 * (17 / 48) ** 2 + 0.5 * (34 / 48) ** 2 + 0.2 + 1.0) / 3)
    assert {k: (b['reached'], b['cleared']) for k, b in a0['bosses'].items()} == {
        'act1_boss': (3, 2), 'act2_boss': (2, 2), 'act3_boss': (1, 1)}
    assert games['run']['A10']['bosses']['act3_boss2'] == {
        'games': 1, 'reached': 1, 'cleared': 0, 'clear_rate': 0.0,
        'clear_rate_given_reached': 0.0}
    assert every['act3_reached_rate'] == 0.75  # floors 34, 48 (won) and 49 passed the act-2 Boss
    # A3: every arm's full games; control's are the top-level numbers
    assert sorted(games['arms']) == ['control', 'explore']
    assert games['arms']['control']['run'] == games['run']
    assert games['arms']['control']['rolling'] == games['rolling']
    explore = games['arms']['explore']['rolling']['all']
    assert (explore['games'], explore['mean_floor'], explore['act3_reached_rate']) == (1, 40, 1)
    inc = r['incidents']
    assert inc['env_closed_by_reason'] == {'terminal': 7, 'timeout': 1}
    assert inc['env_close_details'] == {'timeout': {'episode_seconds': 1}}
    assert inc['admission_refused_by_code'] == {'protocol': 1}
    assert inc['open_refused_by_reason'] == {'no_slot': 1}
    assert inc['driver_failures_by_kind'] == {'slot_failed': 1} and inc['handoff_lost'] == 1
    boundary = r['boundary_sections']['run']
    assert boundary['datasets'] == 13
    assert boundary['boundary_sections_seconds_mean'] == {'gather': 0.5, 'assemble': 1.5}
    assert [c['checkpoint_artifact_id'] for c in r['checkpoints']] == ['cp-1', 'cp-2']
    text = readout.render(r)
    for line in ('identity: src abc123def456', 'incl. aux', 'first use:',
                 'EV vs lambda-return 0.750', 'HP MAE 2.00 HP', 'training games A0',
                 'Boss cleared act1 67%', 'admission refused', 'boundary per dataset (13)',
                 'checkpoints: 2, last cp-2', 'training games arm explore A0 (full, last 100): '
                 '1 games, floor 40.0, win 0.0%, act 3 reached 100%'):
        assert line in text, line
    assert readout.main([str(run), '--json']) == 0
    assert json.loads(capsys.readouterr().out)['learning'] == json.loads(
        json.dumps(r['learning']))
    events = (run / 'learner-events.jsonl').read_text().replace('[2.0, 0.6, 0.2, 0.0, 0.005, 0.1]',
                                                              '[2.0, 0.6]', 1)
    (run / 'learner-events.jsonl').write_text(events)
    with pytest.raises(ValueError, match='2 fields, expected 6'):
        readout.build(run, 1200)  # fails loudly, never a guessed EV


def test_readout_run_record_carries_the_hp_share_and_the_hp_score_by_encounter(tmp_path):
    # RL5-METHODS A2: c_hp * A_hp's share of the advantage variance (learner) and the
    # format-4 per-encounter counters (each service's latest cumulative assembler report).
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    r = readout.build(run, 1200)  # c_hp 0 / format 3: neither section has a number
    assert r['hp_score'] == {}
    assert r['learning']['run_mean']['advantage_raw']['hp_share'] is None
    text = readout.render(r)
    assert 'HP term' not in text and 'HP score by encounter' not in text
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    for event in events:
        if 'advantage_raw' in event:  # 13 datasets: 6 at a share of 0.1, then 7 at 0.3
            event['advantage_raw'].update(hp_std=0.05,
                                          hp_share=0.1 if event['t'] < 1600 else 0.3)
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    zero = {'battles': 0, 'deaths': 0, 'hp_change': 0}

    def status(t, normal, boss):
        return {'t': t, 'service': {'rows': 1}, 'assembler': {'hp_score': {'by_encounter': {
            'normal': normal, 'elite': zero, 'boss': boss, 'unknown': zero}}}}
    with open(run / 'service-status-0.jsonl', 'a') as handle:
        handle.write(jsonl_text([status(2300, {'battles': 10, 'deaths': 1,
                                               'hp_change': -100},
                                        {'battles': 2, 'deaths': 0, 'hp_change': -40})]))
    (run / 'service-status-1.jsonl').write_text(jsonl_text([
        status(2200, zero, zero),
        status(2300, {'battles': 20, 'deaths': 2, 'hp_change': -260},
               {'battles': 1, 'deaths': 1, 'hp_change': -50})]) + '{"t": 2305, "assem')
    r = readout.build(run, 1200)
    assert r['learning']['run_mean']['advantage_raw']['hp_share'] == pytest.approx(2.7 / 13)
    assert r['learning']['run_mean']['advantage_raw']['hp_std'] == pytest.approx(0.05)
    assert r['hp_score'] == {
        'normal': {'combats': 30, 'deaths': 3, 'death_rate': 0.1, 'mean_net_hp_change': -12.0},
        'elite': {'combats': 0, 'deaths': 0, 'death_rate': None, 'mean_net_hp_change': None},
        'boss': {'combats': 3, 'deaths': 1, 'death_rate': pytest.approx(1 / 3),
                 'mean_net_hp_change': -30.0},
        'unknown': {'combats': 0, 'deaths': 0, 'death_rate': None,
                    'mean_net_hp_change': None}}
    text = readout.render(r)
    assert 'HP term (c_hp A_hp) run mean: 20.8% of advantage variance' in text
    assert ('HP score by encounter (combats, deaths, mean net HP change): normal 30 / 3 / '
            '-12.0, elite 0 / 0 / ') in text


def test_readout_reads_only_appended_bytes_and_waits_for_a_torn_line(tmp_path):
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    events, driver = run / 'learner-events.jsonl', run / 'env-n0' / 'p0' / 'driver.jsonl'
    folded = [events, run / 'learner-status.jsonl', driver]
    reader = readout.Readout(run, 1200)
    before = reader.update().record()
    assert reader.read_bytes == sum(path.stat().st_size for path in folded)
    assert before == readout.build(run, 1200)
    read = reader.read_bytes
    reader.update()
    assert reader.read_bytes == read  # nothing new: nothing read
    heads = {'td': TD_SUMS, 'terminal': NONE_SUMS, 'hp': HP_SUMS}
    new_events = jsonl_text({'t': 2310.0 + i, 'kind': 'progress', 'stepped': True,
                             'rows': 8000, 'terminal_rows': 600, 'hp_rows': 400,
                             'seconds': 1.0, 'value_statistics': {'all': heads}}
                            for i in range(3))
    new_games = jsonl_text([{'event': 'admission', 'game_ref': 'z', 'ok': True},
                            {'event': 'closed', 't': 9_000, 'game_ref': 'z',
                             'reason': 'terminal', 'arm': 'control', 'start': 'new_run',
                             'floor': 20, 'replay_k': 1, 'group': 'z', 'ascension': 0,
                             'terminal': 'defeat'}])
    torn = '{"t": 2320.0, "kind": "checkpoint_published", "checkpoint_artifact_id"'
    with events.open('a') as handle:
        handle.write(new_events + torn)
    with driver.open('a') as handle:
        handle.write(new_games)
    after = reader.update().record()
    # Only the appended whole lines were read; the torn line waits, nothing earlier is lost.
    assert reader.read_bytes - read == len(new_events) + len(new_games)
    assert after['throughput']['updates'] == before['throughput']['updates'] + 3
    assert after['learning']['run_mean']['attempts'] == \
        before['learning']['run_mean']['attempts'] + 3
    assert after['training_games']['run']['all']['games'] == 5
    assert [c['checkpoint_artifact_id'] for c in after['checkpoints']] == ['cp-1', 'cp-2']
    assert after == readout.build(run, 1200)  # incremental == one fresh read
    with events.open('a') as handle:
        handle.write(': "cp-3"}\n')
    assert [c['checkpoint_artifact_id'] for c in reader.update().record()['checkpoints']] == [
        'cp-1', 'cp-2', 'cp-3']
    with events.open('a') as handle:
        handle.write('{"t": 2330.0, "kind": \n')
    with pytest.raises(ValueError, match='not JSON'):
        readout.Readout(run, 1200).update()  # a broken complete line fails loudly


def test_readout_counts_closes_without_a_natural_end_apart(tmp_path):
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    driver = run / 'env-n0' / 'p0' / 'driver.jsonl'
    base = {'event': 'closed', 'reason': 'terminal', 'arm': 'control', 'start': 'new_run',
            'replay_k': 1, 'ascension': 0}
    with driver.open('a') as handle:
        handle.write(jsonl_text([
            {'event': 'admission', 'game_ref': 'n1', 'ok': True},
            {'event': 'admission', 'game_ref': 'n2', 'ok': True},
            {**base, 't': 9_000, 'game_ref': 'n1', 'group': 'n1', 'floor': None,
             'terminal': None},  # the kernel closed it 'terminal' with no public end
            {**base, 't': 9_500, 'game_ref': 'n2', 'group': 'n2', 'floor': 30,
             'terminal': None}]))
    r = readout.build(run, 1200)
    games = r['training_games']
    assert games['unscored_closes'] == 2
    assert games['run']['all']['games'] == 4 and games['run']['all']['win_rate'] == 0.25
    assert 'closes without a natural end' in readout.render(r)


def _many_control_games(run, n, start_t=10_000):
    """n more complete A0 control games (floor 10 + i % 30, every 7th a win) on driver p0."""
    lines = []
    for i in range(n):
        ref = f'm{i}'
        lines += [{'event': 'admission', 'game_ref': ref, 'ok': True},
                  {'event': 'closed', 't': start_t + i, 'game_ref': ref, 'reason': 'terminal',
                   'arm': 'control', 'start': 'new_run', 'floor': 10 + i % 30,
                   'replay_k': 1, 'group': ref, 'ascension': 0,
                   'terminal': 'victory' if i % 7 == 0 else 'defeat'}]
    with (run / 'env-n0' / 'p0' / 'driver.jsonl').open('a') as handle:
        handle.write(jsonl_text(lines))


def _set_knob(run, name, value):
    path = run / 'effective-profile.json'
    profile = json.loads(path.read_text())
    profile['knobs'][name] = {'value': value}
    path.write_text(json.dumps(profile))


def test_readout_rolling_window_defaults_to_the_last_100_and_takes_the_profile_windows(tmp_path):
    """#556: `readout_rolling_games` [100] (the default) and a run frozen without the knob give
    the same rolling section as before (last 100, no extra key); [30, 1000] puts the last 30
    in `rolling` and the last 1000 beside it, per arm too, incrementally."""
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    _many_control_games(run, 150)
    old = readout.build(run, 1200)  # no knob in the profile: a run frozen before #556
    games = old['training_games']
    assert games['rolling_games'] == 100 and 'rolling_windows' not in games
    assert 'rolling_windows' not in games['arms']['control']
    last = [10 + i % 30 for i in range(50, 150)]  # the newest 100 by close time
    assert games['rolling']['all']['games'] == 100
    assert games['rolling']['all']['mean_floor'] == pytest.approx(sum(last) / 100)
    assert games['rolling']['all']['win_rate'] == pytest.approx(
        sum(i % 7 == 0 for i in range(50, 150)) / 100)
    assert games['run']['all']['games'] == 154
    _set_knob(run, 'readout_rolling_games', [100])
    new = readout.build(run, 1200)  # the default: the same record (bar the profile digest)

    def lines(record):
        return [line for line in readout.render(record).splitlines()
                if not line.startswith('identity:')]
    assert {**new, 'identity': None} == {**old, 'identity': None}
    assert lines(new) == lines(old)
    assert 'training games A0 (control, full, last 100): 100 games' in readout.render(old)

    _set_knob(run, 'readout_rolling_games', [30, 1000])
    reader = readout.Readout(run, 1200)
    reader.update()
    _many_control_games(run, 20, start_t=20_000)  # appended after the first read
    r = reader.update().record()
    assert r == readout.build(run, 1200)  # incremental == one fresh read
    games = r['training_games']
    assert games['rolling_games'] == 30 and games['rolling']['all']['games'] == 30
    newest = [10 + i % 30 for i in range(130, 150)] + [10 + i % 30 for i in range(20)]
    assert games['rolling']['all']['mean_floor'] == pytest.approx(sum(newest[-30:]) / 30)
    wide = games['rolling_windows']['1000']['all']
    assert wide['games'] == games['run']['all']['games'] == 174
    # per ascension the deque holds the largest window too, not the first
    assert games['rolling_windows']['1000']['A0']['games'] == games['run']['A0']['games'] > 30
    assert games['arms']['control']['rolling_windows'] == games['rolling_windows']
    assert games['arms']['explore']['rolling_windows']['1000']['all']['games'] == 1
    text = readout.render(r)
    assert 'training games A0 (control, full, last 30): 30 games' in text
    assert 'training games all (control, full, last 1000): 174 games' in text
    assert 'training games arm explore A0 (full, last 1000): 1 games' in text
    with pytest.raises(ValueError, match='positive ints'):
        readout.Readout(run, 1200, rolling=[0])


def test_readout_rolling_windows_run_on_across_a_resumed_generation(tmp_path):
    """A resumed chain generation starts its rolling windows from the earlier generations'
    games (bounded by the largest window); its whole-run section stays its own."""
    first, second = tmp_path / 'run-t1', tmp_path / 'run-t1-r1'
    for run in (first, second):
        write_run(run)
        write_record_inputs(run)
        _set_knob(run, 'readout_rolling_games', [30, 1000])
    _many_control_games(first, 150)
    _many_control_games(second, 20, start_t=20_000)
    alone = readout.build(second, 1200)['training_games']
    assert alone['rolling_windows']['1000']['all']['games'] == 24
    assert 'rolling_seed_runs' not in alone
    reader = readout.Readout(second, 1200, seed=[first])
    games = reader.update().record()['training_games']
    assert games['rolling_seed_runs'] == ['run-t1']
    assert games['run'] == alone['run']  # this generation's own
    assert games['rolling_windows']['1000']['all']['games'] == 154 + 24
    first_a0 = readout.build(first, 1200)['training_games']['run']['A0']['games']
    assert games['rolling_windows']['1000']['A0']['games'] == (
        first_a0 + alone['run']['A0']['games'])
    assert games['rolling']['all']['games'] == 30
    assert games['arms']['explore']['rolling_windows']['1000']['all']['games'] == 2
    bounded = readout.Readout(second, 1200, rolling=[30, 100], seed=[first]).update()
    assert len(bounded.control.rolling) == 100
    # A seeded generation with no game closed yet already shows the windows.
    empty = tmp_path / 'run-t1-r2'
    write_run(empty)
    games = readout.Readout(empty, 1200, rolling=[100], seed=[first, second]).update(
        ).record()['training_games']
    assert games['rolling']['all']['games'] == 100 and games['run']['all']['games'] == 0


def test_readout_reports_hp_score_and_ppo_update_per_arm(tmp_path):
    """RL5-METHODS R: per exploration arm the assemblers' per-encounter HP counters
    (`<arm>+save` apart) and the learner's per-arm clip fraction and approx KL."""
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    r = readout.build(run, 1200)
    assert r['hp_score_arms'] == {} and r['learning']['run_mean']['policy_by_arm'] is None
    text = readout.render(r)
    assert 'PPO update per arm' not in text and '  arm control:' not in text
    zero = {'battles': 0, 'deaths': 0, 'hp_change': 0}

    def table(normal, boss):
        return {'normal': normal, 'elite': zero, 'boss': boss, 'unknown': zero}
    hot = table({'battles': 10, 'deaths': 1, 'hp_change': -100}, zero)
    control = table({'battles': 4, 'deaths': 0, 'hp_change': -20},
                    {'battles': 2, 'deaths': 1, 'hp_change': -90})
    saved = table(zero, {'battles': 1, 'deaths': 1, 'hp_change': -60})
    statuses = [({'control': control, 'hot': hot}, 0), ({'control': control,
                                                          'control+save': saved}, 1)]
    for by_arm, index in statuses:
        by_encounter = {kind: {key: sum(t[kind][key] for t in by_arm.values())
                               for key in zero} for kind in control}
        (run / f'service-status-{index}.jsonl').write_text(jsonl_text([
            {'t': 2300, 'service': {'rows': 1}, 'assembler': {'hp_score': {
                'by_encounter': by_encounter, 'by_arm': by_arm}}}]))
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    for event in events:
        if event.get('kind') == 'progress':  # 4 rows of control (1 clipped), 2 of hot
            event['policy_by_arm'] = {'control': [4, 0.004, 1, 0], 'hot': [2, 0.01, 2, 1],
                                      'unattributed': [3, 0.0, 0, 0]}
            # loss.explore_ratio_floor c = .3: 1 of hot's 2 rows floored (A = +.8, r = .05)
            event['explore_floor_by_arm'] = {'control': [4, 0, 0, 0.0, 0.0, 0.0],
                                             'hot': [2, 1, 1, 0.8, 0.24, 0.04]}
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    r = readout.build(run, 1200)
    arms = r['hp_score_arms']
    assert sorted(arms) == ['control', 'control+save', 'hot']
    assert arms['control']['normal'] == {'combats': 8, 'deaths': 0, 'death_rate': 0.0,
                                         'mean_net_hp_change': -5.0}
    assert arms['control']['boss'] == {'combats': 4, 'deaths': 2, 'death_rate': 0.5,
                                       'mean_net_hp_change': -45.0}
    assert arms['hot']['normal']['death_rate'] == 0.1
    assert arms['hot']['elite']['death_rate'] is None
    assert arms['control+save']['boss']['mean_net_hp_change'] == -60.0
    assert r['hp_score']['boss']['combats'] == 5  # all arms together, as before
    attempts = r['learning']['run_mean']['attempts']
    ppo = r['learning']['run_mean']['policy_by_arm']
    assert ppo['control'] == {'rows': 4 * attempts, 'clip_fraction': 0.25,
                              'approx_kl': pytest.approx(0.001), 'ratio_nonfinite': 0}
    assert ppo['hot'] == {'rows': 2 * attempts, 'clip_fraction': 1.0,
                          'approx_kl': pytest.approx(0.01), 'ratio_nonfinite': attempts}
    assert r['learning']['latest']['policy_by_arm']['hot']['clip_fraction'] == 1.0
    floor = r['learning']['run_mean']['explore_floor_by_arm']
    assert floor['control'] == {'rows': 4 * attempts, 'floored_per_1000': 0.0,
                                'floored_positive_share': None,
                                'floored_mean_abs_advantage': None,
                                'floor_weight_sum': 0.0, 'ratio_weight_sum': 0.0}
    assert floor['hot']['floored_per_1000'] == 500.0
    assert floor['hot']['floored_positive_share'] == 1.0
    assert floor['hot']['floored_mean_abs_advantage'] == pytest.approx(0.8)
    assert floor['hot']['floor_weight_sum'] == pytest.approx(0.24 * attempts)
    text = readout.render(r)
    assert ('  ratio floor arm hot: 500.0 floored per 1,000 rows, A>0 1.00, mean |A| '
            '0.800, weight c|A| ') in text
    assert 'PPO update per arm (rows, clip, approx KL): control ' in text
    assert '/ 0.250 / 0.0010, hot ' in text
    assert 'unattributed' not in text.split('PPO update per arm')[1].splitlines()[0]
    lost = r['learning']['latest']['policy_by_arm']['unattributed']['rows']
    assert lost % 3 == 0 and f'  WARNING (latest): {lost:,} PPO rows unattributed (a source ' \
        'without an exploration table), left out of the per-arm line' in text
    assert '  arm control+save: normal 0 / 0 / -, elite 0 / 0 / -, boss 1 / 1 / -60.0' in text
    events[-5]['policy_by_arm'] = {'hot': [2, 0.01]}
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    with pytest.raises(ValueError, match='2 fields, expected 4'):
        readout.build(run, 1200)


def test_readout_reports_the_learning_settings_diagnostics(tmp_path):
    """RL5-METHODS R: clip bind rate and pre-clip norm, value-target entropy and outcome
    weight, value calibration, policy entropy by decision and act, row age (versions,
    updates, model seconds) and the game-target intake fields (#564)."""
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    r = readout.build(run, 1200)
    run_mean = r['learning']['run_mean']
    assert run_mean['gradient_clip'] is None and run_mean['value_calibration'] is None
    assert run_mean['policy_entropy'] is None and run_mean['row_age']['mu_age_seconds'] is None
    assert r['value_target_intake'] == {}
    assert 'settings run mean' not in readout.render(r)
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    progress = [e for e in events if e.get('kind') == 'progress' and e.get('stepped')]
    for n, event in enumerate(progress):
        norm = 2.0 if n % 4 == 0 else 0.5  # a quarter of the steps above max_grad_norm 1
        event.update(gradient_norm=norm, gradient_clipped=norm > 1.0,
                     value_calibration=[[2, 0.1, 0.0]] + [[0, 0.0, 0.0]] * 8 + [[1, 0.95, 1.0]],
                     policy_entropy={'control|act1|combat': [3, 1.5, 0.75],
                                     'hot|act2|rest': [1, 0.2, 0.1]},
                     first_use_version_lag=[1, 1, 2, 9], first_use_pre_update_SGD_lag=[0, 3],
                     first_use_mu_age_seconds={'n': 2, 'missing': 1, 'sum': 70.0,
                                               'histogram': [0, 0, 0, 1, 0, 0, 1] + [0] * 12})
        if 'advantage_raw' in event:
            event['advantage_raw']['variance'] = 0.04
            event['value_target'] = {'rows': 10, 'outcome_weight_mean': 0.3,
                                     'noncombat_rows': 4, 'noncombat_outcome_weight_mean': 0.5,
                                     'target_entropy_mean': 2.0}
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    status = [json.loads(line) for line in
              (run / 'learner-status.jsonl').read_text().splitlines()]
    status[-1]['fast_chain']['intake'] = {
        'value_target': 'game', 'held_rows': 500, 'held_instances': 3, 'spill_bytes': 4096,
        'spill_files': 2, 'spill_peak_bytes': 8192, 'game_target_stop_dropped_rows': 7,
        'game_target_terminal_end_rows': 90, 'closed_terminal': 4}
    status[-1]['fast_chain']['learner']['game_end_lt128_selected_rows'] = 11
    (run / 'learner-status.jsonl').write_text(jsonl_text(status))
    r = readout.build(run, 1200)
    x = r['learning']['run_mean']
    clip = x['gradient_clip']
    assert clip['steps'] == len(progress) and clip['bound'] == len(range(0, len(progress), 4))
    assert clip['bind_rate'] == pytest.approx(clip['bound'] / clip['steps'])
    assert clip['pre_clip_norm_mean'] == pytest.approx(
        (2.0 * clip['bound'] + 0.5 * (clip['steps'] - clip['bound'])) / clip['steps'])
    assert clip['pre_clip_norm_p95_at_most'] == pytest.approx(2 ** (1 / 8) * 2.0)
    assert x['value_target']['target_entropy_mean'] == 2.0
    assert x['value_target']['noncombat_outcome_weight_mean'] == 0.5
    assert x['advantage_raw']['variance'] == pytest.approx(0.04)
    calibration = x['value_calibration']
    assert len(calibration) == 10 and calibration[0]['rows'] == 2 * len(progress)
    assert calibration[0]['mean_predicted'] == pytest.approx(0.05)
    assert calibration[0]['mean_realised'] == 0.0 and calibration[5]['rows'] == 0
    assert calibration[9] == {'bin': [0.9, 1.0], 'rows': len(progress),
                              'mean_predicted': pytest.approx(0.95), 'mean_realised': 1.0}
    entropy = x['policy_entropy']
    assert entropy['by_decision']['combat']['entropy_mean'] == pytest.approx(0.5)
    assert entropy['by_act']['act2']['normalized_entropy_mean'] == pytest.approx(0.1)
    assert entropy['all']['entropy_mean'] == pytest.approx(1.7 / 4)
    age = x['row_age']
    assert age['version_lag'] == {'n': 4 * len(progress), 'mean': 3.25, 'p95': 9}
    assert age['pre_update_SGD_lag']['mean'] == 1.5
    seconds = age['mu_age_seconds']
    assert seconds['n'] == 2 * len(progress) and seconds['missing'] == len(progress)
    assert seconds['mean'] == 35.0 and seconds['p95_at_most'] == 60
    latest = r['learning']['latest']
    assert latest['row_age']['version_lag']['p95'] == 9  # kept as counts in the window
    assert latest['gradient_clip']['steps'] < clip['steps']
    assert r['value_target_intake'] == {
        'intake': {'game_target_stop_dropped_rows': 7, 'game_target_terminal_end_rows': 90,
                   'held_instances': 3, 'held_rows': 500, 'spill_bytes': 4096,
                   'spill_files': 2, 'spill_peak_bytes': 8192},
        'learner': {'game_end_lt128_selected_rows': 11}}
    text = readout.render(r)
    assert '  settings run mean: grad clip bound 25.' in text
    assert ('value target entropy 2.000 nats (mean of dataset means), outcome weight 0.300 '
            '(noncombat 0.500)') in text
    assert ('row age 3.25 versions (p95 9), 1.50 updates (p95 3), behaviour-model age since '
            'publication (upper bound on row age) 35 s (p95 <= 60 s)') in text
    assert ('  value calibration (terminal training rows, in-sample, row visits incl. KL-stopped '
            'attempts, all arms; predicted -> realised, visits): 0.05 -> 0.00') in text
    assert ('  behaviour-model entropy, T/mix removed (nats / of ln N) by decision: combat '
            '0.50/0.25, rest 0.20/0.10') in text
    assert 'game value targets: held 500 rows, spill 4,096 bytes in 2 files (peak 8,192), ' \
        "dropped rows {'stop': 7}" in text
    progress[3]['value_calibration'] = [[1, 0.5]]
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    with pytest.raises(ValueError, match='value_calibration bin 0: 2 fields, expected 3'):
        readout.build(run, 1200)


def test_readout_value_heads_per_cell_and_cross_cell_gaps(tmp_path):
    """Value heads per exploration cell: pooled per cell (rows, predicted -> realised,
    EV), the cross-cell table and its two gaps; nothing printed without the fields."""
    run = tmp_path / 'run-t1'
    write_run(run)
    assert 'value cell' not in readout.render(readout.build(run, 1200))
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    progress = [e for e in events if e.get('kind') == 'progress' and e.get('stepped')]
    empty = [0.0] * 6
    bins = [[0, 0.0, 0.0]] * 9 + [[1, 0.95, 1.0]]
    for n, event in enumerate(progress):
        # td: 2 rows, targets 0.2 and 0.4, predictions 0.25 and 0.45 (error +0.05 each)
        event['value_by_cell'] = {
            'control': {'td': [2, 0.6, 0.2, 0.1, 0.005, 0.1], 'terminal': empty,
                        'hp': empty, 'calibration': bins},
            'hot': {'td': [1, 0.3, 0.09, -0.1, 0.01, 0.1], 'terminal': empty, 'hp': empty,
                    'calibration': [[0, 0.0, 0.0]] * 10}}
        if n % 2 == 0:  # diagnostics steps only
            event['value_cross_cell'] = {
                'configs': {'control': [0.0] * 4, 'hot': [0.9, 1.0, 1.1, 1.0]},
                'rows': {'control': 2, 'hot': 1},
                'expected_reward_sum': {'control': {'control': 0.8, 'hot': 0.6},
                                        'hot': {'control': 0.5, 'hot': 0.3}}}
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    r = readout.build(run, 1200)
    x = r['learning']['run_mean']
    control = x['value_by_cell']['control']
    assert control['td']['rows'] == 2 * len(progress)
    assert control['td']['mean_prediction'] == pytest.approx(0.35)
    assert control['td']['mean_target'] == pytest.approx(0.3)
    assert control['td']['explained_variance'] == pytest.approx(1.0)
    assert control['terminal']['rows'] == 0
    assert control['calibration'] == [{'bin': [0.9, 1.0], 'rows': len(progress),
                                       'mean_predicted': pytest.approx(0.95),
                                       'mean_realised': 1.0}]
    cross = x['value_cross_cell']
    assert cross['control'] == 'control'
    assert cross['mean_expected_reward']['control'] == {'control': pytest.approx(0.4),
                                                        'hot': pytest.approx(0.3)}
    hot = cross['cell_minus_control']['hot']
    assert hot['config'] == [0.9, 1.0, 1.1, 1.0] and hot['gap'] == pytest.approx(-0.4 / 3)
    assert cross['control_minus_own'] == {'hot': pytest.approx(0.2)}
    text = readout.render(r)
    assert re.search(r'  value cell control: vs lambda-return [\d,]+ rows 0\.350 -> 0\.300 '
                     r'\(\+0\.050\) EV 1\.000; vs outcome -; HP -', text)
    assert ('  V at queried cell (latest; rows by own cell, columns control / hot): '
            'control (') in text
    assert ('  V gap run mean: cell - control, all rows: hot [0.90 1.00 1.10 1.00] -0.1333; '
            'control - own: hot +0.2000') in text


def test_readout_cross_cell_means_are_per_pair_when_a_cell_is_rare(tmp_path):
    """A dataset queries only the cells it has: a cell present in some datasets only is
    averaged over the rows that queried it, and the gaps over the events with both cells
    (true V 0.5 everywhere: every mean 0.5, every gap 0, no crash)."""
    run = tmp_path / 'run-t1'
    write_run(run)
    events = [json.loads(line) for line in
              (run / 'learner-events.jsonl').read_text().splitlines()]
    progress = [e for e in events if e.get('kind') == 'progress' and e.get('stepped')]
    zero, hot, rare = [0.0] * 4, [0.5, 0.0, 0.5, 0.0], [1.0, 1.0, 1.0, 1.0]
    progress[0]['value_cross_cell'] = {
        'configs': {'control': zero, 'hot': hot}, 'rows': {'control': 2, 'hot': 2},
        'expected_reward_sum': {'control': {'control': 1.0, 'hot': 1.0},
                                'hot': {'control': 1.0, 'hot': 1.0}}}
    progress[1]['value_cross_cell'] = {
        'configs': {'control': zero, 'hot': hot, 'rare': rare},
        'rows': {'control': 2, 'hot': 2, 'rare': 2},
        'expected_reward_sum': {own: {'control': 1.0, 'hot': 1.0, 'rare': 1.0}
                                for own in ('control', 'hot', 'rare')}}
    progress[2]['value_cross_cell'] = {  # an own cell without the control cell queried
        'configs': {'hot': hot, 'rare': rare}, 'rows': {'rare': 2},
        'expected_reward_sum': {'rare': {'hot': 1.0, 'rare': 1.0}}}
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    r = readout.build(run, 1e9)
    for window in ('latest', 'run_mean'):
        cross = r['learning'][window]['value_cross_cell']
        for own, means in cross['mean_expected_reward'].items():
            assert means == {q: pytest.approx(0.5) for q in means}, own
        assert set(cross['mean_expected_reward']['control']) == {'control', 'hot', 'rare'}
        assert {c: g['gap'] for c, g in cross['cell_minus_control'].items()} == {
            'hot': pytest.approx(0), 'rare': pytest.approx(0)}
        assert cross['cell_minus_control']['rare']['rows'] == 6
        assert cross['control_minus_own'] == {'hot': pytest.approx(0),
                                              'rare': pytest.approx(0)}
    assert 'columns control / hot / rare' in readout.render(r)


def test_readout_refuses_to_guess_missing_aux(tmp_path):
    run = tmp_path / 'run-t1'
    write_run(run)
    events = [json.loads(line) for line in (run / 'learner-events.jsonl').read_text().splitlines()]
    for event in events[5:]:
        event.pop('hp_rows', None)
    (run / 'learner-events.jsonl').write_text(jsonl_text(events))
    result = readout.build(run, 1200)
    assert result['training']['rows_h'] is None and result['training']['aux_missing']
    assert result['verdict'] is None
    assert 'aux fields missing' in readout.render(result)


def test_verdict_strict_for_three_cards_and_ready():
    three = {'cards': 3, 'target_rows_h': 30_000_000, 'ready_rows_h': 35_000_000}
    assert readout.verdict(30_000_000, three) == 'below target'
    assert readout.verdict(30_000_001, three) == 'meets target'
    assert readout.verdict(35_000_000, three) == 'ready'
    assert readout.verdict(14_000_000, {'cards': 1, 'target_rows_h': 14_000_000}) == \
        'meets target'


def test_readout_single_card_has_no_loss_table(tmp_path):
    run = tmp_path / 'run-t1'
    plan = write_run(run, cards=1)
    assert plan['placement']['cards'] == 1
    result = readout.build(run, 1200)
    assert result['loss_table'] is None
    assert result['target']['target_rows_h'] == 14_000_000
    assert 'perfect_packing_rows_h' not in plan['target']  # shared card: not an upper bound


def test_readout_alarms_on_recompiles_after_warmup_and_sums_gc():
    events = [{'kind': 'sgd_process_started', 'compile': {'warmup': ['a.pt', 'b.pt']}},
              {'kind': 'progress', 'stepped': True, 't': 10.0,
               'rows_forward': {'dynamo_unique_graphs': 6}, 'step': {'gc_seconds': 0.5}},
              {'kind': 'progress', 'stepped': True, 't': 70.0,
               'rows_forward': {'dynamo_unique_graphs': 6}, 'step': {'gc_seconds': 0.25}}]
    calm = readout.compile_edge(events)
    assert calm['warmup_dumps'] == 2 and calm['graphs_after_warmup'] == 6
    assert calm['alarm'] is None and calm['gc_seconds'] == 0.75
    events.append({'kind': 'progress', 'stepped': True, 't': 130.0,
                   'rows_forward': {'dynamo_unique_graphs': 7}})
    assert 'rose 6 -> 7' in readout.compile_edge(events)['alarm']
    assert readout.compile_edge([])['gc_seconds'] is None


def test_learner_config_matches_the_frozen_recipe_except_allowed_levers():
    knobs = run_profile.values(run_profile.load_profile(PROFILE))
    run = {'run_name': 'r', 'peer_dir': '/p', 'start_package': '/s', 'wall_seconds': 60,
           'device': 'cuda', 'generation': 'g', 'warmup_artifact_id': 'w',
           'rendezvous_path': '/r', 'ranks': 1, 'resume_checkpoint': None}
    built = learner_config.build(gate_base(), knobs, run)
    assert 'archive' not in json.dumps(built['peer']) and built['max_versions'] == 900000
    assert learner_config.recipe_drift(built, FROZEN) == []
    assert learner_config.recipe_drift({**built, 'max_versions': 100000}, FROZEN) == [
        'max_versions: frozen 900000, effective 100000']
    resumed = learner_config.build(gate_base(), knobs, {**run, 'resume_checkpoint': 'cp-1'})
    assert resumed['resume_checkpoint'] == 'cp-1'


def test_hp_score_coefficient_comes_from_the_gate_and_needs_segment_format_4():
    assert knobs()['segment_format'] == 'stpd/rl-fast-segment-3'  # default: format 3, c_hp 0
    plan = plan_for(cards=3, wall_seconds=2400, segment_format='stpd/rl-fast-segment-4')
    facts = {**good_facts(plan), 'gate_learner_base': with_hp(gate_base(), 0.003),
             'frozen_recipe': with_hp(FROZEN, 0.003)}
    # scope combat_ticket: no source sends single-combat tickets, so no row gets the term
    results = by_name(preflight.checks(plan, facts))
    assert [r.name for r in results.values() if not r.ok] == ['hp_score']
    assert 'scope combat_ticket adds nothing' in results['hp_score'].detail
    # the "all_combats" experiment arm: the same path, gate and frozen recipe agreeing
    arm = {**facts, 'gate_learner_base': with_hp(gate_base(), 0.003, 'all_combats'),
           'frozen_recipe': with_hp(FROZEN, 0.003, 'all_combats')}
    results = preflight.checks(plan, arm)
    assert all(r.ok for r in results), preflight.report(results)
    assert by_name(results)['hp_score'].detail == 'c_hp 0.003, scope all_combats, ' \
        'segment format stpd/rl-fast-segment-4'
    # build passes the gate's c_hp through; A9 compares it with the frozen value
    run = {'run_name': 'r', 'peer_dir': '/p', 'start_package': '/s', 'wall_seconds': 60,
           'device': 'cuda', 'generation': 'g', 'warmup_artifact_id': 'w',
           'rendezvous_path': '/r', 'ranks': 1, 'resume_checkpoint': None}
    built = learner_config.build(with_hp(gate_base(), 0.003, 'all_combats'), plan['knobs'], run)
    assert built['loss']['hp_advantage_coef'] == 0.003
    assert built['loss']['hp_advantage_scope'] == 'all_combats'
    assert learner_config.recipe_drift(built, FROZEN) == [
        'loss.hp_advantage_coef: frozen 0.0, effective 0.003',
        "loss.hp_advantage_scope: frozen 'combat_ticket', effective 'all_combats'"]
    # build alone never invents c_hp: a gate without it is `<missing>` drift
    old = learner_config.build(gate_without_hp(), plan['knobs'], run)
    assert learner_config.recipe_drift(old, FROZEN) == [
        "loss.hp_advantage_coef: frozen 0.0, effective '<missing>'",
        "loss.hp_advantage_scope: frozen 'combat_ticket', effective '<missing>'"]


def test_hp_score_refuses_a_coefficient_no_row_would_receive():
    """G: c_hp > 0 with scope combat_ticket adds nothing (no source sends single-combat
    tickets), and every c_hp > 0 needs format 4; c_hp 0 (today's default) passes as before."""
    def hp(fmt, coef, scope):
        plan = plan_for(cards=3, wall_seconds=2400, segment_format=fmt)
        facts = {**good_facts(plan), 'gate_learner_base': with_hp(gate_base(), coef, scope),
                 'frozen_recipe': with_hp(FROZEN, coef, scope)}
        return preflight.check_hp_score(plan, facts)

    three, four = 'stpd/rl-fast-segment-3', 'stpd/rl-fast-segment-4'
    assert not hp(three, 0.003, 'all_combats').ok  # all_combats still needs format 4
    assert 'needs segment_format' in hp(three, 0.003, 'all_combats').detail
    assert not hp(three, 0.003, 'combat_ticket').ok
    refused = hp(four, 0.003, 'combat_ticket')
    assert not refused.ok and 'sends no single-combat tickets' in refused.detail
    assert hp(four, 0.003, 'all_combats').ok
    for fmt in (three, four):  # c_hp 0: the scope does not matter, as today
        assert hp(fmt, 0.0, 'combat_ticket').ok and hp(fmt, 0.0, 'all_combats').ok
    # the fact the refusal rests on: the fast env's episode_open names no ticket, so the
    # assembler ends every game as {"end": "game"}; a ticket source must lift the refusal
    kernel = (FASTCHAIN.parents[2] / 'components/policy-runtime/src/fast-env/kernel.ts')
    opened = kernel.read_text().split('type: "episode_open"', 1)[1].split('});', 1)[0]
    assert 'ticket' not in opened


def test_a_trained_start_without_fitted_heads_needs_the_site_to_say_so():
    """G / REVIEW-550 O1: a trained start with warmup_file = "" starts its RL4 heads from the
    constructor init; refused unless site trained_start_without_warmup = true. A random-init
    start and a resume (heads from the CP) pass as before."""
    plan = plan_for(cards=3, wall_seconds=2400)
    none = {**good_facts(plan), 'warmup_artifact': {'id': None, 'present': False, 'none': True}}
    refused = preflight.check_warmup_artifact(plan, none)
    assert not refused.ok and 'trained_start_without_warmup' in refused.detail
    assert preflight.check_warmup_artifact({**plan, 'resume_checkpoint': 'cp-1'}, none).ok
    random_init = {**none, 'start_model': {'package_sha256': 'e' * 64, 'training_identity': {
        'schema': preflight.RANDOM_START, 'seed': 5}}}
    assert preflight.check_warmup_artifact(plan, random_init).ok
    meant = copy.deepcopy(plan)
    meant['site']['trained_start_without_warmup'] = True
    passed = preflight.check_warmup_artifact(meant, none)
    assert passed.ok and passed.detail.endswith('site trained_start_without_warmup = true')
    both = preflight.check_warmup_artifact(meant, good_facts(plan))  # opt-out + a warm-up
    assert not both.ok and 'set one of them' in both.detail
    assert preflight.check_warmup_artifact({**meant, 'resume_checkpoint': 'cp-1'},
                                           good_facts(plan)).ok  # never refuses a resume
    # fitted heads: compared with the start package on a fresh start
    other = {**good_facts(plan), 'warmup_artifact': {'id': 'f' * 64, 'present': True,
                                                     'package_sha256': 'd' * 64}}
    mismatch = preflight.check_warmup_artifact(plan, other)
    assert not mismatch.ok and 'd' * 64 in mismatch.detail and 'e' * 64 in mismatch.detail
    assert preflight.check_warmup_artifact({**plan, 'resume_checkpoint': 'cp-1'}, other).ok


def test_site_takes_trained_start_without_warmup_as_an_optional_bool(tmp_path):
    assert 'trained_start_without_warmup' not in run_profile.load_site(SITE)  # default: off
    site = tmp_path / 'site.toml'
    text = SITE.read_text().replace('\n[site]\n', '\n[site]\ntrained_start_without_warmup = @\n')
    site.write_text(text.replace('@', 'true'))
    assert run_profile.load_site(site)['trained_start_without_warmup'] is True
    site.write_text(text.replace('@', '"yes"'))
    with pytest.raises(run_profile.ProfileError,
                       match='trained_start_without_warmup: expected bool'):
        run_profile.load_site(site)


def test_a_gate_from_before_the_hp_score_takes_both_keys_from_the_frozen_config():
    """F: the shared gate predates #538 and must stay so while old-code chains run (their
    LossConfig refuses unknown keys); the run's own frozen config supplies the missing
    loss keys, reported, and A9 still compares every key the gate has."""
    filled_base, filled = learner_config.gate_recipe(gate_without_hp(), with_hp(FROZEN, 0.003))
    assert filled == {'hp_advantage_coef': 0.003, 'hp_advantage_scope': 'combat_ticket'}
    assert filled_base['loss'] == with_hp(gate_base(), 0.003)['loss']
    assert 'hp_advantage_coef' not in gate_without_hp()['loss']  # the input is not changed
    same, none = learner_config.gate_recipe(with_hp(gate_base(), 0.5), FROZEN)
    assert none == {} and same['loss']['hp_advantage_coef'] == 0.5  # the gate's value wins
    plan = plan_for(cards=3, wall_seconds=2400)
    facts = {**good_facts(plan), 'gate_learner_base': gate_without_hp()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert results['frozen_recipe'].detail.endswith(
        'not in the gate, from the frozen config: loss.hp_advantage_coef, '
        'loss.hp_advantage_scope')
    assert results['hp_score'].detail == ('c_hp 0.0, scope combat_ticket, segment format '
                                          'stpd/rl-fast-segment-3 (from the frozen config; '
                                          'not in the gate)')
    # the c_hp experiment: only the source rl5.json changes, the shared gate does not
    four = plan_for(cards=3, wall_seconds=2400, segment_format='stpd/rl-fast-segment-4')
    arm = {**good_facts(four), 'gate_learner_base': gate_without_hp(),
           'frozen_recipe': with_hp(FROZEN, 0.003, 'all_combats')}
    results = by_name(preflight.checks(four, arm))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert results['hp_score'].detail.startswith('c_hp 0.003, scope all_combats')
    # a gate made after #538 (or a patched copy) reports nothing filled
    assert 'not in the gate' not in by_name(preflight.checks(plan, good_facts(plan)))[
        'frozen_recipe'].detail


def test_a_partly_filled_gate_keeps_its_own_loss_keys_for_a9():
    """#551 review S1: filling one key never replaces the loss keys the gate has; its
    stale c_hp is still compared with the frozen value (a gate_recipe that merged the
    whole frozen loss block over the gate would compare frozen with frozen)."""
    gate = gate_without_hp('hp_advantage_scope', config=with_hp(gate_base(), 0.003))
    filled_base, filled = learner_config.gate_recipe(gate, FROZEN)
    assert filled == {'hp_advantage_scope': 'combat_ticket'}
    assert filled_base['loss']['hp_advantage_coef'] == 0.003  # the gate's, not frozen 0.0
    plan = plan_for(cards=3, wall_seconds=2400)
    results = by_name(preflight.checks(plan, {**good_facts(plan), 'gate_learner_base': gate}))
    assert not results['frozen_recipe'].ok
    assert results['frozen_recipe'].detail == (
        'drift from the frozen parameters: loss.hp_advantage_coef: frozen 0.0, effective 0.003')


def test_a_gate_loss_key_the_frozen_config_lacks_is_refused_before_the_queue():
    """#551 review S2: A9 walks the frozen keys only; a misspelt key in a patched gate copy
    would pass (its correct name filled from the frozen config) and stop the learner's
    LossConfig after the GPU queue. Preflight names it."""
    gate = gate_without_hp('hp_advantage_coef')
    gate['loss']['hp_advantage_coeff'] = 0.003
    plan = plan_for(cards=3, wall_seconds=2400)
    results = by_name(preflight.checks(plan, {**good_facts(plan), 'gate_learner_base': gate}))
    assert not results['frozen_recipe'].ok
    assert results['frozen_recipe'].detail.startswith(
        'gate learner-base.json has loss keys the frozen config lacks: hp_advantage_coeff')


def test_learner_events_keep_the_fields_built_on_the_telemetry_thread():
    """V6 smoke attempt 2: the readout's row_age (and policy_by_arm) stayed empty because
    roles.py wrote each event without the learner's `_build` fields."""
    import ast
    tree = ast.parse((FASTCHAIN / 'roles.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'event_capture')
    space = {'json': json, 'time': time}
    exec(compile(ast.Module([node], []), 'roles.py', 'exec'), space)
    lines, seen = [], []

    def original(kind, _build=None, **fields):  # the learner's _event: build runs later
        seen.append((kind, fields, _build() if _build else None))
    capture = space['event_capture'](original, lines.append)
    capture('heartbeat', updates=3)
    capture('progress', _build=lambda: {'first_use_version_lag': [0, 1]}, update=4)
    first, second = (json.loads(line) for line in lines)
    assert first['kind'] == 'heartbeat' and first['updates'] == 3
    assert second['first_use_version_lag'] == [0, 1] and second['update'] == 4
    assert seen[1] == ('progress', {'update': 4}, {'first_use_version_lag': [0, 1]})


def test_roles_writes_the_learner_config_and_gc_keys_preflight_checked():
    """#551 review S4: roles.py (a job script, not importable here) takes its learner.json
    from `learner_base`, the one function preflight checks, and its GC keys from
    `sgd_gc_dataplane`; the configured threshold reaches the SGD child's init."""
    from stpd.rl.sgd_process import sgd_options

    plan = plan_for(cards=3, wall_seconds=2400, segment_format='stpd/rl-fast-segment-4')
    run = {'run_name': 'r', 'peer_dir': '/p', 'start_package': '/s', 'wall_seconds': 60,
           'device': 'cuda', 'generation': 'g', 'warmup_artifact_id': 'w',
           'rendezvous_path': '/r', 'ranks': 1, 'resume_checkpoint': None}
    frozen = with_hp(FROZEN, 0.003, 'all_combats')
    run['start_model_sha256'] = 'a' * 64  # A1 start_fields pass through to build
    written, filled = learner_config.learner_base(gate_without_hp(), frozen, plan['knobs'], run)
    assert written['loss']['hp_advantage_coef'] == 0.003 and set(filled) == {
        'hp_advantage_coef', 'hp_advantage_scope'}
    assert (written['start_package'], written['start_model_sha256']) == ('/s', 'a' * 64)
    assert learner_config.recipe_drift(written, frozen) == []
    results = by_name(preflight.checks(plan, {**good_facts(plan), 'frozen_recipe': frozen,
                                              'gate_learner_base': gate_without_hp()}))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert results['hp_score'].detail.startswith('c_hp 0.003')
    gc_keys = learner_config.sgd_gc_dataplane(plan['knobs'])
    assert gc_keys == {'sgd_gc_freeze': True, 'sgd_gc_refreeze_objects': 40_000}
    assert sgd_options({'sgd_process': True, **gc_keys}).stage_init()[
        'gc_refreeze_objects'] == 40_000
    assert learner_config.sgd_gc_dataplane(knobs(sgd_gc_freeze=False,
                                                 sgd_gc_refreeze_objects=200_000)) == {}
    assert learner_config.sgd_gc_dataplane(knobs(sgd_gc_refreeze_objects=200_000)) == {
        'sgd_gc_freeze': True}
    roles = (FASTCHAIN / 'roles.py').read_text()
    assert 'base, filled = learner_config.learner_base(' in roles
    assert 'dataplane.update(learner_config.sgd_gc_dataplane(K))' in roles
    assert 'gate_recipe' not in roles and 'learner_config.build(' not in roles
    assert 'dataplane["sgd_gc_' not in roles


def test_long_run_and_smoke_are_exclusive():
    with pytest.raises(SystemExit):
        plan_for(cards=2, smoke=True, long_run=True)


def test_learner_window_follows_the_learner_restore_rules():
    fresh = learner_config.window('c-x', 72000, 1e9, None, None)
    assert fresh['operating_budget'] == {'id': 'c-x', 'total_seconds': 72000,
                                         'consumed_seconds': 0}
    assert fresh['deadline_at'] == 1e9 and fresh['operating_budget_parent'] is None
    own = {'operating_budget': {'id': 'c-x', 'total_seconds': 72000, 'consumed_seconds': 9},
           'deadline_at': 1e9}
    assert learner_config.window('c-x', 72000, 1e9, 'cp1', own) == {
        'operating_budget': None, 'operating_budget_parent': None, 'deadline_at': None}
    other = {'operating_budget': {'id': 'old', 'total_seconds': 3600, 'consumed_seconds': 3600},
             'deadline_at': 5.0}
    parent = learner_config.window('c-x', 72000, 1e9, 'cp0', other)['operating_budget_parent']
    assert parent == {'checkpoint_artifact_id': 'cp0', 'operating_budget': other[
        'operating_budget'], 'deadline_at': 5.0}
    assert learner_config.window('c-x', 72000, 1e9, 'cp0', {'operating_budget': None,
                                 'deadline_at': None})['deadline_at'] == 1e9
    with pytest.raises(ValueError, match='no operating budget'):
        learner_config.window('c-x', 72000, 1e9, 'cp0', {'operating_budget': None,
                                                         'deadline_at': 5.0})
    assert learner_config.window('c-x', 604800, 1e9, None, None)['operating_budget']['total_seconds'] == 604800
    with pytest.raises(ValueError):
        learner_config.window('c-x', 604801, 1e9, None, None)


def harness_references(name):
    """Fast-chain files `name` loads from its own directory: relative JS imports (static
    and dynamic string literals), Python imports of a sibling module, `$H/<file>` in shell."""
    import re
    text = (FASTCHAIN / name).read_text()
    found = set()
    if name.endswith('.mjs'):
        for ref in re.findall(r'''(?:\bfrom|\bimport)\s*\(?\s*["'](\.{1,2}/[^"']+)["']''', text):
            found.add(os.path.normpath(ref))
    if name.endswith(('.py', '.sh')):
        for module in re.findall(r'^\s*(?:from|import)\s+(\w+)|\bimport\s+(\w+)', text, re.M):
            module = module[0] or module[1]
            if (FASTCHAIN / f'{module}.py').exists():
                found.add(f'{module}.py')
    if name.endswith('.sh'):
        found.update(re.findall(r'\$\{?(?:H|FC_HARNESS)\}?/([\w.-]+)', text))
    return found


def test_every_file_a_shipped_harness_script_loads_is_shipped():
    """V6 smoke: env_driver.mjs imported tickets.mjs, which launch.HARNESS did not copy, and
    all 100 drivers died at start. Walk every reference from the job scripts launch.py
    submits, transitively: each must be in the run's harness copy."""
    entries = {cmd[-1].rsplit('/', 1)[1] for cmd in launch.commands(plan_for(cards=2)).values()}
    assert entries <= {'gpu.sh', 'env.sh', 'prep.sh'} and {'gpu.sh', 'env.sh'} <= entries
    seen, todo, missing = set(), [*entries, 'prep.sh', *launch.HARNESS], []
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in launch.HARNESS:
            missing.append(name)
            continue
        todo.extend(harness_references(name))
    assert not missing, f'loaded by shipped harness scripts but not in launch.HARNESS: {missing}'
    assert {'tickets.mjs', 'elu_preload.mjs', 'gpu_job.sh', 'roles.py'} <= seen
    assert harness_references('env_driver.mjs') == {'tickets.mjs'}


def test_harness_references_finds_a_new_relative_import(tmp_path, monkeypatch):
    for name, text in {'a.mjs': 'import { x } from "./b.mjs";\nconst y = await import("./c.mjs");\n'
                                'import "node:fs";\n',
                       'p.py': 'import layout  # noqa\nimport json\n',
                       's.sh': 'source $H/gpu_job.sh\n$PY -u ${FC_HARNESS}/roles.py\n',
                       'layout.py': ''}.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(sys.modules[__name__], 'FASTCHAIN', tmp_path)
    assert harness_references('a.mjs') == {'b.mjs', 'c.mjs'}
    assert harness_references('p.py') == {'layout.py'}
    assert harness_references('s.sh') == {'gpu_job.sh', 'roles.py'}


def test_chain_generation_plan_and_resume_preflight():
    chain = {'id': 'c-t1', 'deadline_at': 10**10, 'total_seconds': 72000, 'generation': 1}
    plan = launch.build_plan('t1-r1', knobs(), run_profile.load_site(SITE), cards=2,
                             card_type='A100-40', layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[probe_row()], long_run=True,
                             resume_checkpoint='cp-0123456789', chain=chain)
    assert plan['wall_seconds'] == 72000 and plan['resume_checkpoint'] == 'cp-0123456789'
    env = launch.job_env(plan)
    assert 'FC_RESUME_CHECKPOINT=cp-0123456789' in env and 'FC_CHAIN_ID=c-t1' in env
    assert preflight.check_resume(plan, {'start_model': None}).ok  # a resume reads no package
    late = launch.build_plan('t1-r2', knobs(), run_profile.load_site(SITE), cards=2,
                             card_type='A100-40', layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[probe_row()], long_run=True,
                             chain={**chain, 'deadline_at': __import__('time').time() + 600})
    assert late['wall_seconds'] <= 600
    assert 'min_generation_seconds' in preflight.check_resume(late, good_facts(late)).detail
    # a fresh start (generation 1, no CP) loads the start package: missing = refused at login
    missing = preflight.check_resume(late, {**good_facts(late), 'start_model': None})
    assert not missing.ok and 'fresh start without a start package' in missing.detail
    with pytest.raises(SystemExit):
        launch.build_plan('t1', knobs(), run_profile.load_site(SITE), cards=2,
                          card_type='A100-40', layout_spec=None, env_cores=None, smoke=True,
                          probe_rows=[probe_row()], chain=chain)


def write_outcome(run, failure=None, report=True, disk=False, window_end='deadline',
                  stop=None, rc='auto'):
    run.mkdir(parents=True, exist_ok=True)
    if rc == 'auto':  # gpu.sh: 0 clean, 6 learner failure, none when the node died
        rc = None if not report else 6 if failure else 0
    if rc is not None:
        (run / 'gpu-rc').write_text(f'{rc}\n')
    if report:
        (run / 'learner-report.json').write_text(json.dumps(
            {'failure': failure, 'summary': None if failure else {'window_end': window_end}}))
    (run / 'STOP').write_text(stop or ('learner failure x' if failure else 'learner ended'))
    if disk:
        (run / 'disk-stop').write_text('DISK STOP /x free 9%')


def test_outcome_resumes_only_the_learner_fence_and_dead_jobs(tmp_path):
    fence = "BoundaryError: input_owner_fenced_restore_last_checkpoint ..."
    cases = [({}, 'normal'), ({'failure': fence}, 'resumable'),
             ({'failure': 'BoundaryError: unresolved_worlds_after_drain'}, 'failure'),
             # review D2: a "service failure" STOP alone would repeat (gpu preflight, MPS...)
             ({'failure': 'BoundaryError: unresolved_worlds_after_drain',
               'stop': 'service failure 2 exited'}, 'failure'),
             ({'report': False}, 'resumable'),
             ({'report': False, 'rc': 9, 'stop': 'service failure: gpu preflight'}, 'failure'),
             # review D1: the learner stopped cleanly on a service STOP, the job exits 5
             ({'stop': 'service failure handoff EOF', 'rc': 5}, 'failure'),
             ({'stop': 'service failure handoff EOF', 'rc': 0}, 'failure'),
             ({'rc': 5}, 'failure'), ({'window_end': None}, 'failure'),
             ({'disk': True}, 'disk_stop'), ({'failure': fence, 'disk': True}, 'disk_stop'),
             # V6 smoke attempt 2 / lead 11-17: a GPU job that ended without the learner's
             # report is resumed only for a node death (no gpu-rc), a signal exit
             # (129/130/143: Slurm kill, preemption) or rc 6 (the learner died alone)
             ({'report': False, 'rc': 143, 'stop': 'gpu job end'}, 'resumable'),
             ({'report': False, 'rc': 129}, 'resumable'), ({'report': False, 'rc': 130},
                                                              'resumable'),
             ({'report': False, 'rc': 6, 'stop': 'gpu job end'}, 'resumable'),
             ({'report': False, 'rc': None}, 'resumable'),
             # any other rc without a report is gpu.sh's own error: final
             ({'report': False, 'rc': 0, 'stop': 'gpu job end'}, 'failure'),
             ({'report': False, 'rc': 1}, 'failure'), ({'report': False, 'rc': 'x'}, 'failure'),
             # never our own stop, with or without the learner's report (#589 review S3)
             ({'report': False, 'rc': 143, 'stop': 'service stop: operator stop'}, 'stopped'),
             ({'rc': 0, 'window_end': None, 'stop': 'service stop: operator stop'}, 'stopped'),
             ({'rc': 143, 'window_end': None, 'stop': 'service stop: operator stop'}, 'stopped'),
             ({'failure': 'BoundaryError: x', 'stop': 'service stop: operator stop'}, 'failure'),
             # a real input fence before the final CP stays loud: rc 6, the learner's own
             # resume signal (the chain still refuses it after an operator stop, #597)
             ({'failure': fence, 'rc': 6, 'stop': 'service stop: operator stop'}, 'resumable'),
             # nor a STOP that says why (it would repeat)
             ({'report': False, 'rc': 3, 'stop': 'launcher gone before GPU start'}, 'failure'),
             ({'report': False, 'rc': 143, 'stop': 'learner failure x'}, 'failure')]
    for i, (kw, kind) in enumerate(cases):
        write_outcome(tmp_path / str(i), **kw)
        assert supervise.outcome(tmp_path / str(i))['kind'] == kind, kw


def test_a_killed_gpu_job_resumes_and_an_operator_stop_does_not(tmp_path):
    killed = {'report': False, 'rc': 143, 'stop': 'gpu job end'}
    chain, cluster = chain_for(tmp_path / 'kill', [killed, {}])
    assert chain.run() == 0 and len(cluster.argvs) == 2
    assert chain.state['generations'][0]['outcome']['kind'] == 'resumable'
    # the operator's stop ended the generation (scancel after the grace): never resumed
    stopped = {'report': False, 'rc': 143, 'stop': 'service stop: operator stop (supervise.py '
               'stop)'}
    chain, cluster = chain_for(tmp_path / 'stop', [stopped, {}])
    assert chain.run() == 1 and len(cluster.argvs) == 1
    assert 'ended stopped' in chain.state['final']['cause']
    # the common ending now (prep hosts wait for the learner): a clean report, no window end
    reported = {'rc': 0, 'window_end': None, 'stop': 'service stop: operator stop'}
    chain, cluster = chain_for(tmp_path / 'reported', [reported, {}])
    assert chain.run() == 1 and len(cluster.argvs) == 1
    assert 'ended stopped' in chain.state['final']['cause']


def run_gpu_exit_block(root, tail, signal_after=None):
    """gpu.sh's exit-code block with `tail` after it; gpu-rc as written."""
    text = (FASTCHAIN / 'gpu.sh').read_text()
    block = text[text.index('# --- exit code:'):text.index('# --- end exit code ---')]
    root.mkdir(parents=True)
    proc = subprocess.Popen(['bash', '-c', f'RUN={root}\n' + block + tail])
    if signal_after is not None:
        time.sleep(signal_after)
        proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    return (root / 'gpu-rc').read_text().strip()


def test_gpu_rc_is_128_plus_n_when_a_signal_ends_the_job(tmp_path):
    """V6 smoke attempt 2: scancel left gpu-rc 0 (bash's EXIT trap took $? of the
    interrupted wait), read as an end instead of a resumable kill."""
    assert run_gpu_exit_block(tmp_path / 'term', 'sleep 30 & wait $!\n', 0.5) == '143'
    assert run_gpu_exit_block(tmp_path / 'clean', 'true\n') == '0'
    assert run_gpu_exit_block(tmp_path / 'six', 'exit 6\n') == '6'


def test_prep_hosts_serve_until_the_learner_reported_not_until_stop(tmp_path):
    """V6 smoke attempt 2: the hosts stopped on the operator's STOP while the learner was
    still finishing, its shard got EOFError and it fenced without a final CP."""
    run = tmp_path / 'run'
    run.mkdir(parents=True)
    (run / 'load.txt').write_text('1 load\n')
    (run / 'learner.ready').write_text('{}')
    (run / 'gpu-started').write_text('77 now\n')
    (run / 'STOP').write_text('service stop: operator stop\n')
    script = 'n=$(cat "$SQ_COUNT"); [ "$n" -ge 3 ] && touch "$RUN/learner-report.json"; '
    out, calls = run_block(tmp_path, 'prep.sh', '# --- serve:', '# --- end serve ---',
                           ['RUNNING'], env={'FC_PREP_GROUP': '0'},
                           prefix=f'source {FASTCHAIN}/gpu_job.sh; GPU=77\n'
                           f'squeue() {{ command squeue "$@"; local rc=$?; {script}'
                           'return $rc; }\n')
    assert out.returncode == 0, out.stderr
    assert calls == 3 and out.stdout.strip().endswith('RC=0')
    # STOP before the learner was ready (it never started): stop at once, no squeue check.
    # The answers end in "gone", so a loop that missed this ends by assertion, never hangs.
    early = tmp_path / 'early'
    (early / 'run').mkdir(parents=True)
    (early / 'run' / 'load.txt').write_text('1 load\n')
    (early / 'run' / 'STOP').write_text('service failure: gpu preflight\n')
    out, calls = run_block(early, 'prep.sh', '# --- serve:', '# --- end serve ---',
                           ['RUNNING', 'RUNNING', 'COMPLETED'], env={'FC_PREP_GROUP': '0'},
                           prefix=f'source {FASTCHAIN}/gpu_job.sh; GPU=77\n')
    assert out.returncode == 0, out.stderr
    assert calls == 0 and out.stdout.strip().endswith('RC=0')


class FakeCluster:
    """launch.main / squeue / scancel / CP records for one chain, all in memory."""

    def __init__(self, root, endings):
        self.root, self.endings, self.argvs, self.alive = root, list(endings), [], set()
        self.now = 1000.0
        self.records = []

    def launch_main(self, argv):
        self.argvs.append(argv)
        tag = argv[1]
        run = self.root / f'run-{tag}'
        run.mkdir(parents=True)
        number = len(self.argvs)
        jobs = {'gpu': f'{number}00', 'env': f'{number}01'}
        (run / 'jobs.json').write_text(json.dumps(jobs))
        chain = json.loads(Path(argv[argv.index('--chain-json') + 1]).read_text())
        (run / 'plan.json').write_text(json.dumps({'seed_start': chain['seed_start'],
                                                   'seed_stride': 180}))
        self.alive = set(jobs.values())
        ending = self.endings.pop(0)
        write_outcome(run, **ending)
        self.records.append({'training_generation': f'g-fc-{tag}', 'published_at': self.now,
                             'checkpoint_artifact_id': f'cp-{tag}'})
        return 0

    def squeue(self, ids):
        self.alive.discard(next(i for i in ids if i.endswith('00')))  # GPU job ends
        return {i for i in self.alive if i in ids}

    def scancel(self, ids):
        self.alive -= set(ids)
        return subprocess.CompletedProcess(['scancel', *ids], 0, '', '')

    def sleep(self, seconds):
        self.now += seconds


def chain_for(tmp_path, endings, **sets):
    tmp_path.mkdir(parents=True, exist_ok=True)
    site = tmp_path / 'site.toml'
    text = SITE.read_text().replace('/scratch/USER/fastchain"', f'{tmp_path}"', 1)
    text = text.replace('/scratch/USER/fastchain/peer"', f'{tmp_path / "peer"}"', 1)
    site.write_text(text)
    cluster = FakeCluster(tmp_path, endings)
    args = __import__('argparse').Namespace(
        chain='lr1', profile=PROFILE, site=site, cards=2, card_type='A100-40', layout=None,
        set=[f'{k}={v}' for k, v in sets.items()], resume_checkpoint=None,
        eval_execution=None, eval_manifest=None, eval_baseline_plan=None,
        eval_no_baseline=False, eval_a10_manifest=None, eval_slot_registered=False,
        dry_run=False)
    chain = supervise.Chain(args, clock=lambda: cluster.now, sleep=cluster.sleep,
                            launch_main=cluster.launch_main, squeue=cluster.squeue,
                            scancel=cluster.scancel, checkpoints=lambda g: cluster.records)
    return chain, cluster


FENCE = {'failure': 'BoundaryError: input_owner_fenced_restore_last_checkpoint'}


def test_chain_resumes_a_fence_from_the_newest_cp_in_a_new_run_and_generation(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    assert chain.run() == 0
    first, second = cluster.argvs
    assert first[1] == 'lr1' and '--resume-checkpoint' not in first
    assert second[1] == 'lr1-r1'
    assert second[second.index('--resume-checkpoint') + 1] == 'cp-lr1'
    assert '--long-run' in second and '--chain-json' in second
    facts = json.loads((tmp_path / 'chain-lr1' / 'chain-1.json').read_text())
    assert facts['id'] == 'c-lr1' and facts['generation'] == 1
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['ok'] and final['resumes'] == 1
    # #598 review: the chain's own final CP, for the watchers whose peer view may lag
    assert final['final_checkpoint'] == chain.newest_checkpoint(produced_only=True) is not None
    assert 'restore_last_checkpoint' in final['first_cause']['failure']


def test_chain_forwards_prior_producer_only_when_restoring_the_start_checkpoint(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    chain.args.resume_checkpoint = 'cp-prior'
    chain.args.resume_source = {'repository': 'example/repository',
                                'source_revision': 'a' * 40, 'uv_lock_sha256': 'b' * 64}
    assert chain.run() == 0
    first, second = cluster.argvs
    assert first[first.index('--resume-checkpoint') + 1] == 'cp-prior'
    assert json.loads(first[first.index('--resume-source') + 1]) == chain.args.resume_source
    assert second[second.index('--resume-checkpoint') + 1] == 'cp-lr1'
    assert '--resume-source' not in second


def test_chain_writes_the_run_record_at_checkpoints_resume_and_end(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    launch_main = cluster.launch_main

    def launch_with_run(argv):
        code = launch_main(argv)
        run = tmp_path / f'run-{argv[1]}'
        (run / 'plan.json').write_text(json.dumps(plan_for(cards=2)))
        (run / 'learner-events.jsonl').write_text(json.dumps(
            {'t': 1.0, 'kind': 'training_started'}) + '\n')
        return code
    chain.launch_main = launch_with_run
    assert chain.run() == 0
    chain_dir = tmp_path / 'chain-lr1'
    lines = [json.loads(x) for x in (chain_dir / 'run-records.jsonl').read_text().splitlines()]
    assert [(x['chain']['why'], x['chain']['generation']) for x in lines] == [
        ('generation_end', 0), ('final', 1)]
    latest = json.loads((chain_dir / 'run-record.json').read_text())
    assert latest['schema'] == readout.SCHEMA and latest['chain']['resumes'] == 1
    assert latest['identity']['name'] == '2卡 · 1推理+1训练 · A100-40'
    assert json.loads((chain_dir / 'FINAL.json').read_text())['run_record'] == str(
        chain_dir / 'run-record.json')
    # A new CP is seen once, and only from whole lines.
    run = tmp_path / 'run-lr1-r1'
    events = run / 'learner-events.jsonl'
    assert not chain.new_checkpoint(run)
    with events.open('a') as handle:
        handle.write('{"t": 2.0, "kind": "checkpoint_published", "checkpoint_artifact_id"')
    assert not chain.new_checkpoint(run)
    with events.open('a') as handle:
        handle.write(': "cp-x"}\n')
    assert chain.new_checkpoint(run) and not chain.new_checkpoint(run)
    chain.tick(run)  # nothing new: no record
    assert len((chain_dir / 'run-records.jsonl').read_text().splitlines()) == 2
    with events.open('a') as handle:
        handle.write('{"t": 3.0, "kind": "checkpoint_published", "checkpoint_artifact_id": '
                     '"cp-y"}\n')
    chain.tick(run)
    last = json.loads((chain_dir / 'run-records.jsonl').read_text().splitlines()[-1])
    assert last['chain']['why'] == 'checkpoint'
    assert [c['checkpoint_artifact_id'] for c in last['checkpoints']] == ['cp-x', 'cp-y']
    # One readout per generation: each record read only what was appended since the last.
    assert chain.reader.run == run and chain.reader.read_bytes == events.stat().st_size
    assert chain.reader.seed_runs == [tmp_path / 'run-lr1']  # windows run on (#556)
    (run / 'plan.json').write_text('{')  # a broken record is noted, never stops the run
    assert not chain.record(run, 'checkpoint')
    assert chain.state['log'][-1]['kind'] == 'run_record_failed'
    assert chain.reader is None  # the next record starts a fresh readout
    # A read error on the events file (NFS) is noted; the tick goes on, no CP this time.
    events.rename(run / 'events.bak')
    events.mkdir()  # opening it raises IsADirectoryError, an OSError
    chain.state['record_offsets'][run.name] = 0
    chain.tick(run)
    assert chain.state['log'][-1]['kind'] == 'checkpoint_scan_failed'
    assert chain.state['record_offsets'][run.name] == 0  # the next tick tries again


def test_chain_stops_loudly_when_resumes_run_out_and_keeps_the_first_cause(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, FENCE], resume_max_total=1)
    assert chain.run() == 1
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert 'resume budget exhausted' in final['cause'] and len(cluster.argvs) == 2
    assert final['first_cause']['kind'] == 'resumable'


def test_chain_never_resumes_other_failures_and_allows_three_resumes(tmp_path):
    chain, cluster = chain_for(tmp_path / 'a', [{'failure': 'ValueError: boom'}])
    assert chain.run() == 1 and len(cluster.argvs) == 1
    chain, cluster = chain_for(tmp_path / 'b', [FENCE, {'report': False},
                                                FENCE, FENCE])
    assert chain.run() == 1 and len(cluster.argvs) == 4
    assert 'resume budget exhausted (3 of 3)' in chain.state['final']['cause']
    assert 'restore_last_checkpoint' in chain.state['final']['first_cause']['failure']


def test_chain_never_resumes_across_a_code_or_profile_change(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    original = supervise.identity
    calls = []

    def changing(*a):
        calls.append(1)
        value = original(*a)
        return {**value, 'profile': 'changed'} if len(calls) > 1 else value
    supervise.identity = changing
    try:
        assert chain.run() == 1
    finally:
        supervise.identity = original
    assert 'never resumed across a change' in chain.state['final']['cause']
    assert len(cluster.argvs) == 1


def test_chain_ends_on_a_submit_failure_without_repeating_it(tmp_path):
    chain, cluster = chain_for(tmp_path, [])

    def broken(argv):
        cluster.argvs.append(argv)
        raise SystemExit('refused after prep submission')
    chain.launch_main = broken
    assert chain.run() == 1 and len(cluster.argvs) == 1
    assert 'not repeated' in chain.state['final']['cause']


def test_chain_records_the_window_lost_to_gpu_queue_time(tmp_path, capsys):
    """The window is fixed at chain start; queue time is printed and summed, not given back."""
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    launch_main = cluster.launch_main

    def queued(argv):
        cluster.now += 3600 if len(cluster.argvs) == 0 else 600  # launch returns at GPU start
        return launch_main(argv)
    chain.launch_main = queued
    assert chain.run() == 0
    first, second = chain.state['generations']
    assert (first['queue_seconds'], second['queue_seconds']) == (3600, 600)
    assert first['window_left_seconds'] == round(chain.state['deadline_at'] - 1000 - 3600)
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['ok'] and final['queue_seconds_total'] == 4200
    assert 'generation 0 started after 3600 s in the queue' in capsys.readouterr().err


def chain_with_recipe(tmp_path, text, endings):
    """A chain whose env-recipe.txt appears while generation 0 runs (the chain dir exists
    only once the chain started)."""
    chain, cluster = chain_for(tmp_path, endings)
    launch_main = cluster.launch_main

    def launch_then_edit(argv):
        (tmp_path / 'chain-lr1' / 'env-recipe.txt').write_text(text)
        return launch_main(argv)
    chain.launch_main = launch_then_edit
    return chain, cluster


def test_chain_takes_the_env_recipe_at_a_generation_boundary(tmp_path):
    chain, cluster = chain_with_recipe(
        tmp_path, '# I8\nascension_mix={ 0 = 0.5, 10 = 0.5 }\n\n replay_k = 4\n', [FENCE, {}])
    assert chain.run() == 0
    first, second = cluster.argvs
    assert [a for a in first if a.startswith(('ascension_mix', 'replay_k'))] == []
    assert [second[i + 1] for i, a in enumerate(second) if a == '--set'][-2:] == \
        ['ascension_mix={ 0 = 0.5, 10 = 0.5 }', 'replay_k=4']
    generations = chain.state['generations']
    assert generations[0]['env_recipe'] == [] and generations[1]['env_recipe'][-1] == \
        'replay_k=4'
    assert json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())['ok']


def test_chain_ends_on_an_env_recipe_outside_the_env_knobs_or_refused(tmp_path):
    for name, text, message in (('learner', 'env_slots=8\n', 'only'),
                                ('value', 'replay_k=40\n', 'replay_k'),
                                ('bare', 'replay_k\n', 'only')):
        chain, cluster = chain_with_recipe(tmp_path / name, text, [FENCE, {}])
        assert chain.run() == 1 and len(cluster.argvs) == 1, name
        cause = chain.state['final']['cause']
        assert cause.startswith('generation 1 not submitted') and message in cause, cause


def test_readout_reports_disk_watermarks(tmp_path):
    (tmp_path / 'disk.txt').write_text('1 /run free_pct=15 avail=15 size=100\n'
                                       '2 /tmp free_pct=40 avail=40 size=100\n')
    (tmp_path / 'disk-watermark.txt').write_text('DISK WARN /run free 15% < 20% now\n')
    disk = readout.disk_edge(tmp_path)
    assert disk['free_pct'] == {'/run': 15.0, '/tmp': 40.0} and len(disk['events']) == 1


def test_snapshot_test_only_and_queue_are_only_printed():
    plan = plan_for(cards=3)
    for start in (None, 99_999.0, 0.0):
        result = preflight.check_gpu_request(plan, {**good_facts(plan),
                                                    'gpu_test_start_seconds': start})
        assert result.ok and not result.warn and 'test-only' in result.detail
    assert 'PASS gpu_request' in preflight.report([result])
    busy = {'fairshare': 0.0167, 'priority_estimate': 10167, 'partitions': {
        'gpu': {'name': 'GPU-PARTITION', 'pending': 30, 'above': 0},
        'prep': {'name': 'CPU-PARTITION', 'pending': 1000, 'above': 829}}}
    for queue, warn in ((busy, True), ({}, True), (good_facts(plan)['queue'], False)):
        result = preflight.check_queue({'queue': queue})
        assert result.ok and result.warn == warn
    assert ('gpu partition GPU-PARTITION: 0 of 30 pending jobs rank above it; prep partition '
            'CPU-PARTITION: 829 of 1000') in preflight.check_queue({'queue': busy}).detail
    prep = preflight.check_prep_schedulable(plan, good_facts(plan))
    assert prep.ok and '8 prep hosts in 2 plain jobs' in prep.detail


def test_missing_source_features_only_warn():
    plan = plan_for(cards=3, shards_adopt_unsharded_checkpoint=True)
    facts = {**good_facts(plan), 'src_features': {
        name: name != 'adopt_unsharded' for name in launch.FEATURES}}
    result = preflight.check_features(plan, facts)
    assert result.ok and result.warn and 'adopt_unsharded' in result.detail


def test_new_knobs_name_their_source_features():
    need = preflight.required_features(plan_for(cards=3))
    assert {'retention', 'mu_archive', 'r7_max_games', 'r7_audit_mu',
            'segment_format_3'} <= set(need)
    assert 'segment_format_4' not in need
    off = preflight.required_features(plan_for(
        cards=3, release_trained_segments=False, r7_games_per_hour=0,
        segment_format='stpd/rl-fast-segment-4'))
    assert not {'retention', 'mu_archive', 'r7_audit_mu', 'segment_format_3'} & set(off)
    assert 'segment_format_4' in off
    a10 = preflight.required_features(plan_for(cards=3, ascension_mix={'0': 0.5, '10': 0.5}))
    assert 'ascension' in a10
    # A2: only a weight other than 1 / 1 / 1 needs a source that knows it
    assert 'hp_combat_weights' not in need and 'hp_combat_weights' not in off
    weighted = preflight.required_features(plan_for(
        cards=3, segment_format='stpd/rl-fast-segment-4',
        hp_combat_weights={'normal': 1.0, 'elite': 1.0, 'boss': 0.3}))
    assert 'hp_combat_weights' in weighted


def test_profile_relations_are_refused_at_load():
    with pytest.raises(run_profile.ProfileError, match='disk_stop_free_pct'):
        run_profile.load_profile(PROFILE, ['disk_stop_free_pct=30'])
    # the segment format is its own knob: 3 (default) or 4, both carry the level
    with pytest.raises(run_profile.ProfileError, match='segment_format'):
        run_profile.load_profile(PROFILE, ['segment_format=stpd/rl-fast-segment-2'])
    with pytest.raises(run_profile.ProfileError, match='unknown'):
        run_profile.load_profile(PROFILE, [
            'service_kwargs={ segment_format = "stpd/rl-fast-segment-4" }'])
    assert run_profile.values(run_profile.load_profile(PROFILE, [
        'ascension_mix={ 0 = 0.5, 10 = 0.5 }', 'segment_format=stpd/rl-fast-segment-4'
    ]))['segment_format'] == 'stpd/rl-fast-segment-4'
    with pytest.raises(run_profile.ProfileError, match='summing to 1'):
        run_profile.load_profile(PROFILE, ['ascension_mix={ 0 = 0.5, 10 = 0.4 }'])
    # A2: the HP-change weight per combat type, default 1 / 1 / 1; others need format 4
    profile = run_profile.load_profile(PROFILE)
    assert profile['hp_combat_weights']['value'] == profile['hp_combat_weights']['default'] \
        == {'normal': 1.0, 'elite': 1.0, 'boss': 1.0}
    weighted = 'hp_combat_weights={ normal = 1.0, elite = 1.0, boss = 0.3 }'
    with pytest.raises(run_profile.ProfileError, match='hp_combat_weights.*segment_format'):
        run_profile.load_profile(PROFILE, [weighted])
    assert run_profile.values(run_profile.load_profile(PROFILE, [
        weighted, 'segment_format=stpd/rl-fast-segment-4']))['hp_combat_weights'] == {
        'normal': 1.0, 'elite': 1.0, 'boss': 0.3}
    for bad in ('{ normal = 1.0, elite = 1.0 }', '{ normal = 1, elite = 1, boss = -0.3 }',
                '{ normal = 1, elite = 1, boss = 1, unknown = 1 }'):
        with pytest.raises(run_profile.ProfileError, match='hp_combat_weights'):
            run_profile.load_profile(PROFILE, ['hp_combat_weights=' + bad,
                                               'segment_format=stpd/rl-fast-segment-4'])
    with pytest.raises(run_profile.ProfileError, match='eval_a10_suite'):
        run_profile.load_profile(PROFILE, ['eval_a10_enabled=true', 'eval_a10_suite=""'])
    a10 = run_profile.values(run_profile.load_profile(PROFILE))
    assert a10['eval_a10_enabled'] is True
    assert a10['eval_a10_suite'] == 'managed-rl5-learning-curve-50-20261114-Defect-a10'
    assert run_profile.values(run_profile.load_profile(PROFILE))['ascension_mix'] == {'0': 1.0}


def test_ascension_plan_is_largest_remainder():
    assert run_profile.ascension_plan({'0': 1.0}, 10) == [0] * 10
    assert run_profile.ascension_plan({'0': 0.5, '10': 0.5}, 10) == [0] * 5 + [10] * 5
    assert run_profile.ascension_plan({'0': 0.9, '10': 0.1}, 12) == [0] * 11 + [10]
    plan = run_profile.ascension_plan({'0': 0.34, '5': 0.33, '10': 0.33}, 10)
    assert len(plan) == 10 and plan.count(0) == 4 and plan.count(5) == 3


def test_job_env_carries_r7_and_ascension_knobs():
    env = launch.job_env(plan_for(cards=3))
    assert 'FC_ENV_NODES=' in env and 'FC_R7_GAMES_PER_HOUR=10' in env
    assert """FC_ASCENSION_MIX='{"0":1.0}'""" in env and 'FC_RELEASE_TRAINED_SEGMENTS=1' in env
    # default env recipe = the RL4.2 behaviour: one control arm at T 1 / mix 0, K = 1
    assert 'FC_REPLAY_K=1' in env and 'FC_EXPLORATION_LADDER=\'{"control":{"combat":{' \
        '"temperature":1.0,"uniform_mix":0.0},"noncombat":{"temperature":1.0,' \
        '"uniform_mix":0.0},"share":1.0}}\'' in env
    assert 'FC_SAMPLING_TEMPERATURE_MIN=1.0' in env  # A3: today's [1, 3] validation


# ---------------- environment-side recipe (exploration ladder, K replay) ----------------

THREE_ARMS = ('exploration_ladder={ control = { share = 0.34, combat = { temperature = 1.0, '
              'uniform_mix = 0.0 }, noncombat = { temperature = 1.0, uniform_mix = 0.0 } }, '
              'mid = { share = 0.33, combat = { temperature = 1.15, uniform_mix = 0.005 }, '
              'noncombat = { temperature = 1.6, uniform_mix = 0.01 } }, '
              'high = { share = 0.33, combat = { temperature = 1.4, uniform_mix = 0.005 }, '
              'noncombat = { temperature = 2.5, uniform_mix = 0.01 } } }')


def test_exploration_ladder_and_replay_k_are_validated():
    values = run_profile.values(run_profile.load_profile(PROFILE, [THREE_ARMS, 'replay_k=8']))
    assert sorted(values['exploration_ladder']) == ['control', 'high', 'mid']
    assert values['replay_k'] == 8
    arm = '{ share = 1.0, combat = %s, noncombat = { temperature = 1.0, uniform_mix = 0.0 } }'
    for bad, match in (
            ('{ "bad arm" = ' + arm % '{ temperature = 1.0, uniform_mix = 0.0 }' + ' }',
             'bad arm'),
            ('{ a = ' + arm % '{ temperature = 0.5, uniform_mix = 0.0 }' + ' }',
             'a.combat: temperature 0.5 below sampling_temperature_min 1.0'),
            ('{ a = ' + arm % '{ temperature = 0.2, uniform_mix = 0.0 }' + ' }',
             r'temperature in \[0.25, 3\]'),
            ('{ a = ' + arm % '{ temperature = 1.0, uniform_mix = 0.2 }' + ' }',
             r'uniform_mix in \[0, 0.1\]'),
            ('{ a = ' + arm % '{ temperature = 1.0 }' + ' }', 'exactly'),
            ('{ a = ' + (arm % '{ temperature = 1.0, uniform_mix = 0.0 }').replace(
                '1.0, combat', '0.5, combat') + ' }', 'summing to 1')):
        with pytest.raises(run_profile.ProfileError, match=match):
            run_profile.load_profile(PROFILE, [f'exploration_ladder={bad}'])
    with pytest.raises(run_profile.ProfileError, match='replay_k 13 must not exceed env_slots'):
        run_profile.load_profile(PROFILE, ['replay_k=13'])
    # A3: an arm below 1 only with the run's lower minimum, itself in [0.25, 1]
    bold = arm % '{ temperature = 0.7, uniform_mix = 0.0 }'
    with pytest.raises(run_profile.ProfileError, match='temperature 0.7 below'):
        run_profile.load_profile(PROFILE, [f'exploration_ladder={{ bold = {bold} }}'])
    values = run_profile.values(run_profile.load_profile(PROFILE, [
        f'exploration_ladder={{ bold = {bold} }}', 'sampling_temperature_min=0.7']))
    assert values['exploration_ladder']['bold']['combat']['temperature'] == 0.7
    for low in ('0.2', '1.5'):
        with pytest.raises(run_profile.ProfileError, match='sampling_temperature_min'):
            run_profile.load_profile(PROFILE, [f'sampling_temperature_min={low}'])
    with pytest.raises(run_profile.ProfileError, match='replay_k'):
        run_profile.load_profile(PROFILE, ['replay_k=0'])


def test_save_starts_knob_defaults_off_and_is_validated():
    """RL5-METHODS B: share 0 by default (no save, no save start); the env exports it as JSON."""
    values = run_profile.values(run_profile.load_profile(PROFILE, []))
    assert values['save_starts'] == {'share': 0.0, 'random_saves': 2,
                                     'act_weights': [1.0, 1.0, 1.0], 'died_later_weight': 0.0,
                                     'uses_per_save': 16, 'pool_gb': 10.0}
    assert "export FC_SAVE_STARTS='{\"act_weights\":[1.0,1.0,1.0]," in '\n'.join(
        run_profile.env_lines(values))
    on = ('save_starts={ share = 0.3, random_saves = 2, act_weights = [1.0, 1.0, 0.5], '
          'died_later_weight = 0.0, uses_per_save = 16, pool_gb = 10.0 }')
    on_values = run_profile.values(run_profile.load_profile(PROFILE, [on]))
    assert on_values['save_starts']['share'] == 0.3
    for old, new, match in (('share = 0.3', 'share = 1.5', 'share'),
                            ('[1.0, 1.0, 0.5]', '[0, 0, 0]', 'act_weights'),
                            ('[1.0, 1.0, 0.5]', '[1.0, 1.0]', 'act_weights'),
                            ('uses_per_save = 16', 'uses_per_save = 0', 'uses_per_save'),
                            (', pool_gb = 10.0', '', 'exactly')):
        with pytest.raises(run_profile.ProfileError, match=match):
            run_profile.load_profile(PROFILE, [on.replace(old, new)])
    assert 'save_starts' in supervise.ENV_RECIPE_KNOBS


def test_readout_rolling_games_knob_defaults_to_100_and_is_validated():
    """#556: [100] = the readout before the knob; a list of 1-4 distinct ints in [10, 1e5]."""
    assert run_profile.values(run_profile.load_profile(PROFILE, []))[
        'readout_rolling_games'] == [100]
    on = run_profile.values(run_profile.load_profile(
        PROFILE, ['readout_rolling_games=[100, 1000]']))
    assert on['readout_rolling_games'] == [100, 1000]
    for bad in ('[]', '[5]', '[100, 100]', '[100, 200, 300, 400, 500]', '100', '[1e3]'):
        with pytest.raises(run_profile.ProfileError, match='readout_rolling_games'):
            run_profile.load_profile(PROFILE, [f'readout_rolling_games={bad}'])


def test_exploration_plan_interleaves_arms_over_the_run_drivers():
    ladder = run_profile.values(run_profile.load_profile(PROFILE, [THREE_ARMS]))[
        'exploration_ladder']
    run = run_profile.exploration_plan(ladder, 0, 300)
    assert [run.count(a) for a in ('control', 'mid', 'high')] == [102, 99, 99]
    for n in range(1, 301):  # any prefix (nodes that never join) keeps each share +-1
        assert all(abs(run[:n].count(a) - ladder[a]['share'] * n) <= 1 for a in ladder)
    # node slices (env.sh: NODEIDX x P, P drivers) put together are the run's plan
    assert sum((run_profile.exploration_plan(ladder, i * 10, 10) for i in range(30)), []) == run
    assert run_profile.exploration_plan(knobs()['exploration_ladder'], 40, 10) == \
        ['control'] * 10


def test_env_sh_gives_each_driver_its_level_and_arm(tmp_path):
    """The ASC= / ARM= lines of env.sh as they run (bash quoting of the JSON knobs)."""
    import subprocess
    lines = [line for line in (FASTCHAIN / 'env.sh').read_text().splitlines()
             if line.startswith(('ASC=', 'ARM='))]
    assert len(lines) == 2
    ladder = run_profile.values(run_profile.load_profile(PROFILE, [THREE_ARMS]))[
        'exploration_ladder']
    env = {'PY': sys.executable, 'H': str(FASTCHAIN), 'P': '10', 'NODEIDX': '1',
           'FC_ASCENSION_MIX': '{"0":0.4,"10":0.6}',
           'FC_EXPLORATION_LADDER': json.dumps(ladder, separators=(',', ':'), sort_keys=True),
           'PATH': '/usr/bin:/bin'}
    out = subprocess.run(['bash', '-c', '\n'.join(lines) + '\necho "${ASC[*]}|${ARM[*]}"'],
                         env=env, capture_output=True, text=True, check=True).stdout.strip()
    asc, arms = out.split('|')
    assert asc.split() == ['0'] * 4 + ['10'] * 6
    assert arms.split() == run_profile.exploration_plan(ladder, 10, 10)
    # A3: every driver gets the run's lowest arm temperature (the fast env checks its arm)
    assert '--temperature-min $FC_SAMPLING_TEMPERATURE_MIN' in (FASTCHAIN / 'env.sh').read_text()


FAKE_FAST_ENV = '''
import { createHash } from "node:crypto";
import { appendFileSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
const path = process.argv[process.argv.indexOf("--config") + 1];
const config = JSON.parse(readFileSync(path, "utf8"));
const emit = (event) => process.stdout.write(JSON.stringify(event) + "\\n");
let n = 0;
const tries = {};
emit({ event: "ready" });
createInterface({ input: process.stdin }).on("line", line => {
  const c = JSON.parse(line);
  if (c.cmd === "open") {
    n += 1;
    // a save start ends 22 floors after its save; a game with save points reaches floor 30-34
    const fromSave = c.start.kind === "from_save";
    const id = `inst${n}`;
    const floor = fromSave ? c.start.save.floor + 22 + 17
      : c.save_points ? 30 + (n % 5) : 3 + (n % 5);
    appendFileSync(join(dirname(path), "opens.jsonl"), JSON.stringify(c) + "\\n");
    // a start the native cannot mount: a bad seed, or (save starts) a save made on floor 16
    if (c.seed.startsWith("bad") || (fromSave && c.start.save.floor === 16 - 17)) {
      emit({ event: "open_refused", slot: c.slot, game_ref: c.game_ref, reason: "reset_failed:x" });
      return;
    }
    const game = { slot: c.slot, game_ref: c.game_ref, game_instance_id: id };
    // eval retries: on its first open flaky* times out before a native step, stall* times out
    // after 40; late* ends not_started on a native step not delivered, unk* ends unknown
    tries[c.seed] = (tries[c.seed] ?? 0) + 1;
    if ((/^(flaky|stall)/.test(c.seed) && tries[c.seed] === 1) || /^(late|unk)/.test(c.seed)) {
      emit({ event: "opened", ...game, start: c.start });
      setTimeout(() => emit({ event: "closed", ...game, reason: c.seed.startsWith("unk")
        ? "unknown" : "not_started", decisions: 1, public_facts: null, terminal: null,
        detail: c.seed.startsWith("late") ? "native_not_delivered" : "inference_timeout",
        native_steps: c.seed.startsWith("late") ? 3 : c.seed.startsWith("stall") ? 40 : 0,
        evidence_failed: false }), 30);
      return;
    }
    const act = (f) => f <= 17 ? 1 : f <= 33 ? 2 : 3;
    emit({ event: "opened", ...game, start: c.start });
    for (const f of c.save_points?.floors ?? []) if (f <= floor) {
      const sha256 = createHash("sha256").update(`${id}.${f}`).digest("hex");
      emit({ event: "saved", ...game, floor: f, ascension: config.host.ascension,
        character: config.host.character, decisions: f,
        public_facts: { act: act(f), floor: f, hp: 10, max_hp: 80 }, save: {
          schema: "sts2.host-runtime/managed-map-continue-1",
          path: join(c.save_points.directory, `${sha256}.json`), bytes: 80000, sha256,
          candidate: { artifact_sha256: "1".repeat(64) }, seed: c.seed, act: act(f),
          floor: f - 17, parent_game_continuity_id: `fam-${id}` } });
    }
    setTimeout(() => emit({ event: "closed", ...game, reason: "terminal", decisions: 10,
      public_facts: { act: act(floor), floor },
      terminal: { result: floor === 7 ? "victory" : "defeat" },
      evidence_failed: false }), 30);
  } else if (c.cmd === "status") {
    emit({ event: "status", counters: { decisions: 10 * n, forced_steps: 0, native_steps: 0,
      node_cpu_ms: 0, link_wait_ms: 0 }, slots: [] });
  } else if (c.cmd === "stop") { emit({ event: "stopped" }); process.exit(0); }
});
'''


def fake_driver_world(root):
    """A package whose fast env answers open/status/stop at once, plus the driver inputs."""
    dist = root / 'pkg/components/policy-runtime/dist'
    (dist / 'fast-env').mkdir(parents=True)
    (dist / 'global-program.js').write_text(
        'export function createGlobalProgramManifest() { return { input: {} }; }\n')
    (dist / 'fast-env/process.js').write_text(FAKE_FAST_ENV)
    (root / 'seeds.txt').write_text('\n'.join(f'S{i}' for i in range(2000)) + '\n')
    (root / 'progress.json').write_text('{}')
    (root / 'spec.json').write_text('{}')
    return root


def run_driver(world, out, admit, *flags, steady=1, seed_offset=0):
    import subprocess
    node = __import__('shutil').which('node')
    assert node, 'development Node is required for the env driver regression'
    argv = [node, str(FASTCHAIN / 'env_driver.mjs'), '--pkg', str(world / 'pkg'),
            '--out', str(out), '--tag', 'n0-p1', '--slots', '4', '--ascension', '0',
            '--seeds', str(world / 'seeds.txt'), '--seed-offset', str(seed_offset),
            '--initial-progress', str(world / 'progress.json'),
            '--input-spec', str(world / 'spec.json'), '--link', '/nonexistent.sock',
            '--admit', str(admit), '--candidate', str(world), '--single-choice', 'omit',
            '--warm-s', '0', '--steady-s', str(steady), '--status-s', '1', *flags]
    return subprocess.run(argv, capture_output=True, text=True, timeout=60,
                          env={'PATH': '/usr/bin:/bin', 'REL': str(world)})


class AdmitAll:
    """The node admission sidecar's socket: every admit/exclude answered ok."""

    def __init__(self):
        import socket
        import tempfile
        import threading
        self.dir = Path(tempfile.mkdtemp(prefix='fc', dir='/tmp'))
        self.path = self.dir / 'admit.sock'
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        self.server.listen(4)
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        import threading
        while True:
            try:
                client, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self.answer, args=(client,), daemon=True).start()

    @staticmethod
    def answer(client):
        for _line in client.makefile('rb'):
            client.sendall(b'{"ok": true}\n')

    def close(self):
        import shutil
        self.server.close()
        shutil.rmtree(self.dir, ignore_errors=True)


LADDER_JSON = json.dumps({'hot': {'share': 1.0,
                                  'combat': {'temperature': 1.4, 'uniform_mix': 0.005},
                                  'noncombat': {'temperature': 2.5, 'uniform_mix': 0.01}}})


def test_env_driver_arm_sampling_and_k_replay_groups_feed_the_readout(tmp_path):
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    run = tmp_path / 'run-t1'
    write_run(run, cards=1)
    out = run / 'env-n0-1' / 'p1'
    try:
        done = run_driver(world, out, admit.path, '--exploration-ladder', LADDER_JSON,
                          '--arm', 'hot', '--replay-k', '3')
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    sampling = json.loads((out / 'config.json').read_text())['inference']['sampling']
    assert sampling == {'mode': 'temperature_uniform', 'seed': 'wp8-n0-p1', 'arm_id': 'hot',
                        'classes': {'combat': {'temperature': 1.4, 'uniform_mix': 0.005},
                                    'noncombat': {'temperature': 2.5, 'uniform_mix': 0.01}}}
    opens = [json.loads(line) for line in (out / 'opens.jsonl').read_text().splitlines()]
    assert len(opens) > 12
    # K = 3: every seed of the list opens three times in a row, then the next seed
    assert [o['seed'] for o in opens] == [f'S{i // 3}' for i in range(len(opens))]
    assert all(o['start'] == {'kind': 'new_run'} for o in opens)
    closed = [r for r in readout.jsonl(out / 'driver.jsonl') if r['event'] == 'closed']
    assert closed and all(r['arm'] == 'hot' and r['ascension'] == 0 and r['replay_k'] == 3
                          for r in closed)
    for r in closed:
        i = int(r['game_ref'][1:]) - 1
        assert (r['group'], r['member'], r['seed']) == (f'n0-p1-k{i // 3 + 1}', i % 3,
                                                         f'S{i // 3}')
    recipe = readout.recipe_edge(run)
    admitted = {r['game_ref'] for r in readout.jsonl(out / 'driver.jsonl')
                if r['event'] == 'admission' and r['ok']}
    complete = [r for r in closed if r['game_ref'] in admitted]
    hot = recipe['arm']['hot']
    assert hot['games'] == len(complete) and hot['rows'] == 10 * len(complete)
    assert hot['wins'] == sum(r['terminal'] == 'victory' for r in complete)
    assert hot['mean_floor'] == pytest.approx(sum(r['floor'] for r in complete) / len(complete))
    assert recipe['ascension']['0']['games'] == len(complete)
    k3 = recipe['k']['3']
    assert k3['groups'] == len({r['group'] for r in closed}) and k3['full_groups'] >= 3
    assert k3['mean_floor_range'] is not None
    # A group is held only until all K of its games closed (its share stays in k_rows).
    closes = {}
    for r in closed:
        closes[r['group']] = closes.get(r['group'], 0) + 1
    reader = readout.Readout(run).update()
    assert {name.rsplit('/', 1)[1] for name in reader.groups} == {
        g for g, n in closes.items() if n < 3}
    assert len(reader.groups) < k3['groups'] and reader.recipe() == recipe
    built = readout.build(run, 1200)
    assert built['recipe'] == recipe
    text = readout.render(built)
    assert 'arm hot' in text and 'ascension A0' in text and 'k 3' in text


def test_env_driver_puts_the_temperature_minimum_in_the_config_only_below_1(tmp_path):
    """A3: --temperature-min 1 (the default env.sh passes) leaves config.json as it was
    without the flag; a lower one reaches the fast env as inference.temperature_min."""
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    bold = json.dumps({'bold': {'share': 1.0,
                                'combat': {'temperature': 0.7, 'uniform_mix': 0.0},
                                'noncombat': {'temperature': 2.0, 'uniform_mix': 0.02}}})
    configs = {}
    try:
        for name, flags in (('before', ()), ('one', ('--temperature-min', '1')),
                            ('bold', ('--temperature-min', '0.7'))):
            ladder, arm = (bold, 'bold') if name == 'bold' else (LADDER_JSON, 'hot')
            done = run_driver(world, tmp_path / name, admit.path, '--exploration-ladder',
                              ladder, '--arm', arm, '--replay-k', '1', *flags)
            assert done.returncode == 0, done.stderr
            configs[name] = (tmp_path / name / 'config.json').read_text().replace(
                str(tmp_path / name), 'OUT')
    finally:
        admit.close()
    assert configs['one'] == configs['before']
    assert 'temperature_min' not in json.loads(configs['before'])['inference']
    inference = json.loads(configs['bold'])['inference']
    assert inference['temperature_min'] == 0.7
    assert inference['sampling']['classes'] == {
        'combat': {'temperature': 0.7, 'uniform_mix': 0.0},
        'noncombat': {'temperature': 2.0, 'uniform_mix': 0.02}}
    flags = [r for r in readout.jsonl(tmp_path / 'bold' / 'driver.jsonl')
             if r['event'] == 'driver_flags']
    assert flags[0]['temperature_min'] == 0.7


SAVE_STARTS_OFF = json.dumps(run_profile.values(run_profile.load_profile(PROFILE, []))[
    'save_starts'], separators=(',', ':'), sort_keys=True)


def test_env_driver_with_save_starts_off_opens_exactly_as_before_and_refuses_bad_flags(tmp_path):
    """The default knob (share 0): the same open commands as a driver without the flag."""
    assert json.loads(SAVE_STARTS_OFF)['share'] == 0
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    runs = {}
    try:
        for name, extra in (('none', ()), ('off', ('--save-starts', SAVE_STARTS_OFF,
                                                    '--save-pool', str(tmp_path / 'pool')))):
            out = tmp_path / name / 'env-n0' / 'p0'
            write_run(tmp_path / name, cards=1)
            done = run_driver(world, out, admit.path, '--exploration-ladder', LADDER_JSON,
                              '--arm', 'hot', '--replay-k', '2', *extra)
            assert done.returncode == 0, done.stderr
            runs[name] = [json.loads(line)
                          for line in (out / 'opens.jsonl').read_text().splitlines()]
    finally:
        admit.close()

    def strip(command):
        return {k: v for k, v in command.items() if k not in ('command_id', 'slot')}
    n = min(len(runs['none']), len(runs['off']))
    assert n > 8 and [strip(o) for o in runs['off'][:n]] == [strip(o) for o in runs['none'][:n]]
    assert set(runs['off'][0]) == {'schema', 'cmd', 'command_id', 'slot', 'game_ref', 'seed',
                                   'initial_progress', 'start', 'r7', 'retain_originals'}
    assert [o['seed'] for o in runs['off'][:n]] == [f'S{i // 2}' for i in range(n)]
    assert all(o['start'] == {'kind': 'new_run'} for o in runs['off'])
    assert not (tmp_path / 'pool').exists()
    # #553 should-fix 1: nor does the readout change: no save counters, no save-start table,
    # every close in the arm tables.
    off = readout.jsonl(tmp_path / 'off' / 'env-n0' / 'p0' / 'driver.jsonl')
    assert not [r for r in off if r['event'] in ('save_counters', 'save_pooled')]
    record = readout.build(tmp_path / 'off', 1200)
    assert record['save_starts'] == {}
    assert set(record['recipe']['start']) == {'new_run'}
    assert record['recipe']['arm']['hot'] == record['recipe']['start']['new_run']
    assert 'save starts:' not in readout.render(record)
    for flags, message in (
            (('--exploration-ladder', LADDER_JSON, '--arm', 'cold', '--replay-k', '1'), '--arm'),
            (('--exploration-ladder', LADDER_JSON, '--arm', 'hot'), '--replay-k'),
            (('--exploration-ladder', LADDER_JSON, '--arm', 'hot', '--replay-k', '5'),
             'at most --slots 4'),
            (('--arm', 'hot', '--replay-k', '1'), '--exploration-ladder')):
        refused = run_driver(world, tmp_path / 'refused', tmp_path / 'none.sock', *flags)
        assert refused.returncode == 2 and message in refused.stderr, flags


def test_env_driver_save_starts_pool_draw_refusals_and_readout(tmp_path):
    """Share 0.5: new runs save into the node pool, save starts claim one use per game (a K
    group shares one save), a refused load is sealed and its family paused (never reopened),
    and the readout reports save starts apart from the control arm's rolling results."""
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    run = tmp_path / 'run-s'
    write_run(run, cards=1)
    out, pool = run / 'env-n0-1' / 'p1', tmp_path / 'pool'
    knob = dict(json.loads(SAVE_STARTS_OFF), share=0.5, uses_per_save=4)
    try:
        done = run_driver(world, out, admit.path, '--exploration-ladder', LADDER_JSON,
                          '--arm', 'hot', '--replay-k', '2', '--save-starts', json.dumps(knob),
                          '--save-pool', str(pool), steady=3)
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    opens = [json.loads(line) for line in (out / 'opens.jsonl').read_text().splitlines()]
    new = [o for o in opens if o['start']['kind'] == 'new_run']
    starts = [o for o in opens if o['start']['kind'] == 'from_save']
    assert new and starts and all({16, 32, 47} <= set(o['save_points']['floors'])
                                  and len(o['save_points']['floors']) == 5 for o in new)
    assert all('save_points' not in o for o in starts)
    log = readout.jsonl(out / 'driver.jsonl')
    refused = [r for r in log if r['event'] == 'open_refused']
    started = [r for r in log if r['event'] == 'opened' and r['start'] == 'from_save']
    # one use per game: no (save, use) twice; a K group = one save
    uses = [(r['save'], r['use']) for r in started + refused]
    assert started and len(uses) == len(set(uses))
    groups = {}
    for r in started + refused:
        groups.setdefault(r['group'], set()).add(r['save'])
    assert all(len(saves) == 1 for saves in groups.values())
    assert all(r['seed'].startswith('S') and r['save_floor'] != 16 for r in started)
    ledger = [json.loads(line) for line in (pool / 'ledger.jsonl').read_text().splitlines()]
    by_save = {line['id'][:16]: line for line in ledger if line['kind'] == 'save'}
    pause_at = {line['family']: i for i, line in enumerate(ledger) if line['kind'] == 'pause'}
    assert refused and all(r['reason'] == 'reset_failed:x' for r in refused)
    assert {by_save[r['save']]['family'] for r in refused} == set(pause_at)
    # a paused family's save is never claimed after its pause line
    assert all(i < pause_at.get(line['family'], 1 << 30) for i, line in enumerate(ledger)
               if line['kind'] == 'claim')
    summary = json.loads((out / 'summary.json').read_text())['save_starts']
    assert summary['load_failed'] == len(refused) and summary['saves_pooled'] > 0
    reader = readout.Readout(run).update()
    saves = reader.save_starts()
    pooled = sum(1 for r in log if r['event'] == 'save_pooled')
    assert sum(saves['pooled_by_act'].values()) == pooled == summary['saves_pooled']
    admitted = {r['game_ref'] for r in log if r['event'] == 'admission' and r['ok']}
    complete = [r for r in log if r['event'] == 'closed' and r['start'] == 'from_save'
                and r['game_ref'] in admitted]
    assert sum(row['games'] for row in saves['by_start_act'].values()) == len(complete) > 0
    assert all(row['mean_floors_gained'] == 22 for row in saves['by_start_act'].values())
    recipe = reader.recipe()
    assert recipe['start']['from_save']['games'] == len(complete)
    # Per-arm and K tables hold the new runs only (save starts: the start table).
    assert recipe['arm'] == {'hot': recipe['start']['new_run']}
    assert sum(row['games'] for row in recipe['k'].values()) == recipe['arm']['hot']['games']
    # A3's per-arm results hold the arm's new runs only, too; no control-arm game to roll.
    played = reader.training_games()
    assert played['run']['all']['games'] == 0 and set(played['arms']) == {'hot'}
    assert played['arms']['hot']['run']['all']['games'] == recipe['arm']['hot']['games']
    text = readout.render(readout.build(run, 1200))
    assert 'save starts: pooled per act' in text and 'effective share' in text
    # #553 review C: cumulative counters on every status, the last one at exit = summary;
    # the readout shows the effective share and the counters while the driver still runs.
    lines = [r for r in log if r['event'] == 'save_counters']
    assert len(lines) >= 3
    assert {k: v for k, v in lines[-1].items() if k not in ('t', 'event')} == summary
    assert all(a['tickets_claimed'] <= b['tickets_claimed']
               and a['from_save_opened'] <= b['from_save_opened']
               for a, b in zip(lines, lines[1:], strict=False))
    opened = {}
    for r in log:
        if r['event'] == 'opened':
            opened[r['start']] = opened.get(r['start'], 0) + 1
    assert saves['opened_by_start'] == opened and opened['from_save'] == len(started)
    assert saves['effective_share'] == pytest.approx(len(started) / sum(opened.values()))
    assert saves['drivers_reporting'] == 1
    assert saves['driver_counters']['load_failed'] == summary['load_failed'] == len(refused)
    assert saves['driver_counters']['new_run_without_ticket'] == summary[
        'new_run_without_ticket']
    assert not any(key.startswith('pool_') for key in saves['driver_counters'])
    running = tmp_path / 'run-running'
    write_run(running, cards=1)
    cut = next(i for i, r in enumerate(log) if r['event'] == 'save_counters'
               and r['from_save_opened'] > 0)
    (running / 'env-n0-1' / 'p1').mkdir(parents=True)
    (running / 'env-n0-1' / 'p1' / 'driver.jsonl').write_text(jsonl_text(log[:cut + 1]))
    early = readout.build(running, 1200)['save_starts']
    assert early['drivers_reporting'] == 1 and early['effective_share'] > 0
    assert early['driver_counters']['from_save_opened'] == log[cut]['from_save_opened']


def test_readout_recipe_counts_only_admitted_games_with_evidence(tmp_path):
    driver = tmp_path / 'env-n0-1' / 'p1'
    driver.mkdir(parents=True)

    def closed(ref, group, floor, reason='terminal', result='defeat', failed=False, arm='mid',
               start='new_run'):
        return {'event': 'closed', 't': 1000 + int(ref[1:]), 'game_ref': ref,
                'reason': reason, 'arm': arm,
                'ascension': 10, 'replay_k': 2, 'group': group, 'member': 0, 'seed': 's',
                'start': start, 'decisions': 100, 'floor': floor, 'terminal': result,
                'evidence_failed': failed}
    records = [{'event': 'admission', 'game_ref': f'g{i}', 'ok': i != 4} for i in range(1, 9)]
    records += [closed('g1', 'k1', 10), closed('g2', 'k1', 16, result='victory'),
                closed('g3', 'k2', 12), closed('g4', 'k2', 30),  # g4 refused admission
                closed('g5', 'k3', 5, reason='unknown'), closed('g6', 'k3', 9, failed=True),
                # a save-start K group: the start table only (#553 review H)
                closed('g7', 'k4', 40, start='from_save'),
                closed('g8', 'k4', 25, start='from_save')]
    (driver / 'driver.jsonl').write_text(jsonl_text(records))
    recipe = readout.recipe_edge(tmp_path)
    mid = recipe['arm']['mid']
    assert (mid['games'], mid['other'], mid['wins'], mid['rows']) == (3, 3, 1, 400)
    assert mid['mean_floor'] == pytest.approx((10 + 16 + 12) / 3)
    k2 = recipe['k']['2']
    assert (k2['groups'], k2['full_groups'], k2['mean_floor_range']) == (3, 1, 6)
    assert recipe['ascension']['10']['games'] == 3 and recipe['start']['new_run']['rows'] == 400
    assert recipe['start']['from_save']['games'] == 2
    assert recipe['start']['from_save']['mean_floor'] == pytest.approx(32.5)
    assert readout.recipe_edge(tmp_path / 'nothing') == {}


def test_chain_name_must_not_look_like_a_generation(tmp_path):
    site = tmp_path / 'site.toml'
    site.write_text(SITE.read_text())
    with pytest.raises(SystemExit):
        supervise.main(['start', 'a-r1', '--site', str(site), '--cards', '2',
                        '--card-type', 'A100-40'])


def test_standing_eval_watchers_use_shared_local_storage(tmp_path):
    chain, _ = chain_for(tmp_path, [], eval_suite='rl3-a0-100', eval_a10_enabled='true',
                         eval_a10_suite='a10-50')
    template = tmp_path / 'execution.json'
    template.write_text(json.dumps({'schema': 'x', 'models': {}, 'storage_mode': 'remote',
                                    'store': 's3', 'peer': {'kind': 's3'}}))
    chain.args.eval_execution, chain.args.eval_manifest = template, tmp_path / 'm.json'
    chain.args.eval_a10_manifest = tmp_path / 'm10.json'
    chain.args.eval_baseline_plan = tmp_path / 'base' / 'plan.json'
    chain.dir.mkdir(parents=True)
    chain.state = {'deadline_at': 1e10, 'log': []}
    started = []
    chain.spawn = lambda cmd, log: started.append(cmd) or type(
        'P', (), {'pid': 7, 'poll': lambda self: None})()
    chain.persist = lambda: None
    chain.start_eval()
    a0, a10 = started
    for cmd in started:
        assert '--once' not in cmd and '--checkpoint' not in cmd and '--deadline-at' not in cmd
    assert a0[a0.index('--suite') + 1] == 'rl3-a0-100' and '--baseline-plan' in a0
    assert a10[a10.index('--suite') + 1] == 'a10-50' and a10[a10.index('--seeds') + 1] == '50'
    assert '--baseline-plan' not in a10 and '--dry-run' in a0
    for cmd in started:  # only this chain's CPs (V6 smoke attempt 2: shared peer)
        assert cmd[cmd.index('--chain') + 1] == 'lr1'
    assert a0[a0.index('--baseline-source') + 1] == 'explicit' and '--baseline-sha256' not in a0
    execution = json.loads((chain.dir / 'eval-execution.json').read_text())
    assert execution['storage_mode'] == 'shared_local' and execution['peer'] == {
        'kind': 'local', 'directory': chain.site['peer_dir']}
    assert execution['store'] == chain.site['peer_dir'] and execution['models'] == {}
    for cmd in started:  # #590: the site release dir; one job per round by default
        assert cmd[cmd.index('--actor-root') + 1] == chain.site['node_release']
        assert '--batch-seeds' not in cmd
    # #598: the copy names its template (the re-freeze record pins that file) and the
    # watchers exit on their own once this chain's FINAL.json exists
    assert execution['derived_from'] == {
        'path': str(template.resolve()), 'keys': ['storage_mode', 'store', 'peer'],
        'sha256': hashlib.sha256(template.read_bytes()).hexdigest()}
    for cmd in started:
        assert cmd[cmd.index('--until-file') + 1] == str(chain.dir / 'FINAL.json')
        assert cmd[cmd.index('--final-grace-seconds') + 1] == '1800'


def test_a_300_seed_a0_watcher_runs_batches_on_the_named_actor_root(tmp_path):
    """#591/#590: eval_seeds 300 with eval_batch_seeds 100 reach fast_eval; A10 stays one
    job; a site eval_actor_root replaces node_release."""
    chain, _ = chain_for(tmp_path, [], eval_seeds='300', eval_batch_seeds='100',
                         eval_a10_enabled='true', eval_a10_suite='a10-50')
    chain.site = {**chain.site, 'eval_actor_root': '/release/eval'}
    template = tmp_path / 'execution.json'
    template.write_text(json.dumps({'schema': 'x', 'models': {}}))
    chain.args.eval_execution, chain.args.eval_manifest = template, tmp_path / 'm.json'
    chain.args.eval_a10_manifest = tmp_path / 'm10.json'
    chain.dir.mkdir(parents=True)
    watchers = chain.watchers()
    a0, a10 = (chain.eval_command(name, watchers[name]) for name in ('a0', 'a10'))
    assert a0[a0.index('--seeds') + 1] == '300' and a0[a0.index('--batch-seeds') + 1] == '100'
    assert '--batch-seeds' not in a10
    for cmd in (a0, a10):
        assert cmd[cmd.index('--actor-root') + 1] == '/release/eval'


def test_the_evaluation_node_class_and_degraded_threshold_reach_watchers_and_preflight(
        tmp_path):
    """#612: the site's eval_partition / eval_constraint (absent = today's submission) and
    the profile's eval_degraded_share reach both watchers' fast_eval commands and are
    printed by preflight; a partition fast_eval cannot submit to is refused in the site."""
    chain, _ = chain_for(tmp_path, [], eval_a10_enabled='true', eval_a10_suite='a10-50')
    template = tmp_path / 'execution.json'
    template.write_text(json.dumps({'schema': 'x', 'models': {}}))
    chain.args.eval_execution, chain.args.eval_manifest = template, tmp_path / 'm.json'
    chain.args.eval_a10_manifest = tmp_path / 'm10.json'
    chain.dir.mkdir(parents=True)
    watchers = chain.watchers()
    for name in ('a0', 'a10'):  # today: no partition or constraint flag
        cmd = chain.eval_command(name, watchers[name])
        assert '--partition' not in cmd and '--constraint' not in cmd
        assert cmd[cmd.index('--degraded-share') + 1] == '0.1'
    text = chain.args.site.read_text().replace(
        '\n[site.gpu_types', '\neval_partition = "general"\neval_constraint = "fastclass"\n'
        '[site.gpu_types', 1)
    chain.args.site.write_text(text)
    chain.site = supervise.run_profile.load_site(chain.args.site)
    for name in ('a0', 'a10'):
        cmd = chain.eval_command(name, watchers[name])
        assert cmd[cmd.index('--partition') + 1] == 'general'
        assert cmd[cmd.index('--constraint') + 1] == 'fastclass'
    plan = plan_for(cards=3)
    result = preflight.check_evaluation_jobs(plan)
    assert result.ok and result.warn  # no constraint: printed as a warning, never refused
    assert result.detail.startswith('partition general (fast_eval default), node constraint '
                                    'none; a round above 10% of planned games not finished')
    placed = preflight.check_evaluation_jobs({**plan, 'site': {
        **plan['site'], 'eval_partition': 'general', 'eval_constraint': 'fastclass'}})
    assert placed.ok and not placed.warn and 'node constraint fastclass' in placed.detail
    assert 'evaluation_jobs' in preflight.report(preflight.checks(plan, good_facts(plan)))
    chain.args.site.write_text(text.replace('eval_partition = "general"',
                                            'eval_partition = "gpu"'))
    with pytest.raises(supervise.run_profile.ProfileError, match='eval_partition'):
        supervise.run_profile.load_site(chain.args.site)


def test_the_evaluation_game_cap_and_job_wall_reach_watchers(tmp_path):
    """#614: eval_episode_seconds (default 1800 = fast_eval's own default) and
    eval_wall_seconds (0 = planned, no flag) reach both watchers' fast_eval commands; a job
    wall that cannot hold one capped game is refused in the profile."""
    for sets, cap, wall in (({}, '1800', None),
                            ({'eval_episode_seconds': 3600, 'eval_wall_seconds': 17000},
                             '3600', '17000')):
        chain, _ = chain_for(tmp_path / cap, [], eval_a10_enabled='true',
                             eval_a10_suite='a10-50', **sets)
        template = tmp_path / 'execution.json'
        template.write_text(json.dumps({'schema': 'x', 'models': {}}))
        chain.args.eval_execution, chain.args.eval_manifest = template, tmp_path / 'm.json'
        chain.args.eval_a10_manifest = tmp_path / 'm10.json'
        chain.dir.mkdir(parents=True)
        watchers = chain.watchers()
        for name in ('a0', 'a10'):
            cmd = chain.eval_command(name, watchers[name])
            assert cmd[cmd.index('--episode-seconds') + 1] == cap
            assert (cmd[cmd.index('--wall-seconds') + 1] if '--wall-seconds' in cmd
                    else None) == wall
    plan = plan_for(cards=3)
    assert 'per-game cap 1800 s, job wall planned from the games' in (
        preflight.check_evaluation_jobs(plan).detail)
    assert not preflight.check_evaluation_cap(plan).warn
    # a longer cap with the planned wall keeps the fast-node start window: a warning only
    loud = preflight.check_evaluation_cap({**plan, 'knobs': {
        **plan['knobs'], 'eval_episode_seconds': 3600, 'eval_wall_seconds': 0}})
    assert loud.ok and loud.warn and 'set eval_wall_seconds too' in loud.detail
    assert 'WARN evaluation_cap' in preflight.report(preflight.checks(
        {**plan, 'knobs': {**plan['knobs'], 'eval_episode_seconds': 3600}},
        good_facts(plan)))
    # the start window is wall - cap - close reserve: a wall with none is refused
    evaluate_text = (FASTCHAIN.parent / 'evaluate.py').read_text()
    assert f'\nCLOSE_RESERVE_SECONDS = {run_profile.EVAL_CLOSE_RESERVE_SECONDS}\n' \
        in evaluate_text
    with pytest.raises(supervise.run_profile.ProfileError, match='no game could start'):
        supervise.run_profile.load_profile(
            PROFILE, ['eval_episode_seconds=3600', 'eval_wall_seconds=4500'])
    supervise.run_profile.load_profile(
        PROFILE, ['eval_episode_seconds=3600', 'eval_wall_seconds=4501'])


def eval_chain(tmp_path, baselines='', **changes):
    """A chain with both standing watchers; `baselines` is appended to the site's [site]."""
    chain, cluster = chain_for(tmp_path, [{}], eval_a10_enabled='true', eval_a10_suite='a10-50',
                               **changes)
    if baselines:
        text = chain.args.site.read_text().replace(  # on its own line, never in a comment
            '\n[site.gpu_types', '\n' + baselines + '\n[site.gpu_types', 1)
        chain.args.site.write_text(text)
        chain.site = supervise.run_profile.load_site(chain.args.site)
    template = tmp_path / 'execution.json'
    template.write_text(json.dumps({'schema': 'x', 'models': {}}))
    chain.args.eval_execution, chain.args.eval_manifest = template, tmp_path / 'm.json'
    chain.args.eval_a10_manifest = tmp_path / 'm10.json'
    chain.spawn = lambda cmd, log: type('P', (), {'pid': 7, 'poll': lambda self: None,
                                                  'returncode': None})()
    return chain, cluster


SITE_BASELINES = (f'eval_baselines.a0 = {{ plan = "/b/a0/plan.json", sha256 = "{"a" * 64}" }}\n'
                  f'eval_baselines.a10 = {{ plan = "/b/a10/plan.json", sha256 = "{"b" * 64}" }}\n')


def test_watcher_start_checks_run_before_generation_zero_and_stop_the_chain(tmp_path):
    """M1: a watcher that would refuse to start stops the chain before any training job."""
    chain, cluster = eval_chain(tmp_path, SITE_BASELINES)
    checked = []

    def check(cmd):
        checked.append(cmd)
        refused = '--suite' in cmd and cmd[cmd.index('--suite') + 1] == 'a10-50'
        return subprocess.CompletedProcess(cmd, 2 if refused else 0, '', 'fast_eval check '
                                           'refused: ValueError: named_frozen_evaluation_suite'
                                           '_manifest_required' if refused else '')

    chain.check = check
    assert chain.run() == 1
    assert cluster.argvs == []  # no generation was submitted
    final = json.loads((chain.dir / 'FINAL.json').read_text())
    assert 'watcher a10 refused at start' in final['cause'] and 'manifest' in final['cause']
    assert final['final_checkpoint'] is None  # the chain produced none
    a0, a10 = checked
    assert all(cmd[-1] == '--check' for cmd in checked)
    assert a0[a0.index('--baseline-plan') + 1] == '/b/a0/plan.json'
    assert a0[a0.index('--baseline-sha256') + 1] == 'a' * 64
    assert a10[a10.index('--baseline-source') + 1] == 'site'
    # --dry-run runs the same checks.
    dry, cluster = eval_chain(tmp_path / 'dry', SITE_BASELINES)
    dry.args.dry_run, dry.check = True, check
    assert dry.run() == 1 and cluster.argvs == []


def test_no_baseline_needs_the_flag_and_the_flag_overrides_the_site(tmp_path):
    chain, cluster = eval_chain(tmp_path)  # no eval_baselines in the site
    chain.check = lambda cmd: subprocess.CompletedProcess(cmd, 0, '{}', '')
    assert chain.run() == 1 and cluster.argvs == []
    final = json.loads((chain.dir / 'FINAL.json').read_text())
    assert 'no baseline' in final['cause'] and '--eval-no-baseline' in final['cause']
    flagged, cluster = eval_chain(tmp_path / 'flag', SITE_BASELINES)
    flagged.args.eval_no_baseline = True
    checked = []
    flagged.check = lambda cmd: checked.append(cmd) or subprocess.CompletedProcess(cmd, 0, '', '')
    assert flagged.run() == 0 and len(cluster.argvs) == 1
    assert all('--no-baseline' in cmd and '--baseline-plan' not in cmd for cmd in checked)
    with pytest.raises(supervise.run_profile.ProfileError, match='eval_baselines'):
        eval_chain(tmp_path / 'bad', 'eval_baselines.a0 = { plan = "/b", sha256 = "short" }')


def test_a_dead_watcher_is_dead_in_the_readout(tmp_path, capsys):
    chain, _ = eval_chain(tmp_path, SITE_BASELINES)
    chain.dir.mkdir(parents=True)
    chain.state = {'log': []}
    dead = type('P', (), {'pid': 7, 'poll': lambda self: 1, 'returncode': 1})()
    chain.eval_loops = {'a0': dead}
    chain.tick(tmp_path / 'no-run-yet')
    assert 'DEAD (exit 1)' in capsys.readouterr().err
    status = chain.eval_status()
    assert 'a0 DEAD (exit 1) no state yet' in status and 'a10 no state yet' in status


# ---------------- checkpoint retention (#555) ----------------

def test_cp_retention_default_keeps_every_checkpoint_and_one_is_refused():
    values = knobs()
    assert values['checkpoint_keep_newest'] == 0 and values['checkpoint_milestone_hours'] == 0
    records = [{'checkpoint_artifact_id': f'cp{i}', 'published_at': 300.0 * i}
               for i in range(1, 9)]
    assert cp_retention.select(records, keep_newest=0, milestone_hours=0, started_at=0,
                               protected=()) == ([f'cp{i}' for i in range(1, 9)], [])
    with pytest.raises(run_profile.ProfileError, match='checkpoint_keep_newest'):
        run_profile.load_profile(PROFILE, ['checkpoint_keep_newest=1'])
    run_profile.load_profile(PROFILE, ['checkpoint_keep_newest=2'])


def test_cp_retention_keeps_newest_claims_and_one_per_milestone_window():
    # One CP every 30 min for 5 h; milestones every 2 h; newest 2; cp4 claimed.
    records = [{'checkpoint_artifact_id': f'cp{i}', 'published_at': 1000 + 1800.0 * i}
               for i in range(10)]
    kept, drop = cp_retention.select(records, keep_newest=2, milestone_hours=2,
                                     started_at=1000, protected={'cp4', 'elsewhere'})
    assert kept == ['cp0', 'cp4', 'cp8', 'cp9']  # windows 0-2 h, 2-4 h, 4-6 h: cp0, cp4, cp8
    assert drop == ['cp1', 'cp2', 'cp3', 'cp5', 'cp6', 'cp7']


def retention_chain(tmp_path, monkeypatch, **sets):
    """A chain whose peer holds 6 real CPs (16-byte chunks): each payload = one chunk all
    CPs share (an all-zero block) + one unique chunk. Generation lr1-r1 started from cp1,
    the A0 watcher claims cp2, a model shares cp4's unique chunk."""
    from spireagent.artifact_contracts import Manifest, Producer
    from spireagent.json_boundary import FrozenObject
    from spireagent.rl_exchange import Exchange
    from spireagent.storage import store as store_module

    monkeypatch.setattr(store_module, 'CHUNK_BYTES', 16)
    chain, cluster = chain_for(tmp_path, [], **sets)
    chain.dir.mkdir(parents=True)
    exchange = Exchange({'kind': 'local', 'directory': chain.site['peer_dir']},
                        chain.site['run_name'])
    producer = Producer('rsgcsg/STS2-The-Perfect-Defect', 'a' * 40, 'b' * 64)
    zero, cps = bytes(16), []
    for i in range(1, 7):
        generation = 'g-fc-lr1' if i <= 3 else 'g-fc-lr1-r1'
        payload = exchange.store.put_bytes('checkpoint', zero + f'unique-cp-{i:06d}'.encode())
        manifest = Manifest('checkpoint', producer, payloads=(payload,),
                            parameters=FrozenObject.of({'sequence': i}))
        exchange.store.publish(manifest)
        exchange.publish_checkpoint(i, manifest.artifact_id, sequence=i,
                                    training_generation=generation)
        cps.append(manifest)
    exchange.store.publish(Manifest('model', producer, payloads=(exchange.store.put_bytes(
        'weights', b'unique-cp-000004' + b'model-weights-xx'),)))
    # One model publication (model + heads + record) per CP version, as the learner's.
    from spireagent.artifact_contracts import Parent
    for i in range(1, 7):
        generation = 'g-fc-lr1' if i <= 3 else 'g-fc-lr1-r1'
        weights = exchange.store.put_bytes('weights', f'model-weights-{i:02d}'.encode())
        model = Manifest('model', producer, payloads=(weights, exchange.store.put_bytes(
            'package_manifest', f'package-json-{i:03d}'.encode())))
        exchange.store.publish(model)
        heads = Manifest('checkpoint', producer, parents=(Parent('policy', model.artifact_id),),
                         payloads=(exchange.store.put_bytes(
                             'checkpoint', f'heads-bytes-{i:04d}'.encode()),),
                         parameters=FrozenObject.of({'schema': 'stpd/rl-behavior-heads-1'}))
        exchange.store.publish(heads)
        exchange.publish_model({'run': chain.site['run_name'], 'version': i,
                                'training_generation': generation, 'published_at': 100.0 + i,
                                'model_artifact_id': model.artifact_id,
                                'model_sha256': weights.sha256,
                                'heads_artifact_id': heads.artifact_id})
    chain.checkpoints = chain.peer_checkpoints
    chain.state = {'started_at': 0.0, 'deadline_at': 10**12, 'start_checkpoint': None,
                   'identity': {}, 'resumes_at': [], 'log': [],
                   'generations': [{'number': 0, 'runtag': 'lr1', 'checkpoint': None,
                                    'run': str(tmp_path / 'run-lr1')},
                                   {'number': 1, 'runtag': 'lr1-r1',
                                    'checkpoint': cps[0].artifact_id,
                                    'run': str(tmp_path / 'run-lr1-r1')}]}
    claim = chain.dir / 'eval-a0' / 'protected-checkpoints.json'
    claim.parent.mkdir()
    claim.write_text(json.dumps({'schema': 'x/protected', 'checkpoints': [cps[1].artifact_id]}))
    return chain, exchange, cps


def chunk(exchange, data):
    import hashlib
    return exchange.blobs.root / 'objects' / 'sha256' / hashlib.sha256(data).hexdigest()


def test_cp_retention_default_deletes_nothing_and_records_bytes(tmp_path, monkeypatch):
    chain, exchange, cps = retention_chain(tmp_path, monkeypatch)
    chain.retain()
    assert chain.retention == {'keep_newest': 0, 'milestone_hours': 0, 'kept': 6,
                               'deleted': 0, 'delete_failed': 0, 'deleted_bytes': 0,
                               'payload_bytes_kept': 6 * 32}
    for cp in cps:
        exchange.store.bytes(cp.payload('checkpoint'))
    assert chain.model_retention == {'keep_newest': 0, 'kept': 6, 'deleted': 0,
                                     'deleted_bytes': 0, 'delete_failed': 0,
                                     'payload_bytes_kept': 6 * 48}


def test_model_retention_keeps_newest_and_versions_of_retained_cps(tmp_path, monkeypatch):
    from spireagent.storage.blobs import StoreError

    chain, exchange, cps = retention_chain(tmp_path, monkeypatch, checkpoint_keep_newest=2,
                                           model_keep_newest=1)
    chain.retain()
    # Retained CPs name versions (lr1, 1), (lr1, 2), (lr1-r1, 5), (lr1-r1, 6); newest = 6.
    facts = chain.model_retention
    assert facts['kept'] == 4 and facts['deleted'] == 2 and facts['delete_failed'] == 0
    assert facts['deleted_bytes'] == 2 * 48 and facts['payload_bytes_kept'] == 4 * 48
    for generation, version, gone in (('g-fc-lr1', 1, False), ('g-fc-lr1', 3, True),
                                      ('g-fc-lr1-r1', 4, True), ('g-fc-lr1-r1', 6, False)):
        record = exchange.model(version, training_generation=generation)
        model = exchange.store.get_manifest(record['model_artifact_id'])  # manifest stays
        heads = exchange.store.get_manifest(record['heads_artifact_id'])
        for payload in (*model.payloads, heads.payload('checkpoint')):
            if gone:
                with pytest.raises(StoreError, match='object_not_found'):
                    exchange.store.bytes(payload)
            else:
                exchange.store.bytes(payload)
    run = Path(chain.state['generations'][1]['run'])
    run.mkdir()
    (run / 'plan.json').write_text(json.dumps(plan_for(cards=2)))
    (run / 'learner-events.jsonl').write_text('')
    assert chain.record(run, 'checkpoint')
    line = json.loads((chain.dir / 'run-records.jsonl').read_text().splitlines()[-1])
    assert line['chain']['model_retention']['deleted'] == 2
    chain.retain()  # nothing more, never re-counted
    assert chain.model_retention['deleted'] == 2
    assert chain.model_retention['deleted_bytes'] == 2 * 48


def test_model_retention_selection_and_heads_binding():
    records = [{'training_generation': 'g', 'version': v, 'published_at': float(v)}
               for v in range(1, 11)]
    kept, drop = cp_retention.select_models(records, keep_newest=3, tied={('g', 2)})
    assert [r['version'] for r in kept] == [2, 8, 9, 10] and len(drop) == 6
    assert cp_retention.select_models(records, keep_newest=0, tied=set()) == (records, [])


def test_cp_retention_deletes_only_unclaimed_unshared_cp_bytes(tmp_path, monkeypatch):
    from spireagent.storage.blobs import StoreError

    chain, exchange, cps = retention_chain(tmp_path, monkeypatch, checkpoint_keep_newest=2)
    chain.retain()
    # kept: cp1 (generation lr1-r1 started from it), cp2 (claimed), cp5 + cp6 (newest)
    assert chain.retention['kept'] == 4 and chain.retention['deleted'] == 2
    assert chain.retention['payload_bytes_kept'] == 4 * 32
    assert chain.retention['deleted_bytes'] == 16  # cp3's unique chunk; cp4's is shared
    assert chain.state['checkpoint_retention']['deleted'] == [cps[2].artifact_id,
                                                              cps[3].artifact_id]
    for index in (0, 1, 4, 5):
        exchange.store.bytes(cps[index].payload('checkpoint'))
    with pytest.raises(StoreError, match='object_not_found'):
        exchange.store.bytes(cps[2].payload('checkpoint'))
    assert chunk(exchange, bytes(16)).exists()  # every CP names the zero block
    assert chunk(exchange, b'unique-cp-000004').exists()  # the model names it
    assert not chunk(exchange, b'unique-cp-000003').exists()
    # Lineage still resolves the deleted id (manifest and record stay).
    assert exchange.store.get_manifest(cps[2].artifact_id).kind == 'checkpoint'
    # The resume CP is the newest and still restorable.
    assert chain.newest_checkpoint() == cps[5].artifact_id
    # The run record line carries the facts.
    run = Path(chain.state['generations'][1]['run'])
    run.mkdir()
    (run / 'plan.json').write_text(json.dumps(plan_for(cards=2)))
    (run / 'learner-events.jsonl').write_text('')
    assert chain.record(run, 'checkpoint')
    line = json.loads((chain.dir / 'run-records.jsonl').read_text().splitlines()[-1])
    assert line['chain']['checkpoint_retention']['deleted'] == 2
    # A second pass deletes nothing more and never re-counts.
    chain.retain()
    assert chain.retention['deleted'] == 2 and chain.retention['deleted_bytes'] == 16


def test_cp_retention_failed_delete_is_loud_counted_and_retried(tmp_path, monkeypatch,
                                                               capsys):
    chain, exchange, cps = retention_chain(tmp_path, monkeypatch, checkpoint_keep_newest=2)
    real = os.unlink

    def refuse(path):
        raise PermissionError(13, 'quota', str(path))
    monkeypatch.setattr(cp_retention.os, 'unlink', refuse)
    chain.retain()  # never raises: training goes on
    # cp3's unique chunk failed (cp3 stays pending); cp4 has no unshared chunk to remove
    assert chain.retention['delete_failed'] == 1 and chain.retention['deleted'] == 1
    assert 'not deleted' in capsys.readouterr().err
    assert any(e['kind'] == 'checkpoint_delete_failed' for e in chain.state['log'])
    monkeypatch.setattr(cp_retention.os, 'unlink', real)
    chain.retain()
    assert chain.retention['deleted'] == 2 and chain.retention['delete_failed'] == 1


def test_cp_retention_never_deletes_on_an_unreadable_claim(tmp_path, monkeypatch, capsys):
    chain, exchange, cps = retention_chain(tmp_path, monkeypatch, checkpoint_keep_newest=2,
                                           model_keep_newest=1)
    (chain.dir / 'eval-a0' / 'protected-checkpoints.json').write_text('{')
    chain.retain()
    assert 'error' in chain.retention and chain.retention['deleted'] == 0
    assert chain.state['log'][-1]['kind'] == 'checkpoint_retention_failed'
    assert 'CP/model retention skipped' in capsys.readouterr().err
    for cp in cps:
        exchange.store.bytes(cp.payload('checkpoint'))
    assert chain.model_retention['deleted'] == 0  # no model deleted that round either
    for version in (1, 2, 3):
        record = exchange.model(version, training_generation='g-fc-lr1')
        exchange.store.bytes(exchange.store.get_manifest(record['model_artifact_id'])
                             .payload('weights'))


def test_cp_retention_keeps_a_payload_another_artifact_names(tmp_path, monkeypatch):
    """Review M1: two artifacts with byte-identical payloads share one payload index;
    deleting one must leave the other readable."""
    from spireagent.artifact_contracts import Manifest, Producer
    from spireagent.json_boundary import FrozenObject

    chain, exchange, cps = retention_chain(tmp_path, monkeypatch)
    producer = Producer('rsgcsg/STS2-The-Perfect-Defect', 'a' * 40, 'b' * 64)
    same = [Manifest('checkpoint', producer, payloads=(exchange.store.put_bytes(
        'checkpoint', b'identical-bytes-' * 2),), parameters=FrozenObject.of({'n': n}))
        for n in (1, 2)]
    for manifest in same:
        exchange.store.publish(manifest)
    deleter = cp_retention.Deleter(exchange.store)
    done = deleter.delete(same[0].artifact_id)
    assert done['freed_bytes'] == 0 and done['shared'] == 1
    exchange.store.bytes(same[1].payload('checkpoint'))


def test_cp_retention_claims_evaluated_cps_and_other_chain_starts(tmp_path):
    """Review S1/S2: every CP an evaluation names (any stage) and the start CPs of every
    chain under the same work root are protected; a malformed state skips the pass."""
    chain_dir = tmp_path / 'chain-a'
    (chain_dir / 'eval-a0').mkdir(parents=True)
    (chain_dir / 'eval-a0' / 'state.json').write_text(json.dumps({'evaluations': [
        {'checkpoint': 'cp-done', 'stage': 'done'},
        {'checkpoint': 'cp-unknown', 'stage': 'prepare_submit_unknown'},
        {'checkpoint': None, 'stage': 'orphan_intent'}]}))  # review M2: must not block
    (tmp_path / 'chain-b').mkdir()
    (tmp_path / 'chain-b' / 'state.json').write_text(json.dumps({
        'start_checkpoint': 'cp-branch', 'generations': [{'checkpoint': None},
                                                         {'checkpoint': 'cp-gen'}]}))
    assert cp_retention.claims(chain_dir) == {'cp-done', 'cp-unknown', 'cp-branch', 'cp-gen'}
    (chain_dir / 'eval-a0' / 'state.json').write_text('{"evaluations": [{}]}')
    with pytest.raises(ValueError, match='no evaluations list'):
        cp_retention.claims(chain_dir)


def test_hp_potion_mode_defaults_to_points_and_is_refused_where_it_does_nothing():
    """Ticket H: "value_head" needs format 4 (profile and preflight) and c_hp > 0
    (preflight); off the default it needs a source that knows it, roles passes it on."""
    profile = run_profile.load_profile(PROFILE)
    assert profile['hp_potion_mode']['value'] == profile['hp_potion_mode']['default'] \
        == 'points'
    with pytest.raises(run_profile.ProfileError, match='hp_potion_mode.*segment_format'):
        run_profile.load_profile(PROFILE, ['hp_potion_mode="value_head"'])
    with pytest.raises(run_profile.ProfileError, match='hp_potion_mode'):
        run_profile.load_profile(PROFILE, ['hp_potion_mode="zero"'])
    four = 'stpd/rl-fast-segment-4'
    assert run_profile.values(run_profile.load_profile(PROFILE, [
        'hp_potion_mode="value_head"', f'segment_format={four}']))['hp_potion_mode'] == \
        'value_head'

    def hp(fmt, coef, mode):
        plan = plan_for(cards=3, wall_seconds=2400, segment_format=fmt)
        plan['knobs']['hp_potion_mode'] = mode  # past the profile relation
        facts = {**good_facts(plan),
                 'gate_learner_base': with_hp(gate_base(), coef, 'all_combats'),
                 'frozen_recipe': with_hp(FROZEN, coef, 'all_combats')}
        return preflight.check_hp_score(plan, facts)

    zero = hp(four, 0.0, 'value_head')
    assert not zero.ok and "hp_potion_mode 'value_head' needs c_hp > 0" in zero.detail
    three = hp('stpd/rl-fast-segment-3', 0.003, 'value_head')
    assert not three.ok and 'needs segment_format' in three.detail
    on = hp(four, 0.003, 'value_head')
    assert on.ok and on.detail.endswith('potions value_head')
    assert hp(four, 0.003, 'points').detail == \
        'c_hp 0.003, scope all_combats, segment format stpd/rl-fast-segment-4'
    assert hp('stpd/rl-fast-segment-3', 0.0, 'points').ok
    assert 'hp_potion_mode' not in preflight.required_features(plan_for(cards=3))
    assert 'hp_potion_mode' in preflight.required_features(plan_for(
        cards=3, segment_format=four, hp_potion_mode='value_head'))
    assert 'hp_potion_neutral' not in preflight.required_features(plan_for(
        cards=3, segment_format=four, hp_potion_mode='value_head'))
    # #608: the neutral mode is accepted where value_head is and needs its own feature
    assert run_profile.values(run_profile.load_profile(PROFILE, [
        'hp_potion_mode="value_head_neutral"', f'segment_format={four}']))['hp_potion_mode'] \
        == 'value_head_neutral'
    with pytest.raises(run_profile.ProfileError, match='hp_potion_mode.*segment_format'):
        run_profile.load_profile(PROFILE, ['hp_potion_mode="value_head_neutral"'])
    neutral = hp(four, 0.003, 'value_head_neutral')
    assert neutral.ok and neutral.detail.endswith('potions value_head_neutral')
    assert not hp(four, 0.0, 'value_head_neutral').ok
    assert {'hp_potion_mode', 'hp_potion_neutral'} <= set(preflight.required_features(
        plan_for(cards=3, segment_format=four, hp_potion_mode='value_head_neutral')))
    roles = (FASTCHAIN / 'roles.py').read_text()
    assert 'hp["hp_potion_mode"] = K["hp_potion_mode"]' in roles


def test_kl_stop_scope_and_lr_warmup_default_off_and_reach_the_learner_only_when_set():
    """Ticket K: both knobs default to today's behaviour and then leave learner.json as it
    was; set, they land in segments (resume-locked there); "control" needs a control arm."""
    profile = run_profile.load_profile(PROFILE)
    for name, default in (('kl_stop_scope', 'all'), ('lr_warmup_steps', 0)):
        assert profile[name]['value'] == profile[name]['default'] == default
    run = {'run_name': 'r', 'peer_dir': '/p', 'start_package': '/s', 'wall_seconds': 60,
           'device': 'cuda', 'generation': 'g', 'warmup_artifact_id': 'w',
           'rendezvous_path': '/r', 'ranks': 1, 'resume_checkpoint': None}
    built = learner_config.build(gate_base(), run_profile.values(profile), run)
    assert not {'kl_stop_scope', 'lr_warmup_steps'} & set(built['segments'])
    assert learner_config.recipe_drift(built, FROZEN) == []
    set_ = run_profile.values(run_profile.load_profile(
        PROFILE, ['kl_stop_scope="control"', 'lr_warmup_steps=2000']))
    on = learner_config.build(gate_base(), set_, run)
    assert on['segments']['kl_stop_scope'] == 'control'
    assert on['segments']['lr_warmup_steps'] == 2000
    assert learner_config.recipe_drift(on, FROZEN) == []  # not frozen keys: no drift
    with pytest.raises(run_profile.ProfileError, match='control arm|named control'):
        run_profile.load_profile(PROFILE, [
            'kl_stop_scope="control"', 'exploration_ladder={ hot = { share = 1.0, combat = '
            '{ temperature = 1.0, uniform_mix = 0.0 }, noncombat = { temperature = 1.0, '
            'uniform_mix = 0.0 } } }'])
    for altered in ('{ temperature = 1.2, uniform_mix = 0.0 }',
                    '{ temperature = 1.0, uniform_mix = 0.01 }'):
        with pytest.raises(run_profile.ProfileError, match='control arm unaltered'):
            run_profile.load_profile(PROFILE, [
                'kl_stop_scope="control"', 'exploration_ladder={ control = { share = 1.0, '
                f'combat = {altered}, noncombat = '
                '{ temperature = 1.0, uniform_mix = 0.0 } } }'])
    with pytest.raises(run_profile.ProfileError, match='lr_warmup_steps'):
        run_profile.load_profile(PROFILE, ['lr_warmup_steps=-1'])
    need = preflight.required_features(plan_for(cards=3))
    assert not {'kl_stop_scope', 'lr_warmup_steps'} & set(need)
    need = preflight.required_features(plan_for(cards=3, kl_stop_scope='control',
                                                lr_warmup_steps=2000))
    assert {'kl_stop_scope', 'lr_warmup_steps'} <= set(need)


# ---------------- RL5-METHODS C: declared recipe changes at a continuation ----------------

LR_DOWN = {'checkpoint': 'cp-src', 'changes': {
    'lr': {'old': 0.000113, 'new': 0.00005},
    'segments.value_target': {'old': 'segment', 'new': 'game'}}}
RUN = {'run_name': 'r', 'peer_dir': '/p', 'start_package': '/s', 'wall_seconds': 60,
       'device': 'cuda', 'generation': 'g', 'warmup_artifact_id': 'w',
       'rendezvous_path': '/r', 'ranks': 1, 'resume_checkpoint': 'cp-src'}


def test_declarable_keys_match_the_learner_allow_list():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from stpd.rl import recipe_changes
    assert tuple(recipe_changes.DECLARABLE) == learner_config.DECLARABLE
    assert run_profile.DECLARABLE == learner_config.DECLARABLE
    for key, value in recipe_changes.RECIPE_DEFAULTS.items():
        assert learner_config.CONFIG_DEFAULTS[key] == value


def test_declared_changes_default_off_and_build_writes_the_declaration_only_when_set():
    profile = run_profile.load_profile(PROFILE)
    assert profile['declared_changes']['value'] == profile['declared_changes']['default'] == {}
    plain = learner_config.build(gate_base(), knobs(), RUN)
    assert 'resume_recipe_changes' not in plain  # an older learner refuses unknown keys
    assert learner_config.recipe_drift(plain, FROZEN) == []
    built = learner_config.build(gate_base(), knobs(declared_changes=LR_DOWN), RUN)
    assert built['lr'] == 0.00005 and built['segments']['value_target'] == 'game'
    assert built['resume_recipe_changes'] == {'checkpoint_artifact_id': 'cp-src',
                                              'changes': LR_DOWN['changes']}
    assert learner_config.recipe_drift(built, FROZEN) == ['lr: frozen 0.000113, effective 5e-05']
    assert learner_config.recipe_drift(built, FROZEN, declared=frozenset(LR_DOWN['changes'])) == []
    assert learner_config.apply_declared(plain, LR_DOWN) == built
    assert learner_config.apply_declared(plain, {}) is plain


def test_declared_changes_knob_is_validated_at_load():
    good = ('declared_changes={ checkpoint = "cp-src", changes = { "lr" = { old = 0.000113, '
            'new = 0.00005 } } }')
    assert run_profile.values(run_profile.load_profile(PROFILE, [good]))[
        'declared_changes']['changes']['lr']['new'] == 0.00005
    for bad, message in (
            ('declared_changes={ checkpoint = "cp", changes = { "segments.steps" = '
             '{ old = 2, new = 4 } } }', 'not declarable'),
            ('declared_changes={ checkpoint = "cp", changes = { "lr" = '
             '{ old = 0.1, new = 0.1 } } }', 'nothing changes'),
            ('declared_changes={ checkpoint = "cp", changes = {} }', 'at least one change'),
            ('declared_changes={ changes = { "lr" = { old = 0.1, new = 0.2 } } }',
             'at least one change'),
            ('declared_changes={ checkpoint = "cp", changes = { "lr" = { new = 0.2 } } }',
             'exactly old and new'),
            ('declared_changes={ checkpoint = "cp", changes = { "segments.kl_stop_scope" = '
             '{ old = "all", new = "control" } } }', 'kl_stop_scope knob')):
        with pytest.raises(run_profile.ProfileError, match=message):
            run_profile.load_profile(PROFILE, [bad])


@pytest.mark.parametrize(('knob', 'old', 'new'), [
    ('combat_end_kappa', 1.0, 0.5),
    ('advantage_norm', 'joint', 'by_combat'),
])
def test_declared_segment_knobs_must_match_the_effective_profile(knob, old, new):
    change = (f'declared_changes={{ checkpoint = "cp-src", changes = {{ "segments.{knob}" = '
              f'{{ old = {json.dumps(old)}, new = {json.dumps(new)} }} }} }}')
    with pytest.raises(run_profile.ProfileError, match=f'{knob} knob'):
        run_profile.load_profile(PROFILE, [change])
    profile = run_profile.load_profile(PROFILE, [change, f'{knob}={json.dumps(new)}'])
    values = run_profile.values(profile)
    assert values[knob] == new
    plan = declared_plan(values['declared_changes'])
    for result in (preflight.check_frozen_recipe(plan, good_facts(plan)),
                   preflight.check_declared_changes(plan, good_facts(plan))):
        assert not result.ok and f'{knob} knob' in result.detail
    with pytest.raises(ValueError, match=f'{knob} knob'):
        learner_config.build(gate_base(), {**values, knob: old}, RUN)


def test_advantage_norm_preflight_checks_source_when_enabled_or_declared():
    assert 'advantage_norm' not in preflight.required_features({'knobs': knobs()})
    for k in (
        knobs(advantage_norm='by_combat'),
        knobs(declared_changes={'checkpoint': 'cp-src', 'changes': {
            'segments.advantage_norm': {'old': 'by_combat', 'new': 'joint'}}}),
    ):
        plan = {'knobs': k}
        assert 'advantage_norm' in preflight.required_features(plan)
        missing = preflight.check_features(plan, {})
        assert missing.warn and 'advantage_norm' in missing.detail
        assert launch.source_features(FASTCHAIN.parents[2])['advantage_norm']


def declared_plan(declared, resume='cp-src', generation=None):
    chain = None if generation is None else {'id': 'c-t1', 'deadline_at': 10**10,
                                             'total_seconds': 72000, 'generation': generation}
    return launch.build_plan('t1-r1', knobs(declared_changes=declared),
                             run_profile.load_site(SITE), cards=2, card_type='A100-40',
                             layout_spec=None, env_cores=None, smoke=False,
                             probe_rows=[probe_row()], long_run=True,
                             resume_checkpoint=resume, chain=chain)


def cp_config(**changes):
    """A CP's config as the learner stores it: the built learner config (no declaration)."""
    config = learner_config.build(gate_base(), knobs(), {**RUN, 'warmup_artifact_id': 'f' * 64})
    for key, value in changes.items():
        *parents, last = key.split('.')
        node = config
        for part in parents:
            node = node[part]
        node[last] = value
    return config


@pytest.mark.parametrize('declared,resume,generation,old,ok,detail', [
    ({}, 'cp-src', None, None, True, 'none: the recipe must equal'),
    ({}, 'cp-src', None, cp_config(), True, 'declarable recipe keys match'),
    ({}, 'cp-src', None, cp_config(**{'loss.entropy_normalization': 'ln_k'}), False,
     "loss.entropy_normalization changes 'ln_k' -> 'nats' undeclared"),
    (LR_DOWN, 'cp-src', None, cp_config(), True, "lr 0.000113 -> 5e-05, "
     "segments.value_target 'segment' -> 'game'"),
    (LR_DOWN, None, None, cp_config(), False, 'need --resume-checkpoint'),
    (LR_DOWN, 'cp-other', None, cp_config(), False, 'but this run starts from cp-other'),
    (LR_DOWN, 'cp-newer', 2, cp_config(), True, 'inactive'),
    (LR_DOWN, 'cp-src', None, None, False, 'cannot read CP cp-src'),
    (LR_DOWN, 'cp-src', None, cp_config(lr=0.0002), False,
     'lr: declared old 0.000113, CP has 0.0002'),
    (LR_DOWN, 'cp-src', None, cp_config(**{'loss.entropy_coef': 0.02}), False,
     'loss.entropy_coef changes 0.02 -> 0.01 undeclared'),
    ({'checkpoint': 'cp-src', 'changes': {'lr': {'old': 0.000113, 'new': 0.00005}}},
     'cp-src', None, cp_config(**{'segments.value_target': 'game'}), False,
     "segments.value_target changes 'game' -> 'segment' undeclared"),
    (LR_DOWN, 'cp-src', None, cp_config(lr=0.00005), False,
     'lr: declared old 0.000113, CP has 5e-05; lr: 5e-05 in both'),
])
def test_preflight_checks_a_declaration_against_the_cp_it_names(
        declared, resume, generation, old, ok, detail):
    plan = declared_plan(declared, resume, generation)
    facts = {**good_facts(plan), **({} if old is None else {'resume_checkpoint_config': old})}
    result = preflight.check_declared_changes(plan, facts)
    assert result.ok is ok and detail in result.detail, result.detail
    results = by_name(preflight.checks(plan, facts))
    assert results['declared_changes'].ok is ok
    if declared and ok:
        assert results['frozen_recipe'].ok, results['frozen_recipe'].detail
        assert 'declared_changes' in preflight.required_features(plan)


def test_readout_shows_the_restored_cp_and_the_declared_changes(tmp_path):
    run = tmp_path / 'run-t1'
    plan = write_run(run)
    write_record_inputs(run)
    plan['resume_checkpoint'] = 'cp-src'
    (run / 'plan.json').write_text(json.dumps(plan))
    learner = json.loads((run / 'learner' / 'learner.json').read_text())
    learner['resume_recipe_changes'] = {'checkpoint_artifact_id': 'cp-src',
                                        'changes': LR_DOWN['changes']}
    (run / 'learner' / 'learner.json').write_text(json.dumps(learner))
    restored = {'t': 1000.5, 'kind': 'checkpoint_restored', 'checkpoint_artifact_id': 'cp-src',
                'run': 'r', 'training_generation': 'g-old', 'sequence': 7,
                'mu_version': 40, 'updates': 900, 'producer': {}, 'recipe_changes':
                LR_DOWN['changes'], 'optimizer_lr': {'restored': [0.000113, 0.0001],
                                                     'base': [0.00005, 0.0001],
                                                     'applied': [0.00005, 0.0001]}}
    with (run / 'learner-events.jsonl').open('a') as out:
        out.write(json.dumps(restored) + '\n')
    r = readout.build(run, 1200)
    assert r['identity']['declared_changes']['checkpoint_artifact_id'] == 'cp-src'
    edge = r['restored_checkpoint']
    assert edge['matches_plan'] is True and edge['updates'] == 900
    text = readout.render(r)
    for line in ('restored CP: cp-src (generation g-old, CP 7, mu 40, 900 updates)',
                 "declared recipe changes: lr 0.000113 -> 5e-05, segments.value_target "
                 "'segment' -> 'game'; optimizer lr restored [0.000113, 0.0001], base "
                 "[5e-05, 0.0001], next step [5e-05, 0.0001]"):
        assert line in text, text
    assert r['incidents']['restored_checkpoint_mismatch'] is None
    plan['resume_checkpoint'] = 'cp-expected'  # the learner restored another CP: an incident
    (run / 'plan.json').write_text(json.dumps(plan))
    r = readout.build(run, 1200)
    assert r['incidents']['restored_checkpoint_mismatch'] == {'expected': 'cp-expected',
                                                              'restored': 'cp-src'}
    text = readout.render(r)
    assert "NOT the plan's resume CP cp-expected" in text
    assert 'INCIDENT: the learner restored CP cp-src, the plan\'s resume CP is cp-expected' \
        in text


def test_a_failed_cp_read_names_the_cp_not_the_store_path(tmp_path):
    peer = tmp_path / 'secret-site-peer'
    plan = declared_plan(LR_DOWN)
    facts = launch.resume_checkpoint_facts(plan, peer)
    error = facts['resume_checkpoint_config_error']
    assert 'cp-src' in error and 'FileNotFoundError' in error and str(peer) not in error
    assert 'secret-site-peer' not in error
    result = preflight.check_declared_changes(plan, {**good_facts(plan), **facts})
    assert not result.ok and 'secret-site-peer' not in result.detail
    assert launch.resume_checkpoint_facts(declared_plan({}, resume=None), peer) == {}  # fresh start
    plain_facts = launch.resume_checkpoint_facts(declared_plan({}), peer)
    assert 'cp-src' in plain_facts['resume_checkpoint_config_error']
    assert 'secret-site-peer' not in plain_facts['resume_checkpoint_config_error']


def test_preflight_compares_declared_values_type_strict_like_the_learner():
    declared = {'checkpoint': 'cp-src', 'changes': {
        'loss.hp_advantage_coef': {'old': False, 'new': 0.003}}}
    plan = declared_plan(declared)
    facts = {**good_facts(plan), 'resume_checkpoint_config': cp_config()}  # c_hp 0.0
    result = preflight.check_declared_changes(plan, facts)
    assert not result.ok and 'declared old False, CP has 0.0' in result.detail


def test_recipe_a2_preflight_checks_effective_recipe_and_cp_producer(tmp_path):
    cp = 'c' * 64
    prior = {'repository': 'example/repository', 'source_revision': 'a' * 40,
             'uv_lock_sha256': 'b' * 64}
    plan = long_run_plan(FASTCHAIN / 'rl5-recipe-a.toml', long_run_site(tmp_path))
    plan.update(resume_checkpoint=cp, resume_source=prior)
    plan['knobs']['hp_potion_mode'] = 'points'  # c_hp is off in this fixture
    frozen = json.loads((FASTCHAIN.parents[2] / plan['knobs']['frozen_learner_config'])
                        .read_text())
    gate = copy.deepcopy(frozen)
    old = {**copy.deepcopy(frozen), 'run': plan['site']['run_name']}
    old['segments']['warmup_artifact_id'] = 'f' * 64
    assert {'combat_end_kappa', 'advantage_norm'}.isdisjoint(gate['segments'])
    changes = {
        'segments.combat_end_kappa': {'old': 1.0, 'new': 0.5},
        'segments.advantage_norm': {'old': 'joint', 'new': 'by_combat'},
        'segments.dataset_rows': {'old': 4096, 'new': 8192},
        'loss.hp_advantage_coef': {'old': 0.003, 'new': 0.0},
        'loss.noncombat_log_barrier_coef': {'old': 0.02, 'new': 0.005},
    }
    plan['knobs'].update(advantage_norm='by_combat', combat_end_kappa=0.5,
                         declared_changes={'checkpoint': cp, 'changes': changes})
    fake_cp_peer(tmp_path, cp, old, producer=prior)
    facts = {**good_facts(plan), 'gate_learner_base': gate, 'frozen_recipe': frozen,
             **launch.resume_checkpoint_facts(plan, tmp_path)}
    results = preflight.checks(plan, facts)
    assert all(result.ok for result in results), preflight.report(results)
    assert launch.parse_resume_source(json.dumps(prior)) == prior
    assert 'FC_RESUME_SOURCE=' in launch.job_env(plan)
    result = preflight.check_resume(
        {**plan, 'resume_source': {**prior, 'source_revision': 'f' * 40}}, facts)
    assert not result.ok and 'producer does not match' in result.detail
    result = preflight.check_resume(
        {**plan, 'site': {**plan['site'], 'run_name': 'different'}}, facts)
    assert not result.ok and 'belongs to run' in result.detail
    config, _ = learner_config.learner_base(gate, frozen, plan['knobs'],
                                           {**RUN, 'resume_source': prior})
    assert config['resume_source'] == prior
    assert config['segments']['dataset_rows'] == 8192
    assert config['segments']['combat_end_kappa'] == 0.5
    assert config['segments']['advantage_norm'] == 'by_combat'
    assert config['loss']['hp_advantage_coef'] == 0.0
    assert config['loss']['noncombat_log_barrier_coef'] == 0.005
    for key, change, diagnostic in (
        ('segments.value_target', {'old': 'game', 'new': 'segment'}, 'combat_end_kappa'),
        ('segments.dataset_rows', {'old': 4096, 'new': 0}, 'invalid_segment_configuration'),
        ('loss.entropy_coef', {'old': 0.01, 'new': -1}, 'invalid_PPO_configuration'),
    ):
        plan['knobs']['declared_changes'] = {
            'checkpoint': cp, 'changes': {**changes, key: change}}
        for result in (preflight.check_frozen_recipe(plan, facts),
                       preflight.check_declared_changes(plan, facts)):
            assert not result.ok and diagnostic in result.detail, result.detail


def env_side_chain(tmp_path, gpu_polls=None, drain=False, drain_at=None, env_dies=True,
                   squeue_fails=(), gpu_files=(), scancel_rc=0, **sets):
    """A chain whose env array is gone right after the start while the GPU job runs (V6
    smoke), until `gpu_polls` squeue calls (None: until cancelled). STOP appears only when
    the GPU job ends; DRAIN / env-drain-at / GPU-side report files as given; squeue fails
    (None) on the calls numbered in `squeue_fails`."""
    chain, cluster = chain_for(tmp_path, [{}], **sets)
    calls, cancelled = [0], []
    launch_main = cluster.launch_main

    def launch(argv):
        code = launch_main(argv)
        run = tmp_path / f'run-{argv[1]}'
        for name in ('STOP', 'learner-report.json', 'gpu-rc'):
            if name not in gpu_files:
                (run / name).unlink()
        if drain:
            (run / 'DRAIN').write_text('1\n')
        if drain_at is not None:
            (run / 'env-drain-at').write_text(f'{drain_at(cluster.now):.0f}\n')
        if env_dies:
            cluster.alive.discard('101')
        return code

    def squeue(ids):
        calls[0] += 1
        if gpu_polls is not None and calls[0] > gpu_polls:
            cluster.alive.discard('100')
            write_outcome(tmp_path / 'run-lr1')
        if calls[0] in squeue_fails:
            return None
        return {i for i in cluster.alive if i in ids}

    def scancel(ids):
        cancelled.append(list(ids))
        if scancel_rc == 0:
            cluster.alive -= set(ids)
        return subprocess.CompletedProcess(['scancel', *ids], scancel_rc, '', 'boom')

    chain.launch_main, chain.squeue, chain.scancel = launch, squeue, scancel
    return chain, cluster, cancelled


def test_chain_stops_loudly_when_the_env_side_is_gone_while_the_gpu_job_runs(tmp_path):
    chain, cluster, cancelled = env_side_chain(tmp_path)
    start = cluster.now
    assert chain.run() == 1
    assert len(cluster.argvs) == 1  # the env array is never resubmitted, nothing resumed
    assert cancelled == [['100']]  # STOP first, the grace, then only what is still alive
    assert (tmp_path / 'run-lr1' / 'STOP').read_text().startswith(
        'service stop: env side lost: every env job (101)')
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['cause'].startswith('generation 0 ended env_lost: every env job (101)')
    assert 'GPU job 100' in final['cause'] and "cancelled ['100']" in final['cause']
    assert 'STILL ALIVE' not in final['cause'] and 'unknown' not in final['cause']
    # after the env grace (default 180 s = 3 polls of 60 s) and the stop grace (180 s)
    grace = chain.knobs['env_lost_grace_seconds']
    assert grace == 180 and chain.knobs['stop_grace_seconds'] == 180
    assert cluster.now - start >= grace + 180 + 30


def test_env_lost_stop_ends_without_scancel_when_the_gpu_job_obeys_stop(tmp_path):
    chain, cluster, cancelled = env_side_chain(tmp_path)
    squeue = chain.squeue

    def obeying(ids):  # the GPU job ends once STOP exists
        if (tmp_path / 'run-lr1' / 'STOP').exists():
            cluster.alive.discard('100')
        return squeue(ids)
    chain.squeue = obeying
    assert chain.run() == 1 and cancelled == []
    assert 'every job ended within 0 s' in chain.state['final']['cause']


def test_a_failed_squeue_is_never_read_as_env_gone(tmp_path):
    """Lesson 56: an unreadable squeue is no answer; it resets the env_lost timer."""
    # Polls 2, 4, 6... fail: the env side is never seen gone for 180 s in a row.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'flaky', gpu_polls=20,
                                               squeue_fails=set(range(2, 21, 2)))
    assert chain.run() == 0 and cancelled == []
    # squeue fails for a long stretch: never a stop.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'down', gpu_polls=20,
                                               squeue_fails=set(range(1, 20)))
    assert chain.run() == 0 and cancelled == []


def test_cancel_reports_a_failed_scancel_or_squeue_instead_of_cancelled(tmp_path):
    chain, cluster, cancelled = env_side_chain(tmp_path / 'rc', scancel_rc=1)
    assert chain.run() == 1
    assert 'SCANCEL FAILED' in chain.state['final']['cause']
    assert 'STILL ALIVE' in chain.state['final']['cause']
    chain, cluster, cancelled = env_side_chain(tmp_path / 'sq')
    squeue = chain.squeue

    def failing_after_scancel(ids):
        return None if cancelled else squeue(ids)
    chain.squeue = failing_after_scancel
    assert chain.run() == 1
    assert chain.state['final']['cause'].endswith(
        "cancelled ['100']; whether any job is still alive is unknown (squeue failed)")


def test_chain_waits_out_an_env_side_the_gpu_side_released_or_the_check_is_off(tmp_path):
    # DRAIN: the env side left on request; the GPU job ends normally later.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'drain', gpu_polls=10, drain=True)
    assert chain.run() == 0 and cancelled == []
    # STOP from the GPU side (e.g. a service failure) already asked them to leave.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'stop', gpu_polls=10,
                                               gpu_files=('STOP',))
    assert chain.run() == 0 and cancelled == []
    # The GPU side already reported (learner report, gpu-rc): the resume rules decide.
    for name in ('learner-report.json', 'gpu-rc'):
        chain, cluster, cancelled = env_side_chain(tmp_path / name, gpu_polls=10,
                                                   gpu_files=(name,))
        assert chain.run() == 0 and cancelled == [], name
    # A node may leave on its own inside the late-join window before env-drain-at.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'late', gpu_polls=10,
                                               drain_at=lambda now: now + 100)
    assert chain.run() == 0 and cancelled == []
    # 0 = off: the old behaviour (wait for the GPU job).
    chain, cluster, cancelled = env_side_chain(tmp_path / 'off', gpu_polls=10,
                                               env_lost_grace_seconds=0)
    assert chain.run() == 0 and cancelled == []
    # Env jobs alive: nothing to see.
    chain, cluster, cancelled = env_side_chain(tmp_path / 'alive', gpu_polls=10,
                                               env_dies=False)
    assert chain.run() == 0 and cancelled == [['101']]  # the usual end-of-GPU cleanup


def test_sigterm_leaves_the_chain_running_unsupervised_with_one_loud_line(tmp_path, capsys):
    """Lead 11-16: a login-node reboot or the logout cleanup sends SIGTERM; a 20 h run must
    not die of it. supervise exits 143 and says how to stop the chain; nothing is cancelled."""
    chain, cluster = eval_chain(tmp_path, SITE_BASELINES)
    chain.check = lambda cmd: subprocess.CompletedProcess(cmd, 0, '', '')
    cancelled, polls = [], [0]

    def squeue(ids):
        polls[0] += 1
        if polls[0] == 2:
            os.kill(os.getpid(), signal.SIGTERM)  # the handler raises here
        return {i for i in cluster.alive if i in ids}
    chain.squeue = squeue
    chain.scancel = lambda ids: cancelled.append(list(ids))
    chain.end_watcher = lambda pid: pytest.fail('a watcher was ended')
    before = signal.getsignal(signal.SIGTERM)
    assert chain.run() == 143
    assert cancelled == [] and cluster.alive == {'100', '101'}
    assert not (chain.dir / 'FINAL.json').exists()
    assert 'outcome' not in chain.state['generations'][0]
    err = capsys.readouterr().err
    assert 'supervise got SIGTERM: chain lr1 is now UNSUPERVISED' in err
    assert f'supervise.py stop lr1 --site {chain.args.site}' in err and '(#587)' in err
    assert chain.state['log'][-1]['kind'] == 'supervisor_signal'
    assert chain.state['eval_pids'] == {'a0': 7, 'a10': 7}  # what `stop` ends later
    assert signal.getsignal(signal.SIGTERM) == before  # handler restored


def stopped_chain(tmp_path, gpu_obeys=False):
    """A chain whose supervise is gone (SIGTERM) while its generation and both watchers,
    each with one live Slurm job, run on; then a fresh `supervise.py stop`."""
    chain, cluster = eval_chain(tmp_path, SITE_BASELINES)
    chain.check = lambda cmd: subprocess.CompletedProcess(cmd, 0, '', '')
    chain.squeue = lambda ids: (os.kill(os.getpid(), signal.SIGTERM)
                                or {i for i in cluster.alive if i in ids})
    assert chain.run() == 143
    for name, job in (('a0', '901'), ('a10', '902')):  # the watchers' own jobs
        (chain.dir / f'eval-{name}').mkdir(exist_ok=True)
        (chain.dir / f'eval-{name}' / 'state.json').write_text(json.dumps(
            {'evaluations': [{'stage': 'preparing', 'prepare_job': job},
                             {'stage': 'reported', 'evaluation_job': '800'},
                             {'stage': 'submitted',  # a batched round (#591)
                              'evaluation_jobs': {'evaluation-01': f'{job}1'}}]}))
    cluster.alive |= {'901', '902', '9011', '9021'}
    (tmp_path / 'run-lr1' / 'STOP').unlink()  # the fake wrote its ending at launch
    ended, cancelled = [], []

    def squeue(ids):
        if gpu_obeys and (tmp_path / 'run-lr1' / 'STOP').exists():
            cluster.alive -= {'100', '101'}  # the whole generation leaves on STOP
        return {i for i in cluster.alive if i in ids}

    def scancel(ids):
        cancelled.append(list(ids))
        cluster.alive -= set(ids)
        return subprocess.CompletedProcess(['scancel', *ids], 0, '', '')
    stopper = supervise.Chain(chain.args, clock=lambda: cluster.now, sleep=cluster.sleep,
                              squeue=squeue, scancel=scancel,
                              end_watcher=lambda pid: ended.append(pid) or f'pid {pid} ended')
    return stopper, cluster, ended, cancelled


def test_the_stop_command_ends_a_chain_without_a_live_supervise(tmp_path, capsys):
    stopper, cluster, ended, cancelled = stopped_chain(tmp_path)
    start = cluster.now
    assert stopper.stop() == 0
    # watchers (by recorded pid) and their live jobs first (800 is gone), then STOP, the
    # stop grace, then the generation's jobs (dependents first, GPU last)
    assert ended == [7, 7]
    assert cancelled == [['901', '9011', '902', '9021'], ['101'], ['100']]
    assert cluster.alive == set()
    assert cluster.now - start >= stopper.knobs['stop_grace_seconds']
    assert (tmp_path / 'run-lr1' / 'STOP').read_text() == \
        'service stop: operator stop (supervise.py stop)\n'
    assert (stopper.dir / 'STOP-REQUESTED').exists()
    report = json.loads((stopper.dir / 'stop-report.json').read_text())
    assert report['generation'] == 0 and report['generation_stop'].startswith('STOP written')
    assert "evaluation jobs ['901', '9011', '902', '9021'] cancelled" in report['watchers']
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == report
    # STOP obeyed: nothing of the generation is cancelled
    stopper, cluster, ended, cancelled = stopped_chain(tmp_path / 'obeys', gpu_obeys=True)
    assert stopper.stop() == 0 and cancelled == [['901', '9011', '902', '9021']]
    assert 'every job ended within 0 s' in json.loads(
        (stopper.dir / 'stop-report.json').read_text())['generation_stop']


def test_the_stop_command_exits_1_when_a_job_may_still_be_alive(tmp_path):
    stopper, cluster, ended, cancelled = stopped_chain(tmp_path)
    stopper.scancel = lambda ids: subprocess.CompletedProcess(['scancel'], 1, '', 'boom')
    assert stopper.stop() == 1
    report = json.loads((stopper.dir / 'stop-report.json').read_text())
    assert 'SCANCEL FAILED' in report['generation_stop'] and 'STILL ALIVE' in \
        report['generation_stop']
    assert any('SCANCEL rc 1' in line for line in report['watchers'])
    # squeue fails after the cancel: "unknown", never "every job ended" (delta review 3)
    stopper, cluster, ended, cancelled = stopped_chain(tmp_path / 'sq')
    squeue = stopper.squeue
    stopper.squeue = lambda ids: None if len(cancelled) > 1 else squeue(ids)
    assert stopper.stop() == 1
    assert json.loads((stopper.dir / 'stop-report.json').read_text())['generation_stop'] == (
        "STOP written; cancelled ['101', '100']; whether any job is still alive is unknown "
        "(squeue failed)")


def test_the_stop_command_cli_reads_the_chains_recorded_overrides(tmp_path, monkeypatch):
    chain, cluster = chain_for(tmp_path, [{}], stop_grace_seconds=40)
    chain.squeue = lambda ids: (os.kill(os.getpid(), signal.SIGTERM)
                                or {i for i in cluster.alive if i in ids})
    assert chain.run() == 143
    seen = {}

    def fake_stop(self):
        seen['grace'] = self.knobs['stop_grace_seconds']
        return 0
    monkeypatch.setattr(supervise.Chain, 'stop', fake_stop)
    assert supervise.main(['stop', 'lr1', '--site', str(chain.args.site)]) == 0
    assert seen == {'grace': 40}
    assert supervise.main(['stop', 'nochain', '--site', str(chain.args.site)]) == 0
    monkeypatch.undo()
    assert supervise.main(['stop', 'nochain', '--site', str(chain.args.site)]) == 2


def test_a_live_supervise_never_resumes_after_an_operator_stop(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    chain.launch_main = lambda argv: (cluster.launch_main(argv)  # stop comes in mid-run
                                      + (chain.dir / 'STOP-REQUESTED').write_text('1\n') * 0)
    assert chain.run() == 1 and len(cluster.argvs) == 1
    assert 'operator stop requested' in chain.state['final']['cause']


def test_sighup_never_cancels_the_run(tmp_path):
    """#586 review M1: an ssh drop (SIGHUP) must leave the Slurm jobs running. supervise
    keeps whatever SIGHUP does (default: it dies; under nohup: ignored)."""
    chain, cluster = chain_for(tmp_path, [{}])
    got, cancelled, polls = [], [], [0]
    before = signal.signal(signal.SIGHUP, lambda signum, frame: got.append(signum))
    squeue = cluster.squeue

    def hup_then_end(ids):
        polls[0] += 1
        if polls[0] == 1:
            os.kill(os.getpid(), signal.SIGHUP)
            return {i for i in cluster.alive if i in ids}  # GPU still running this poll
        return squeue(ids)
    chain.squeue = hup_then_end
    chain.scancel = lambda ids: cancelled.append(list(ids)) or cluster.scancel(ids)
    try:
        assert signal.SIGHUP not in chain.catch_signals()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        assert chain.run() == 0  # the chain went on to its normal end
    finally:
        signal.signal(signal.SIGHUP, before)
    assert got == [signal.SIGHUP] and not (tmp_path / 'run-lr1' / 'STOP').read_text().startswith(
        'service stop')
    assert cancelled == [['101']]  # only the usual end-of-GPU cleanup


def test_an_ignored_sigterm_stays_ignored(tmp_path):
    chain, _ = chain_for(tmp_path, [])
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        assert chain.catch_signals() == {}
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, before)


# ---------------- #603: training clock and seed streams ----------------

def chain_plan(generation=0, wall_left=None, train_left=None, **changes):
    k = knobs(**changes)
    left = wall_left if wall_left is not None else k['long_wall_seconds'] + 900
    target = k['train_target_seconds']
    chain = {'id': 'c-x', 'deadline_at': time.time() + left, 'generation': generation,
             'total_seconds': target or k['long_wall_seconds'], 'train_target_seconds': target,
             'train_left_seconds': (train_left if train_left is not None else target) or None,
             'seed_start': 0}
    return launch.build_plan('t1', k, run_profile.load_site(SITE), cards=3,
                             card_type='A100-40', layout_spec=None, env_cores=None, smoke=False,
                             probe_rows=[probe_row()], probe_only=True, long_run=True,
                             chain=chain)


def test_training_target_is_a_budget_without_a_deadline_and_preflight_checks_the_wall():
    # Default (no target): the deadline reaches the learner, no end reserve, <= 72000 s.
    plan = chain_plan()
    env = launch.job_env(plan).splitlines()
    assert plan['end_reserve_seconds'] == 0 and plan['wall_seconds'] == 72000
    assert f"export FC_CHAIN_DEADLINE={plan['chain']['deadline_at']}" in env
    assert plan['driver_steady_seconds'] == plan['knobs']['driver_steady_seconds']
    assert by_name([preflight.check_training_clock(plan)])['training_clock'].ok
    over = chain_plan(long_wall_seconds=650000)
    assert not preflight.check_training_clock(over).ok  # no target: the 1-week budget cap holds
    week = chain_plan(long_wall_seconds=691200, train_target_seconds=604800)
    assert preflight.check_training_clock(week).ok and week['wall_seconds'] == 604800
    # A 20 h target in a 23 h chain wall: no deadline; the job asks for the training left
    # (#604 M1) plus the end reserve, not the whole wall left.
    target = chain_plan(long_wall_seconds=82800, train_target_seconds=72000)
    assert target['end_reserve_seconds'] == 600 and target['wall_seconds'] == 72000
    assert target['chain_wall_left_seconds'] == 82800
    assert target['gpu_minutes'] == chain_plan()['gpu_minutes'] + 10
    assert "export FC_CHAIN_DEADLINE=''" in launch.job_env(target).splitlines()
    result = preflight.check_training_clock(target)
    assert result.ok and not result.warn and 'no absolute deadline' in result.detail
    assert by_name([preflight.check_time_limits(target)])['time_limits'].ok
    # A resume with 5000 s of training left asks for 5000 s; drivers live that long.
    resumed = chain_plan(generation=1, wall_left=40000, train_left=5000,
                         long_wall_seconds=82800, train_target_seconds=72000)
    assert resumed['wall_seconds'] == 5000
    # Generation 0 whose wall cannot hold the target: refused; a later one with less wall
    # left than training left: a warning.
    short = chain_plan(long_wall_seconds=60000, train_target_seconds=72000)
    assert not preflight.check_training_clock(short).ok
    later = chain_plan(generation=1, wall_left=30000, train_left=40000,
                       long_wall_seconds=82800, train_target_seconds=72000)
    result = preflight.check_training_clock(later)
    assert result.ok and result.warn and later['wall_seconds'] in (29999, 30000)
    # A target needs a chain.
    plain = plan_for(long_run=True, train_target_seconds=3600)
    assert not preflight.check_training_clock(plain).ok


def test_driver_steady_time_follows_a_targeted_generation_wall():
    """#604 S1: drivers outlive a targeted generation's wall without editing the knob;
    without a target a too-short knob is still refused loudly."""
    plan = chain_plan(long_wall_seconds=82800, train_target_seconds=72000,
                      driver_steady_seconds=600)
    assert plan['driver_steady_seconds'] == 72000
    assert 'export FC_DRIVER_STEADY_SECONDS=72000' in launch.job_env(plan).splitlines()[-40:]
    assert 'env drivers end' not in preflight.check_time_limits(plan).detail
    plain = chain_plan(driver_steady_seconds=600)
    result = preflight.check_time_limits(plain)
    assert not result.ok and 'env drivers end by design' in result.detail


def roles_function(name):
    import ast
    tree = ast.parse((FASTCHAIN / 'roles.py').read_text())
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == name)
             or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id == 'LEARNER_DRAIN_RESERVE_SECONDS')]
    space = {'Any': object}
    exec(compile(ast.Module(nodes, []), 'roles.py', 'exec'), space)
    return space[name]


@pytest.mark.parametrize('wall,deadline_at', [(3600, None), (72000, None), (3000, 1000 + 2000)])
def test_services_drain_at_or_before_the_learner_window_end(wall, deadline_at):
    """#604 M1: the services drain from the learner's own window (learner.ready), not the
    job's FC_WALL: a target that ends hours before the wall drains them with it."""
    drain_at = roles_function('service_drain_at')
    k = knobs()
    ready = {'generation': 'g', 'at': 1000.0, 'wall_seconds': wall, 'deadline_at': deadline_at}
    # the learner's window starts at or after learner.ready
    learner_end = ready['at'] + wall
    if deadline_at is not None:
        learner_end = min(learner_end, deadline_at - 600)
    at = drain_at(ready, k['drain_seconds'])
    assert at == learner_end - k['drain_seconds'] and at <= learner_end
    roles = (FASTCHAIN / 'roles.py').read_text()
    assert '"wall_seconds": owner.config.wall_seconds' in roles
    assert 'FC_WALL"]) - float(K["drain_seconds"])' not in roles


def test_learner_window_with_a_target_carries_no_deadline():
    fresh = learner_config.window('c-x', 72000, None, None, None)
    assert fresh['deadline_at'] is None and fresh['operating_budget']['total_seconds'] == 72000
    other = learner_config.window('c-x', 72000, None, 'cp1',
                                  {'operating_budget': {'id': 'c-old'}, 'deadline_at': None})
    assert other['deadline_at'] is None
    assert other['operating_budget_parent']['checkpoint_artifact_id'] == 'cp1'


def report_with_clock(chain_training, budget):
    def write(run):
        report = json.loads((run / 'learner-report.json').read_text())
        report['clock'] = {'training_seconds': 100.0, 'wall_seconds': 130.0,
                           'chain_training_seconds': chain_training,
                           'chain_training_budget_seconds': budget}
        (run / 'learner-report.json').write_text(json.dumps(report))
    return write


@pytest.mark.parametrize('trained,reached', [(3590.0, True), (3000.0, False)])
def test_chain_final_record_states_training_and_wall_seconds(tmp_path, trained, reached):
    chain, cluster = chain_for(tmp_path, [{}], train_target_seconds='3600',
                               long_wall_seconds='7200')
    launch_main = cluster.launch_main

    def launch_with_clock(argv):
        code = launch_main(argv)
        report_with_clock(trained, 3600)(tmp_path / f'run-{argv[1]}')
        return code
    chain.launch_main = launch_with_clock
    assert chain.run() == 0
    facts = json.loads((tmp_path / 'chain-lr1' / 'chain-0.json').read_text())
    assert facts['total_seconds'] == 3600 and facts['train_target_seconds'] == 3600
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    clock = final['clock']
    assert clock['training_seconds'] == trained and clock['train_target_seconds'] == 3600
    assert clock['train_target_reached'] is reached and clock['wall_limit_seconds'] == 7200
    assert clock['wall_seconds'] >= 0
    assert ('target reached' if reached else 'TARGET NOT REACHED') in final['cause']


def test_readout_states_the_generation_and_chain_clock(tmp_path):
    run = tmp_path / 'run-t1'
    write_run(run)
    write_record_inputs(run)
    (run / 'learner-report.json').write_text(json.dumps({'failure': None, 'summary': None}))
    report_with_clock(3590.0, 3600)(run)
    text = readout.render(readout.build(run, 1200))
    assert 'clock: training 100 s, wall 130 s this generation; chain training 3590 of ' \
        '3600 s budget' in text


def test_seed_streams_are_disjoint_per_driver_and_preflight_warns_on_a_wrap():
    plan = chain_plan()
    drivers = launch.drivers_per_node(plan['knobs'])
    assert plan['seed_stride'] == plan['env_nodes_max'] * drivers and plan['seed_start'] == 0
    assert 'FC_SEED_START=0' in launch.job_env(plan)
    env_sh = (FASTCHAIN / 'env.sh').read_text()
    assert '--seed-offset $(( FC_SEED_START + NODEIDX * P + p - 1 )) --seed-stride ' \
        '$SEED_STRIDE' in env_sh and 'SEED_STRIDE=$(( FC_ENV_NODES * P ))' in env_sh
    facts = good_facts(plan)
    result = preflight.check_seeds(plan, facts)
    assert result.ok and not result.warn
    games = math.ceil(plan['knobs']['long_wall_seconds'] / 3600 * 300)
    assert f'reach line {games * plan["seed_stride"]}' in result.detail
    small = preflight.check_seeds(plan, {**facts, 'seeds_file_count': 1000})
    assert small.ok and small.warn and 'WILL WRAP' in small.detail
    assert not preflight.check_seeds(plan, {**facts, 'seeds_file_count': None}).ok


def test_a_resumed_generation_starts_its_seed_streams_past_the_earlier_ones(tmp_path):
    chain, cluster = chain_for(tmp_path, [FENCE, FENCE, {}])
    assert chain.run() == 0
    starts = [json.loads((tmp_path / 'chain-lr1' / f'chain-{n}.json').read_text())['seed_start']
              for n in range(3)]
    subs = [g['submitted_at'] for g in chain.state['generations']]
    rate = chain.knobs['seed_games_per_driver_hour']
    assert starts[0] == 0
    for n in (1, 2):
        rounds = math.ceil((subs[n] - subs[n - 1]) / 3600 * rate)
        assert rounds > 0 and starts[n] == starts[n - 1] + rounds * 180
    # A previous generation without its plan.json: refused, never a guessed start.
    (tmp_path / 'run-lr1-r2' / 'plan.json').unlink()
    assert 'seed stream is unknown' in chain.submit(3, None)


def test_env_driver_takes_its_strided_stream_and_counts_a_wrap(tmp_path):
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    out = tmp_path / 'out'
    try:
        done = run_driver(world, out, admit.path, '--exploration-ladder', LADDER_JSON, '--arm',
                          'hot', '--replay-k', '1', '--seed-stride', '7', seed_offset=1990)
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    opens = [json.loads(line) for line in (out / 'opens.jsonl').read_text().splitlines()]
    assert len(opens) > 3
    assert [o['seed'] for o in opens] == [f'S{(1990 + 7 * i) % 2000}' for i in range(len(opens))]
    stream = json.loads((out / 'summary.json').read_text())['seed_stream']
    assert stream['offset'] == 1990 and stream['stride'] == 7 and stream['file_seeds'] == 2000
    assert stream['taken'] >= len(opens) and stream['wrapped'] == stream['taken'] - 2
    wraps = [r for r in readout.jsonl(out / 'driver.jsonl') if r['event'] == 'seed_stream_wrapped']
    assert wraps == [{**wraps[0], 'index': 2004, 'file_seeds': 2000}]


def test_a_resumed_target_generation_gets_the_target_budget_and_the_training_left(
        tmp_path, monkeypatch):
    """#604 S3: generation r1 of a target chain gets the target as its budget, no deadline,
    and a job sized to target - consumed of the CP it restores."""
    chain, cluster = chain_for(tmp_path, [FENCE, {}], train_target_seconds='3600',
                               long_wall_seconds='7200')
    configs = {'cp-lr1': {'operating_budget': {'id': 'c-lr1', 'total_seconds': 3600,
                                               'consumed_seconds': 1000.0},
                          'deadline_at': None}}
    monkeypatch.setattr(launch, 'checkpoint_config', lambda peer, cp: configs[cp])
    assert chain.run() == 0
    first, second = (json.loads((tmp_path / 'chain-lr1' / f'chain-{n}.json').read_text())
                     for n in (0, 1))
    assert first['train_left_seconds'] == 3600 and first['total_seconds'] == 3600
    assert second['train_left_seconds'] == 2600 and second['total_seconds'] == 3600
    second['deadline_at'] = time.time() + 6000  # the wall left at submission
    plan = launch.build_plan('t1', knobs(train_target_seconds=3600, long_wall_seconds=7200),
                             run_profile.load_site(SITE), cards=3, card_type='A100-40',
                             layout_spec=None, env_cores=None, smoke=False,
                             probe_rows=[probe_row()], probe_only=True, long_run=True,
                             chain=second)
    env = launch.job_env(plan).splitlines()
    assert plan['wall_seconds'] == 2600 and 'export FC_WALL=2600' in env
    assert "export FC_CHAIN_DEADLINE=''" in env and 'export FC_CHAIN_TOTAL_SECONDS=3600' in env
    # the learner inherits the CP's budget (consumed 1000) and no deadline
    window = learner_config.window('c-lr1', 3600, None, 'cp-lr1', configs['cp-lr1'])
    assert window == {'operating_budget': None, 'operating_budget_parent': None,
                      'deadline_at': None}
    # a CP of another window counts from 0 (it opens a new one)
    configs['cp-old'] = {'operating_budget': {'id': 'c-old', 'consumed_seconds': 500.0}}
    assert chain.checkpoint_consumed('cp-old') == 0 and chain.checkpoint_consumed(None) == 0


def test_seed_streams_overlap_is_said_and_counted_never_a_stop(tmp_path, capsys):
    """#604 S2: a previous driver that took more seeds than the rounds the next start
    skips is reported loudly and counted; the chain goes on."""
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    launch_main = cluster.launch_main

    def launch_with_drivers(argv):
        code = launch_main(argv)
        run = tmp_path / f'run-{argv[1]}'
        for p, taken in (('p1', 10_000_000), ('p2', 1)):
            out = run / 'env-n0-77' / p
            out.mkdir(parents=True)
            (out / 'summary.json').write_text(json.dumps({'seed_stream': {'taken': taken}}))
        return code
    chain.launch_main = launch_with_drivers
    assert chain.run() == 0
    notes = [e for e in chain.state['log'] if e['kind'] == 'seed_streams_overlap']
    assert len(notes) == 1 and notes[0]['drivers_over'] == 1 and notes[0]['drivers_read'] == 2
    assert notes[0]['max_taken'] == 10_000_000
    assert 'SEED STREAMS OVERLAP' in capsys.readouterr().err
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['ok'] and final['seed_overlaps'] == 1


def test_preflight_refuses_a_gpu_core_request_larger_than_one_node(tmp_path):
    """#607: service_cores + rank_cores x ranks against the site's node_cores."""
    two = plan_for(cards=2)
    assert two['placement']['gpu_cores'] == 32  # profile default 16 + 16
    assert two['env_cores_max'] == 256 and preflight.check_cores(two).ok
    small = {**two, 'gpu_node_cores': 32}
    assert preflight.check_gpu_node_cores(small).ok
    old = plan_for(cards=2, service_cores=30)
    result = preflight.check_gpu_node_cores({**old, 'gpu_node_cores': 32})
    assert not result.ok and '46 cores' in result.detail and '32 cores' in result.detail
    assert not by_name(preflight.checks({**old, 'gpu_node_cores': 32},
                                        good_facts(old)))['gpu_node_cores'].ok
    three = plan_for(cards=3)
    assert three['gpu_node_cores'] == 64 and preflight.check_gpu_node_cores(three).ok
    assert not preflight.check_gpu_node_cores({**three, 'gpu_node_cores': 32}).ok
    # a card type without node_cores cannot be checked: refused, never passed
    site = tmp_path / 'site.toml'
    site.write_text(SITE.read_text().replace('node_cores = 64\n', '', 1))
    plain = launch.build_plan('t1', knobs(), run_profile.load_site(site), cards=2,
                              card_type='A100-40', layout_spec=None, env_cores=None,
                              smoke=False, probe_rows=[probe_row()], probe_only=True)
    missing = preflight.check_gpu_node_cores(plain)
    assert not missing.ok and 'no node_cores' in missing.detail
    assert 'add `node_cores = N`' in missing.detail and 'site.gpu_types."A100-40"' in missing.detail
    site.write_text(SITE.read_text().replace('node_cores = 64', 'node_cores = "64"', 1))
    with pytest.raises(run_profile.ProfileError, match='node_cores: expected int'):
        run_profile.load_site(site)


KILLED = {'report': False, 'rc': 143, 'stop': 'gpu job end'}  # signal exit, no report


@pytest.mark.parametrize('ending', [FENCE, KILLED], ids=['fence', 'killed_no_report'])
def test_a_target_chain_whose_generation_died_after_the_last_cp_ends_target_reached(
        tmp_path, monkeypatch, ending):
    """#610: the training left after the last CP is below min_generation_seconds: the
    chain ends ok and submits nothing more; "reached" only within the tolerance, and
    FINAL's clock carries the CP's count, agreeing with the cause."""
    chain, cluster = chain_for(tmp_path, [ending, {}], train_target_seconds='3600',
                               long_wall_seconds='7200')
    consumed = {'value': 3570.0}
    monkeypatch.setattr(launch, 'checkpoint_config', lambda peer, cp: {
        'operating_budget': {'id': 'c-lr1', 'consumed_seconds': consumed['value']}})
    assert chain.run() == 0
    assert len(cluster.argvs) == 1
    assert chain.state['generations'][0]['outcome']['kind'] == 'resumable'
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['ok'] and final['cause'].startswith('training target reached at CP cp-lr1')
    assert '3570 of 3600 s trained, 30 s left < min_generation_seconds 1800' in final['cause']
    assert 'also:' not in final['cause']
    assert final['clock']['training_seconds'] == 3570.0
    assert final['clock']['train_target_reached'] is True
    assert final['clock']['train_left_seconds'] == 30
    # short of the target by more than the tolerance: an honest "target end", reached False
    consumed['value'] = 3000.0
    chain, cluster = chain_for(tmp_path / 'short', [ending, {}],
                               train_target_seconds='3600', long_wall_seconds='7200')
    assert chain.run() == 0 and len(cluster.argvs) == 1
    final = json.loads((tmp_path / 'short' / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['ok'] and final['cause'].startswith('training target end at CP cp-lr1: '
                                                     '3000 of 3600 s trained, 600 s left')
    assert final['clock']['train_target_reached'] is False
    assert final['clock']['train_left_seconds'] == 600
    # another refusal also applies: kept in the cause
    chain, cluster = chain_for(tmp_path / 'stop', [ending, {}],
                               train_target_seconds='3600', long_wall_seconds='7200')
    refuse = chain.refuse_resume
    chain.refuse_resume = lambda: refuse() or 'operator stop requested (test)'
    assert chain.run() == 0 and len(cluster.argvs) == 1
    assert chain.state['final']['cause'].endswith('; also: operator stop requested (test)')
    # more training left than a generation's minimum: resumed as before
    consumed['value'] = 1000.0
    chain, cluster = chain_for(tmp_path / 'b', [ending, {}], train_target_seconds='3600',
                               long_wall_seconds='7200')
    assert chain.run() == 0 and len(cluster.argvs) == 2


def test_an_unreadable_driver_summary_never_stops_the_seed_overlap_check(tmp_path, capsys):
    """#610: a half-written summary.json is skipped and counted; the chain goes on."""
    chain, cluster = chain_for(tmp_path, [FENCE, {}])
    launch_main = cluster.launch_main

    def launch_with_drivers(argv):
        code = launch_main(argv)
        run = tmp_path / f'run-{argv[1]}'
        for p, text in (('p1', json.dumps({'seed_stream': {'taken': 10_000_000}})),
                        ('p2', '{"seed_stream": {"tak'), ('p3', '[]')):
            out = run / 'env-n0-77' / p
            out.mkdir(parents=True)
            (out / 'summary.json').write_text(text)
        return code
    chain.launch_main = launch_with_drivers
    assert chain.run() == 0 and len(cluster.argvs) == 2
    notes = [e for e in chain.state['log'] if e['kind'] == 'seed_streams_overlap']
    assert len(notes) == 1 and notes[0]['drivers_read'] == 1
    assert notes[0]['drivers_unreadable'] == 2
    err = capsys.readouterr().err
    assert '1 of 1 drivers read, 2 summary.json unreadable (skipped)' in err
    final = json.loads((tmp_path / 'chain-lr1' / 'FINAL.json').read_text())
    assert final['seed_overlaps'] == 1 and final['seed_summaries_unreadable'] == 2
    # no overlap but unreadable files: said, still never a stop
    chain, cluster = chain_for(tmp_path / 'b', [FENCE, {}])
    launch_main_b = cluster.launch_main

    def launch_broken(argv):
        code = launch_main_b(argv)
        out = tmp_path / 'b' / f'run-{argv[1]}' / 'env-n0-77' / 'p1'
        out.mkdir(parents=True)
        (out / 'summary.json').write_text('{')
        return code
    chain.launch_main = launch_broken
    assert chain.run() == 0
    assert [e['drivers_unreadable'] for e in chain.state['log']
            if e['kind'] == 'seed_streams_unread'] == [1]
    assert 'the skipped drivers are not checked' in capsys.readouterr().err


# ---------------- first RL5 long run: profile overlays and frozen recipe ----------------

LONG_RUN = FASTCHAIN / 'rl5-long-run-1.toml'
HW_CHECK = FASTCHAIN / 'rl5-long-run-1-hwcheck.toml'
LONG_FROZEN = json.loads(
    (Path(__file__).resolve().parents[1] / 'configs/rl5-long-run-1.json').read_text())


def long_run_site(tmp_path, node_cores=32):
    """The example site with GPU nodes of `node_cores` cores and an evaluation node class."""
    text = SITE.read_text().replace('node_cores = 64', f'node_cores = {node_cores}')
    text = text.replace('\n[site]\n', '\n[site]\neval_constraint = "FAST-NODE-FEATURE"\n', 1)
    path = tmp_path / 'site.toml'
    path.write_text(text)
    return run_profile.load_site(path)


def long_run_gate():
    """A gate learner-base.json as the V6 smokes had it: the V5 gate (levers off, the four
    LossConfig-default loss keys, no explore_ratio_floor) with c_hp 0.003 / all_combats and
    segments.value_target game / capacity_victim hash; kl_stop_scope, value_config_input and
    arm_policy_update come from their knobs."""
    base = copy.deepcopy(LONG_FROZEN)
    for key in ('prepared_compile', 'prepared_kernels', 'prepared_bucket_rows'):
        base['performance'].pop(key)
    base.update({'max_versions': 100000, 'peer': {'kind': 'archive'}})
    base['segments']['warmup_artifact_id'] = 'f' * 64
    del base['segments']['kl_stop_scope']
    del base['segments']['value_config_input']
    del base['loss']['arm_policy_update']
    del base['loss']['explore_ratio_floor']  # filled from the frozen recipe
    return base


def long_run_plan(profile, site, generation=0, train_left=None, wall_left=None):
    k = run_profile.values(run_profile.load_profile(profile))
    chain = {'id': 'c-lr',
             'deadline_at': time.time() + (wall_left or k['long_wall_seconds']),
             'generation': generation, 'total_seconds': k['train_target_seconds'],
             'train_target_seconds': k['train_target_seconds'],
             'train_left_seconds': train_left or k['train_target_seconds'], 'seed_start': 0}
    return launch.build_plan('lr', k, site, cards=2, card_type='A100-40', layout_spec=None,
                             env_cores=None, smoke=False, probe_rows=[probe_row()],
                             long_run=True, chain=chain)


@pytest.mark.parametrize('profile', [LONG_RUN, HW_CHECK])
def test_long_run_profiles_pass_validation_and_preflight_on_a_32_core_gpu_node(
        tmp_path, profile):
    site = long_run_site(tmp_path)
    plan = long_run_plan(profile, site)
    k = plan['knobs']
    assert plan['knobs']['frozen_learner_config'] == 'python/configs/rl5-long-run-1.json'
    assert plan['name'].startswith('2卡') and plan['placement']['gpu_cores'] == 32
    assert plan['env_cores_max'] == 256 and plan['prep_hosts'] == 8
    facts = {**good_facts(plan), 'frozen_recipe': LONG_FROZEN,
             'gate_learner_base': long_run_gate()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert 'loss.explore_ratio_floor' in results['frozen_recipe'].detail  # filled, not gated
    assert results['hp_score'].detail.startswith('c_hp 0.003, scope all_combats')
    assert not results['evaluation_jobs'].warn
    # the learner config this run writes carries the decided recipe
    learner, _ = learner_config.learner_base(long_run_gate(), LONG_FROZEN, k, {
        'run_name': 'r', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
        'device': 'cuda', 'generation': '-', 'warmup_artifact_id': None,
        'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': None})
    loss, segments = learner['loss'], learner['segments']
    assert (learner['lr'], segments['head_lr'], loss['entropy_coef'], loss['clip']) == \
        (0.000113, 0.0001, 0.01, 0.2)
    assert (segments['target_kl'], segments['kl_stop_scope'], segments['gae_lambda']) == \
        (0.03, 'control', 0.99)
    assert (segments['value_target'], segments['capacity_victim']) == ('game', 'hash')
    assert (segments['dataset_rows'], segments['minibatches'], segments['epochs']) == \
        (4096, 4, 1)
    assert 'lr_warmup_steps' not in segments
    assert (loss['hp_advantage_coef'], loss['hp_advantage_scope'],
            loss['explore_ratio_floor']) == (0.003, 'all_combats', 0.0)
    # the unified recipe (11-20 comparison group A)
    assert (loss['arm_policy_update'], segments['value_config_input']) == ('own', True)
    ladder = {arm: (spec['share'], spec['combat']['temperature'],
                    spec['noncombat']['temperature'], spec['combat']['uniform_mix'],
                    spec['noncombat']['uniform_mix'])
              for arm, spec in k['exploration_ladder'].items()}
    assert ladder == {'control': (0.40, 1.0, 1.0, 0.0, 0.0), 'cold': (0.10, 0.5, 0.5, 0.0, 0.0),
                      'cool': (0.10, 0.7, 0.7, 0.0, 0.0), 'nc16': (0.15, 1.0, 1.6, 0.0, 0.0),
                      'nc25': (0.15, 1.0, 2.5, 0.0, 0.0), 'both13': (0.10, 1.3, 1.3, 0.0, 0.0)}
    assert k['sampling_temperature_min'] == 0.5 and k['resume_max_total'] == 6
    assert k['ascension_mix'] == {'0': 1.0} and k['replay_k'] == 1
    assert k['save_starts']['share'] == 0.5
    assert k['eval_seeds'] == (100 if profile == HW_CHECK else 300)
    assert k['eval_batch_seeds'] == 100
    # review of #630: fast_eval.check_manifest needs the manifest's suite_id = --suite
    # (empty = the A0 100 id), which the watcher passes only when eval_suite is set
    from stpd.evaluation import suites
    assert k['eval_suite'] == ('' if profile == HW_CHECK else suites.RL5_A0_CURVE_300_SUITE_ID)
    # the diagnostics cadence the 11-20 comparison ran on hardware (not the base's 512)
    assert k['diagnostics_every'] == 128 and learner['segments']['diagnostics_every'] == 128
    assert k['hp_combat_weights'] == {'normal': 1.0, 'elite': 1.0, 'boss': 0.3}
    assert k['hp_potion_mode'] == 'value_head_neutral'
    assert all(k[name] > 0 for name in ('checkpoint_keep_newest', 'model_keep_newest',
                                        'learner_local_keep_models',
                                        'learner_local_keep_checkpoints'))
    # one GPU node of fewer cores refuses the same plan
    small = long_run_plan(profile, long_run_site(tmp_path, node_cores=24))
    assert not preflight.check_gpu_node_cores(small).ok
    # the gate keeps a loss key it has: a gate copy at floor 0 passes, one carrying the old
    # 0.3 is refused by A9 (with own: one line, not a traceback), never run at 0.3
    zero = long_run_gate()
    zero['loss']['explore_ratio_floor'] = 0.0
    assert preflight.check_frozen_recipe(plan, {'frozen_recipe': LONG_FROZEN,
                                                'gate_learner_base': zero}).ok
    old = long_run_gate()
    old['loss']['explore_ratio_floor'] = 0.3
    refused = preflight.check_frozen_recipe(plan, {'frozen_recipe': LONG_FROZEN,
                                                   'gate_learner_base': old})
    assert not refused.ok
    assert 'loss.explore_ratio_floor = 0.3' in refused.detail
    # another refusal of the same build (a declared floor > 0 with own, gate at 0) is
    # reported as it is, without the gate-floor note
    declared = copy.deepcopy(plan)
    declared['knobs']['declared_changes'] = {'checkpoint': 'c' * 64, 'changes': {
        'loss.explore_ratio_floor': {'old': 0.0, 'new': 0.3}}}
    other = preflight.check_frozen_recipe(declared, {'frozen_recipe': LONG_FROZEN,
                                                     'gate_learner_base': zero})
    assert not other.ok and 'own refuses' in other.detail
    assert 'gate learner-base.json' not in other.detail


def test_long_run_overlays_differ_only_in_their_listed_knobs():
    base = run_profile.values(run_profile.load_profile(PROFILE))
    long = run_profile.values(run_profile.load_profile(LONG_RUN))
    check = run_profile.values(run_profile.load_profile(HW_CHECK))
    listed = set(tomllib.loads(LONG_RUN.read_text())['knobs'])
    assert {n for n in base if base[n] != long[n]} == listed
    assert {n for n in long if long[n] != check[n]} == {
        'train_target_seconds', 'long_wall_seconds', 'eval_a10_seeds',
        'eval_interval_seconds', 'min_generation_seconds', 'checkpoint_keep_newest',
        'env_wait_seconds', 'prep_pending_max_seconds', 'prep_lead_seconds',
        'remote_prepare_wait_seconds', 'eval_seeds', 'eval_suite'}
    # #614: the check keeps the long run's cap and explicit wall (same evaluation path) and
    # its 100-seed A0 round: a decision round, paired per seed (fast_eval DECISION_GAMES)
    assert check['eval_episode_seconds'] == long['eval_episode_seconds'] == 3600
    assert check['eval_wall_seconds'] == long['eval_wall_seconds'] == 17000
    assert check['eval_seeds'] == 100
    # one resume can start; >= 4 CPs at 300 s so keep-newest 3 deletes one; at least one
    # evaluation round while training runs (every job <= 60 min: the next test)
    assert check['train_target_seconds'] <= 1800 and check['min_generation_seconds'] == 600
    assert check['min_generation_seconds'] < check['train_target_seconds']
    assert check['train_target_seconds'] // LONG_FROZEN['segments']['checkpoint_seconds'] \
        > check['checkpoint_keep_newest'] >= 2 and check['checkpoint_seconds'] == 0
    assert check['eval_interval_seconds'] < check['train_target_seconds']
    # the frozen recipe differs from rl5.json only in the decided keys (and the four
    # LossConfig defaults the V5-era gate carries)
    # every rl5.json key is there, two of them changed (the floor is 0 in both)
    assert [line.split(':')[0] for line in learner_config.recipe_drift(LONG_FROZEN, FROZEN)] \
        == ['loss.hp_advantage_coef', 'loss.hp_advantage_scope']
    assert sorted(learner_config.recipe_drift(FROZEN, LONG_FROZEN)) == sorted([
        "loss.hp_advantage_coef: frozen 0.003, effective 0.0",
        "loss.hp_advantage_scope: frozen 'all_combats', effective 'combat_ticket'",
        "loss.arm_policy_update: frozen 'own', effective '<missing>'",
        "loss.kl_coef: frozen 0.02, effective '<missing>'",
        "loss.anchor_coef: frozen 0.5, effective '<missing>'",
        "loss.rho_max: frozen 1.0, effective '<missing>'",
        "loss.gradient_diagnostics: frozen False, effective '<missing>'",
        "segments.value_target: frozen 'game', effective '<missing>'",
        "segments.capacity_victim: frozen 'hash', effective '<missing>'",
        "segments.kl_stop_scope: frozen 'control', effective '<missing>'",
        "segments.value_config_input: frozen True, effective '<missing>'"])


def test_hwcheck_jobs_fit_a_60_minute_partition_and_the_long_run_a_24_hour_one(tmp_path):
    """Generation 0 asks the most (a resumed generation asks less training): every job of the
    check fits a 60 min partition; the long run's fit 24 h, never 60 min (preflight)."""
    site = long_run_site(tmp_path)
    check = long_run_plan(HW_CHECK, site)
    times = {role: check[f'{role}_minutes'] for role in ('gpu', 'prep', 'env')}
    assert times == {'gpu': 43, 'prep': 60, 'env': 53}
    assert all(minutes <= 60 for minutes in times.values())
    # review #619 S5: the resumed generation (operator scancel after the 2nd CP at ~600 s,
    # ~900 s training left, the window partly spent) asks less, never more
    resumed = long_run_plan(HW_CHECK, site, generation=1, train_left=900, wall_left=4800)
    again = {role: resumed[f'{role}_minutes'] for role in ('gpu', 'prep', 'env')}
    assert all(again[role] <= times[role] <= 60 for role in times), again
    capped = copy.deepcopy(check)
    capped['partition_max_minutes'] = {'gpu': 60, 'env': 60, 'prep': 60}
    assert preflight.check_time_limits(capped).ok, preflight.check_time_limits(capped).detail
    long = long_run_plan(LONG_RUN, site)
    assert {role: long[f'{role}_minutes'] for role in ('gpu', 'prep', 'env')} == \
        {'gpu': 1220, 'prep': 1340, 'env': 1255}
    long['partition_max_minutes'] = {'gpu': 1440, 'env': 1440, 'prep': 1440}
    assert preflight.check_time_limits(long).ok
    long['partition_max_minutes'] = {'gpu': 1440, 'env': 60, 'prep': 60}
    detail = preflight.check_time_limits(long).detail
    assert 'env job needs 1255 min > partition limit 60' in detail
    assert 'prep job needs 1340 min > partition limit 60' in detail


def test_profile_overlay_rules(tmp_path):
    (tmp_path / 'base.toml').write_text(PROFILE.read_text())
    overlay = tmp_path / 'o.toml'

    def write(base, knobs):
        overlay.write_text(f'schema = "{run_profile.SCHEMA}"\nbase = "{base}"\n[knobs]\n{knobs}')

    write('base.toml', 'replay_k = { value = 2, default = 1, why = "w", measured = "m" }\n')
    assert run_profile.values(run_profile.load_profile(overlay))['replay_k'] == 2
    assert run_profile.profile_files(overlay) == [overlay, (tmp_path / 'base.toml').resolve()]
    digest = run_profile.profile_digest(overlay)
    (tmp_path / 'base.toml').write_text(PROFILE.read_text() + '\n')
    assert run_profile.profile_digest(overlay) != digest  # a base change is a profile change
    assert run_profile.profile_digest(PROFILE) == hashlib.sha256(PROFILE.read_bytes()).hexdigest()
    write('base.toml', 'replay_k = { value = 1, default = 1, why = "w", measured = "m" }\n')
    with pytest.raises(run_profile.ProfileError, match='repeats its base value for replay_k'):
        run_profile.load_profile(overlay)
    # default must be the base's value (review of #616, M1)
    write('base.toml', 'replay_k = { value = 2, default = 7, why = "w", measured = "m" }\n')
    with pytest.raises(run_profile.ProfileError,
                       match='overlay default is not its base value for replay_k'):
        run_profile.load_profile(overlay)
    write('base.toml', 'replay_k = { value = 2, default = 1 }\n')
    with pytest.raises(run_profile.ProfileError, match='replay_k: needs exactly'):
        run_profile.load_profile(overlay)
    write('base.toml', 'no_such = { value = 2, default = 1, why = "w", measured = "m" }\n')
    with pytest.raises(run_profile.ProfileError, match='no_such: unknown knob'):
        run_profile.load_profile(overlay)
    write('o.toml', '')
    with pytest.raises(run_profile.ProfileError, match='cycle'):
        run_profile.load_profile(overlay)
    # a missing or unparsable base is one line, not a traceback (review of #616, S4)
    write('gone.toml', '')
    with pytest.raises(run_profile.ProfileError, match='profile gone.toml not readable'):
        run_profile.load_profile(overlay)
    (tmp_path / 'bad.toml').write_text('schema = \n')
    write('bad.toml', '')
    with pytest.raises(run_profile.ProfileError, match='profile bad.toml is not valid TOML'):
        run_profile.load_profile(overlay)


# ---------------- two-cell training (user 2026-11-24) ----------------

TWO_CELL = FASTCHAIN / 'rl5-two-cell.toml'
TWO_CELL_FROZEN = json.loads(
    (Path(__file__).resolve().parents[1] / 'configs/rl5-two-cell.json').read_text())


def two_cell_ladder(**greedy):
    return {'control': {'share': 0.95, 'combat': {'temperature': 1.0, 'uniform_mix': 0.0},
                        'noncombat': {'temperature': 1.0, 'uniform_mix': 0.0}},
            'greedy': {'share': 0.05, 'combat': {'temperature': 0.0, 'uniform_mix': 0.0},
                       'noncombat': {'temperature': 0.0, 'uniform_mix': 0.0}, **greedy}}


def test_two_cell_profile_passes_preflight_and_writes_the_learner_recipe(tmp_path):
    site = long_run_site(tmp_path)
    plan = long_run_plan(TWO_CELL, site)
    k = plan['knobs']
    assert k['frozen_learner_config'] == 'python/configs/rl5-two-cell.json'
    assert k['exploration_ladder'] == two_cell_ladder(learn_policy=False, new_runs_only=True)
    assert (k['kl_stop_scope'], k['score_head_fp32'], k['sampling_temperature_min']) == \
        ('all', True, 1.0)
    assert k['save_starts']['share'] == 0.5  # the long run's; the greedy arm opens new runs
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
             'gate_learner_base': long_run_gate()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert 'loss.noncombat_log_barrier_coef' in results['frozen_recipe'].detail  # filled
    assert {'greedy_class', 'observe_arms', 'new_runs_only', 'score_head_fp32'} <= set(
        preflight.required_features(plan))
    # the barrier lives in the frozen recipe only: named once the preflight reads it
    assert 'noncombat_barrier' not in preflight.required_features(plan)
    assert 'noncombat_barrier' in preflight.required_features(plan, TWO_CELL_FROZEN)
    assert 'noncombat_barrier' in launch.FEATURES
    assert 'noncombat_barrier' in results['source_features'].detail
    assert 'observe_arms' in results['source_features'].detail
    long_frozen = json.loads((Path(__file__).resolve().parents[1]
                              / 'configs/rl5-long-run-1.json').read_text())
    assert not {'noncombat_barrier', 'observe_arms'} & set(
        preflight.required_features(long_run_plan(TWO_CELL.with_name('rl5-long-run-1.toml'),
                                                  site), long_frozen))
    learner, _ = learner_config.learner_base(long_run_gate(), TWO_CELL_FROZEN, k, {
        'run_name': 'r', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
        'device': 'cuda', 'generation': '-', 'warmup_artifact_id': None,
        'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': None})
    assert learner['loss']['noncombat_log_barrier_coef'] == 0.02
    assert learner['segments']['observe_arms'] == ['greedy']
    assert 'kl_stop_scope' not in learner['segments']  # all = the default, left out
    assert learner['performance']['score_head_fp32'] is True
    assert (learner['loss']['arm_policy_update'], learner['segments']['value_config_input']) \
        == ('own', True)
    assert learner_config.recipe_drift(learner, TWO_CELL_FROZEN) == []
    # the learner takes this config (SegmentConfig / LossConfig validation)
    from stpd.rl.loss import LossConfig
    from stpd.rl.segments import SegmentConfig
    LossConfig(**learner['loss'])
    SegmentConfig(**{key: value for key, value in learner['segments'].items()
                     if key in SegmentConfig.__dataclass_fields__})


def test_a_gate_value_for_a_knob_owned_key_cannot_override_the_knob(tmp_path):
    """A fresh gate learner-base.json still carrying kl_stop_scope "control" under the
    two-cell profile (knob "all", left out of the frozen config): refused, not passed."""
    site = long_run_site(tmp_path)
    plan = long_run_plan(TWO_CELL, site)
    gate = long_run_gate()
    gate['segments']['kl_stop_scope'] = 'control'
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN, 'gate_learner_base': gate}
    result = by_name(preflight.checks(plan, facts))['frozen_recipe']
    assert not result.ok and 'segments.kl_stop_scope' in result.detail, result.detail
    gate['segments']['kl_stop_scope'] = 'all'  # the same value as the knob passes
    facts['gate_learner_base'] = gate
    assert by_name(preflight.checks(plan, facts))['frozen_recipe'].ok
    for section, key, value in (('segments', 'observe_arms', []),
                                ('loss', 'arm_policy_update', 'normal')):
        other = long_run_gate()
        other[section][key] = value
        facts['gate_learner_base'] = other
        assert not by_name(preflight.checks(plan, facts))['frozen_recipe'].ok, key


def test_two_cell_short_profile_changes_only_the_training_target_and_its_walls(tmp_path):
    short = run_profile.values(run_profile.load_profile(FASTCHAIN / 'rl5-two-cell-short.toml'))
    full = run_profile.values(run_profile.load_profile(TWO_CELL))
    changed = {key for key in full if short[key] != full[key]}
    assert changed == {'train_target_seconds', 'long_wall_seconds', 'prep_lead_seconds',
                       'kl_stop_scope'}
    assert short['kl_stop_scope'] == 'control'  # the lineage's gate value; same rows as all
    assert (short['train_target_seconds'], short['long_wall_seconds'],
            short['prep_lead_seconds']) == (3600, 14400, 9000)
    assert short['env_pkg_build'] == full['env_pkg_build']  # filled by the operator only
    site = long_run_site(tmp_path)
    plan = long_run_plan(FASTCHAIN / 'rl5-two-cell-short.toml', site)
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
             'gate_learner_base': long_run_gate()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))


def test_ladder_arm_options_and_their_cross_rules():
    check = run_profile._exploration_ladder
    assert check(two_cell_ladder(learn_policy=False, new_runs_only=True)) is None
    assert 'learn_policy true or false' in check(two_cell_ladder(learn_policy='no'))
    assert 'optional' in check(two_cell_ladder(other=True))
    base = run_profile.values(run_profile.load_profile(TWO_CELL))
    assert run_profile.cross_problems(base) == []

    def problems(ladder, **changes):
        return run_profile.cross_problems({**base, 'exploration_ladder': ladder, **changes})

    # a greedy class records a one-hot q: only an observation cell may have one
    assert any('needs learn_policy = false' in p for p in problems(two_cell_ladder()))
    # the run minimum never applies to the greedy 0, still to the sampled classes
    assert problems(two_cell_ladder(learn_policy=False), sampling_temperature_min=1.0) == []
    every = {arm: {**spec, 'learn_policy': False}
             for arm, spec in two_cell_ladder().items()}
    assert any('no policy rows' in p for p in problems(every))
    control = two_cell_ladder(learn_policy=False)
    control['control']['learn_policy'] = False
    assert any('control arm to learn' in p for p in problems(control, kl_stop_scope='control'))
    declared = {'checkpoint': 'cp', 'changes': {
        'segments.observe_arms': {'old': [], 'new': ['other']}}}
    assert run_profile._declared_changes(declared) is None  # lists of arm ids are allowed
    assert any('observe_arms new' in p
               for p in problems(two_cell_ladder(learn_policy=False), declared_changes=declared))


def test_learner_config_observe_arms_only_when_some_arm_observes():
    assert learner_config.observe_arms(two_cell_ladder(learn_policy=False)) == ['greedy']
    assert learner_config.observe_arms(two_cell_ladder(learn_policy=True)) == []
    assert learner_config.observe_arms(two_cell_ladder()) == []


def test_readout_folds_the_rare_noncombat_table_and_the_new_scalars():
    events = [
        {"t": 1, "kind": "progress", "stepped": True, "low_probability_noncombat": {
            "rows": {"control|rest": [2, 0.4, 1, 0.25]}, "games": {"control|rest": ["a"]}},
         "noncombat_barrier": 0.01, "noncombat_barrier_rows": 10,
         "noncombat_min_probability_p50": 0.1, "noncombat_min_probability_p10": 0.02,
         "policy_learning_rows": 90, "policy_observed_rows": 10},
        {"t": 2, "kind": "progress", "stepped": True, "low_probability_noncombat": {
            "rows": {"control|rest": [1, -0.1, 0, 0.0], "control|map": [1, 0.3, 1, -0.2]},
            "games": {"control|rest": ["a", "b"], "control|map": ["c"]}}}]
    learning = readout._Learning()
    for e in events:
        learning.add(readout._slim(e))
    result = learning.result()
    assert result["low_probability_noncombat"] == {
        "control|map": {"rows": 1, "games": 1, "advantage_mean": 0.3, "outcome_rows": 1,
                        "outcome_minus_value_mean": -0.2},
        "control|rest": {"rows": 3, "games": 2, "advantage_mean": pytest.approx(0.1),
                         "outcome_rows": 1, "outcome_minus_value_mean": 0.25}}
    assert result["noncombat_barrier"] == 0.01 and result["policy_observed_rows"] == 10
    lines = readout.render_record({"learning": {"latest": result, "run_mean": result}})
    assert any("noncombat choices at model p < 5%" in line for line in lines)
    assert any("noncombat barrier" in line for line in lines)
    assert any("observation cells" in line for line in lines)
    with pytest.raises(ValueError, match="low_probability_noncombat"):
        readout._Learning().add({"low_probability_noncombat": {"rows": {"x|rest": [1]},
                                                               "games": {}}})


# ---------------- eval-only chain: play, never train (RL5 eval B + C, 11-26) ----------------

EVAL_ONLY = FASTCHAIN / 'rl5-eval-only.toml'
EVAL_LIST = {'manifest': 'm.json', 'sha256': 'a' * 64, 'suite': 'suite-a0', 'model': 'cp-1',
             'ascension': 0, 'seeds': [f'S{i}' for i in range(10)]}


def load_eval_pairs():
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return importlib.import_module('eval_pairs')
    finally:
        sys.path.remove(str(FASTCHAIN))
        sys.modules.pop('eval_pairs', None)


def test_eval_only_profile_passes_preflight_and_shows_it_is_an_evaluation(tmp_path):
    k = run_profile.values(run_profile.load_profile(EVAL_ONLY))
    assert k['eval_only'] and list(k['exploration_ladder']) == ['greedy']
    assert (k['replay_k'], k['r7_games_per_hour'], k['resume_max_total'],
            k['save_starts']['share'], k['train_target_seconds']) == (1, 0, 0, 0.0, 0)
    assert k['frozen_learner_config'] == 'python/configs/rl5-two-cell.json'
    plan = long_run_plan(EVAL_ONLY, long_run_site(tmp_path))
    plan['eval_only'] = EVAL_LIST
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
             'gate_learner_base': long_run_gate()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    assert results['seeds'].detail.startswith(
        'EVALUATION (play, never train) of model cp-1: suite-a0')
    assert not results['seeds'].warn  # every seed has a slot from the start
    env = launch.job_env(plan)
    assert 'export FC_EVAL_ONLY=1' in env
    assert f"FC_EVAL_SEEDS_FILE={plan['run']}/eval-seeds.txt" in env
    plan['eval_only'] = {**EVAL_LIST, 'model': None}  # no served model: refused
    assert not by_name(preflight.checks(plan, facts))['seeds'].ok
    del plan['eval_only']
    assert not by_name(preflight.checks(plan, facts))['seeds'].ok  # no list: refused
    # the served model is named explicitly: a CP or the start package, exactly one
    knobs_ = plan['knobs']
    for cp, start in ((None, False), ('cp-1', True)):
        with pytest.raises(run_profile.ProfileError, match='--eval-start-package'):
            launch.eval_list(tmp_path / 'm.json', knobs_, cp, start)


def eval_only_and_training(tmp_path, gate):
    """The eval_only and the two-cell training preflight results under the same gate."""
    out = []
    for profile in (EVAL_ONLY, TWO_CELL):
        plan = long_run_plan(profile, long_run_site(tmp_path))
        plan['eval_only'] = EVAL_LIST
        facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
                 'gate_learner_base': gate}
        out.append(by_name(preflight.checks(plan, facts)))
    return out


@pytest.mark.parametrize('scope', ['control', 'all'])
def test_eval_only_takes_any_lineage_kl_stop_scope_and_training_still_refuses(
        tmp_path, scope):
    gate = long_run_gate()
    gate['segments']['kl_stop_scope'] = scope
    evaluation, training = eval_only_and_training(tmp_path, gate)
    assert all(r.ok for r in evaluation.values()), preflight.report(list(evaluation.values()))
    assert f"eval_only: not trained, not applicable: segments.kl_stop_scope = '{scope}'" \
        in evaluation['frozen_recipe'].detail
    assert training['frozen_recipe'].ok == (scope == 'all')  # the knob is "all": unchanged
    run = {'run_name': 'r', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
           'device': 'cuda', 'generation': '-', 'warmup_artifact_id': None,
           'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': None}
    knobs = run_profile.values(run_profile.load_profile(EVAL_ONLY))
    learner, _ = learner_config.learner_base(gate, TWO_CELL_FROZEN, knobs, run)
    assert learner['segments']['kl_stop_scope'] == scope  # the gate's value stands
    if scope == 'control':
        with pytest.raises(ValueError, match='kl_stop_scope'):
            learner_config.learner_base(gate, TWO_CELL_FROZEN, {**knobs, 'eval_only': False},
                                        run)


@pytest.mark.parametrize('section, key, value', [
    ('segments', 'minibatches', 1), (None, 'lr', 0.0002),
    ('segments', 'lr_warmup_steps', 7), ('loss', 'entropy_coef', 0.05),
    ('loss', 'noncombat_log_barrier_coef', 0.0), ('loss', 'hp_coef', 0.3),
    ('segments', 'head_lr', 0.001), ('segments', 'observe_arms', []),
    ('loss', 'arm_policy_update', 'normal'), ('segments', 'value_config_input', False)])
def test_eval_only_names_each_training_only_item_and_training_still_refuses(
        tmp_path, section, key, value):
    gate = long_run_gate()
    (gate[section] if section else gate)[key] = value
    evaluation, training = eval_only_and_training(tmp_path, gate)
    result = evaluation['frozen_recipe']
    assert result.ok, result.detail
    name = f'{section}.{key}' if section else key
    assert any(line.startswith('  eval_only: not trained, not applicable: ') and name in line
               for line in result.detail.splitlines()), result.detail
    assert not training['frozen_recipe'].ok, key  # the training chain is unchanged


def test_eval_only_still_checks_the_heads_match_the_served_start_package(tmp_path):
    plan = long_run_plan(EVAL_ONLY, long_run_site(tmp_path))
    plan['eval_only'] = EVAL_LIST
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
             'gate_learner_base': long_run_gate(),
             'start_model': {'package_sha256': 'd' * 64, 'training_identity': None}}
    assert not by_name(preflight.checks(plan, facts))['warmup_artifact'].ok


def fake_cp_peer(peer, cp_id, config, kind='checkpoint', parents=(),
                 schema='stpd/rl-segment-checkpoint-3', ema=False, producer=None):
    """A peer store holding only a CP's header (launch.checkpoint_tree reads no more)."""
    def node(value):
        if isinstance(value, dict):
            return {'kind': 'mapping', 'value': [[k, node(v)] for k, v in value.items()]}
        if isinstance(value, list):
            return {'kind': 'list', 'value': [node(v) for v in value]}
        return {'kind': 'scalar', 'value': value}
    state = {'config': config}
    if producer is not None:
        state.update(producer=producer, identity={'run': config['run']})
    if ema:
        state['ema'] = {'model.weight': 'tensor placeholder'}
    header = json.dumps({'tree': node(state)}).encode()
    raw = launch.CHECKPOINT_MAGIC + len(header).to_bytes(8, 'little') + header
    for sub in ('manifests', 'payload-indexes/v1', 'objects/sha256'):
        (peer / sub).mkdir(parents=True, exist_ok=True)
    (peer / 'objects/sha256' / ('1' * 64)).write_bytes(raw)
    (peer / 'payload-indexes/v1' / f"{'2' * 64}.json").write_text(json.dumps(
        {'chunks': [{'sha256': '1' * 64}]}))
    (peer / 'manifests' / f'{cp_id}.json').write_text(json.dumps({
        'kind': kind, 'parents': list(parents), 'parameters': {'schema': schema},
        'producer': producer,
        'payloads': [{'role': 'checkpoint', 'sha256': '2' * 64}]}))


def test_eval_only_serves_a_cp_of_another_lineage_in_a_fresh_learner_run(tmp_path):
    """--resume-checkpoint under eval_only: the learner gets serve_checkpoint (a fresh run
    from the CP's weights, LearnerConfig.serve_checkpoint), never a resume; preflight reads
    the CP header and applies the learner's start refusals; training resumes unchanged."""
    cp = 'c' * 64
    old = copy.deepcopy(TWO_CELL_FROZEN)  # another lineage: older recipe, other run
    old['segments'].update(minibatches=4, value_config_input=False)
    old.update(run='tl8h', lr=0.0002)
    peer = tmp_path / 'peer'
    fake_cp_peer(peer, cp, old)
    plan = long_run_plan(EVAL_ONLY, long_run_site(tmp_path))
    plan.update(eval_only=EVAL_LIST, resume_checkpoint=cp)
    facts = launch.served_checkpoint_facts(plan, peer)
    assert facts['served_checkpoint']['config'] == old
    facts = {**good_facts(plan), 'frozen_recipe': TWO_CELL_FROZEN,
             'gate_learner_base': long_run_gate(), **facts}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    run = {'run_name': 'eval', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
           'device': 'cuda', 'generation': '-', 'warmup_artifact_id': 'f' * 64,
           'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': cp, 'served_config': old,
           'window': learner_config.window('chain', 3600, None, None, None)}
    learner, _ = learner_config.learner_base(long_run_gate(), TWO_CELL_FROZEN,
                                             plan['knobs'], run)
    assert (learner['serve_checkpoint'], learner['resume_checkpoint']) == (cp, None)
    assert learner['eval_only'] and 'eval_use_ema' not in learner
    assert 'weight source: weights' in results['resume'].detail
    assert learner['segments']['warmup_artifact_id'] is None  # the CP's own heads
    assert learner['segments']['value_config_input'] is False  # = the CP's heads
    assert learner['operating_budget_parent'] is None  # a fresh window, nothing inherited
    with pytest.raises(ValueError, match='served_config'):
        learner_config.learner_base(long_run_gate(), TWO_CELL_FROZEN, plan['knobs'],
                                    {**run, 'served_config': None})
    # refused before submission, as the learner would at start
    for bad in ({'served_checkpoint': {'error': 'OSError reading checkpoint'}},
                {'served_checkpoint': {**facts['served_checkpoint'], 'parents': 1}},
                {'served_checkpoint': {**facts['served_checkpoint'], 'kind': 'model'}}):
        result = by_name(preflight.checks(plan, {**facts, **bad}))['resume']
        assert not result.ok and f'served CP {cp}' in result.detail, result.detail
    assert launch.served_checkpoint_facts(plan, tmp_path / 'none')['served_checkpoint'][
        'error'].startswith('FileNotFoundError')
    # training: the same CP stays a resume, every learner check as before
    training = long_run_plan(TWO_CELL, long_run_site(tmp_path))
    training['resume_checkpoint'] = cp
    assert launch.served_checkpoint_facts(training, peer) == {}
    built, _ = learner_config.learner_base(long_run_gate(), TWO_CELL_FROZEN,
                                           training['knobs'], run)
    assert built['resume_checkpoint'] == cp and 'serve_checkpoint' not in built


@pytest.mark.parametrize('schema, ema, use_ema, error', [
    ('stpd/rl-segment-checkpoint-2', False, False, None),
    ('stpd/rl-segment-checkpoint-3', True, True, None),
    ('stpd/rl-segment-checkpoint-3', False, True, 'missing ema'),
    ('stpd/rl-segment-checkpoint-unknown', True, False, 'unsupported checkpoint schema'),
    (None, True, False, 'unsupported checkpoint schema'),
])
def test_eval_preflight_checks_manifest_schema_and_ema(tmp_path, schema, ema, use_ema, error):
    cp = 'c' * 64
    old = copy.deepcopy(TWO_CELL_FROZEN)
    fake_cp_peer(tmp_path, cp, old, schema=schema, ema=ema)
    plan = long_run_plan(EVAL_ONLY, long_run_site(tmp_path))
    plan['resume_checkpoint'] = cp
    plan['knobs']['eval_use_ema'] = use_ema
    result = preflight.check_resume(plan, launch.served_checkpoint_facts(plan, tmp_path))
    assert result.ok == (error is None)
    assert (error or f"weight source: {'ema' if use_ema else 'weights'}") in result.detail
    if use_ema:
        built = learner_config.build(long_run_gate(), plan['knobs'],
                                     {**RUN, 'resume_checkpoint': cp, 'served_config': old})
        assert built['eval_only'] and built['eval_use_ema'] is True


def test_ema_override_requires_an_evaluation_checkpoint(tmp_path):
    with pytest.raises(run_profile.ProfileError, match='eval_use_ema needs eval_only'):
        run_profile.load_profile(PROFILE, ['eval_use_ema=true'])
    plan = long_run_plan(EVAL_ONLY, long_run_site(tmp_path))
    plan['knobs']['eval_use_ema'] = True
    result = preflight.check_resume(plan, good_facts(plan))
    assert not result.ok and '--resume-checkpoint' in result.detail
    with pytest.raises(run_profile.ProfileError, match='eval_use_ema needs --resume-checkpoint'):
        launch.eval_list(tmp_path / 'eval.json', plan['knobs'], None, True)


def test_eval_only_cross_rules_refuse_training_shaped_settings():
    base = run_profile.values(run_profile.load_profile(EVAL_ONLY))
    assert run_profile.cross_problems(base) == []
    bad = {**base, 'replay_k': 2, 'resume_max_total': 1, 'eval_suite': '',
           'exploration_ladder': two_cell_ladder(learn_policy=False, new_runs_only=True)}
    problems = run_profile.cross_problems(bad)
    assert any('arm control needs temperature 0' in p for p in problems)
    assert any('replay_k = 1' in p for p in problems)
    assert any('resume_max_total = 0' in p for p in problems)
    assert any('eval_suite' in p for p in problems)
    knob = tomllib.loads((FASTCHAIN / 'rl5-fastchain.toml').read_text())['knobs']['eval_only']
    assert knob['value'] is False  # training profiles are never an evaluation


def test_eval_only_driver_plays_each_seed_once_unattested_then_stops(tmp_path):
    world, admit = fake_driver_world(tmp_path), AdmitAll()
    (world / 'seeds.txt').write_text('\n'.join(f'S{i}' for i in range(10)) + '\n')
    out = tmp_path / 'run' / 'env-n0-1' / 'p1'
    ladder = json.dumps(run_profile.values(run_profile.load_profile(EVAL_ONLY))[
        'exploration_ladder'])
    began = time.monotonic()
    try:
        done = run_driver(world, out, admit.path, '--exploration-ladder', ladder, '--arm',
                          'greedy', '--replay-k', '1', '--eval-only', 'on', steady=50)
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    assert time.monotonic() - began < 30  # stopped by itself, not at warm + steady
    opens = [json.loads(line) for line in (out / 'opens.jsonl').read_text().splitlines()]
    assert sorted(o['seed'] for o in opens) == sorted(f'S{i}' for i in range(10))  # no wrap
    lines = readout.jsonl(out / 'driver.jsonl')
    assert not [r for r in lines if r['event'] == 'admission']  # never sent to the learner
    assert len([r for r in lines if r['event'] == 'eval_unattested']) == 10
    assert [r for r in lines if r['event'] == 'eval_seeds_done']
    # the readout: one row per planned seed, the reward of readout.reward_v21
    run = tmp_path / 'run'
    (run / 'plan.json').write_text(json.dumps({'eval_only': {
        **EVAL_LIST, 'seeds': [f'S{i}' for i in range(11)]}}))
    eval_pairs = load_eval_pairs()
    table = eval_pairs.table(run, 'gpu-service')
    assert (table['checkpoint'], table['action_path'], table['list']['suite']) == \
        ('cp-1', 'gpu-service', 'suite-a0')
    assert 'never a trained model' in table['note']
    games = table['games']
    assert games['S10']['status'] == 'not_played' and games['S10']['conservative'] == 0.0
    played = [games[f'S{i}'] for i in range(10)]
    assert all(g['status'] == 'finished' for g in played)
    assert {g['floor'] for g in played} <= {3, 4, 5, 6, 7}
    win = next(g for g in played if g['floor'] == 7)
    assert (win['result'], win['reward'], win['bosses_passed']) == ('win', 1.0, 3)
    loss = next(g for g in played if g['floor'] == 5)
    assert loss['reward'] == readout.reward_v21('defeat', 5, 0) and loss['bosses_passed'] == 0


def test_eval_pairs_readings_and_the_paired_csv_converter(tmp_path):
    eval_pairs = load_eval_pairs()
    seeds = ['A', 'B', 'C', 'D']

    def side(rows):
        return eval_pairs.baseline('cp', 'gpu-service', 'suite-a0', 'a' * 64, seeds, {
            seed: eval_pairs.game({'event': 'closed', 'ascension': 0, **row})
            for seed, row in zip(seeds, rows, strict=True) if row})
    end = lambda floor, result='defeat': {'reason': 'terminal', 'floor': floor,  # noqa: E731
                                          'terminal': result}
    a = side([end(10), end(20), end(40), {'reason': 'budget', 'floor': 30}])
    b = side([end(12), end(48, 'victory'), None, end(30)])
    out = eval_pairs.pair(a, b)
    official = out['official']
    assert (official['pairs'], official['dropped']) == (2, 2)  # C unplayed, D unknown in a
    want = [1.0 - readout.reward_v21('defeat', 20, 0),
            readout.reward_v21('defeat', 12, 0) - readout.reward_v21('defeat', 10, 0)]
    assert official['reward_delta']['mean'] == pytest.approx(sum(want) / 2)
    lo, hi = official['reward_delta']['ci95']
    assert lo <= official['reward_delta']['mean'] <= hi
    assert official['wins'] == [0, 1] and official['last_boss_reached'] == [0, 1]
    # conservative: every planned seed; unknown D = a loss at floor 30, unplayed C = 0.0
    assert out['conservative']['pairs'] == 4
    cons = out['conservative']['reward_delta']['mean']
    assert cons == pytest.approx((sum(want) + (0.0 - readout.reward_v21('defeat', 40, 0))) / 4)
    assert out['b']['bins'] == {'1-16': 1, '17-33': 1, '34-48 loss': 0, 'win': 1}
    assert out['same'] == {'compared': 2, 'identical': 0, 'differ': 2,
                           'differ_seeds': ['A', 'B']}
    assert eval_pairs.pair(a, a)['same']['identical'] == 3
    # the a46 columns of paired.csv -> the same baseline, action path the old CPU evaluator
    csv_path = tmp_path / 'paired.csv'
    head = ('ordinal,seed,a46_status,a46_scored,a46_result,a46_floor,a46_boss_reached_acts,'
            'a46_boss_cleared_acts,a46_reward,a78_status\n')
    csv_path.write_text('﻿' + head + '1,A,finished,True,loss,48,"[1, 2, 3]","[1, 2]",0.7,x\n'
                        '2,B,not_started,False,,,[],[],,x\n3,C,censored,False,,,[],[],,x\n'
                        '4,D,finished,True,win,48,"[1, 2, 3]","[1, 2, 3]",1.0,x\n',
                        encoding='utf-8')
    old = eval_pairs.from_paired(csv_path, 'a46', 'a46afd12', 'suite-a0')
    assert old['action_path'] == 'cpu-evaluator-old' and old['seeds'] == seeds
    assert old['games']['A'] == {'status': 'finished', 'result': 'loss', 'floor': 48,
                                 'bosses_passed': 2, 'last_boss_reached': True, 'reward': 0.7,
                                 'conservative': 0.7}
    assert [old['games'][s]['status'] for s in 'BC'] == ['not_started', 'unknown']
    assert eval_pairs.pair(old, b)['official']['pairs'] == 2  # A and D
    # its unknown rows have no floor: no biased conservative delta against a table
    assert eval_pairs.pair(old, b)['conservative'].startswith('not comparable')
    with pytest.raises(SystemExit, match='same eval list'):
        eval_pairs.pair(old, {**b, 'seeds': seeds[:3]})


def eval_only_chain(tmp_path, done_drivers):
    """An eval-only chain whose env side ends at once; 2 planned drivers, of which
    `done_drivers` logged eval_seeds_done."""
    chain, cluster, cancelled = env_side_chain(tmp_path)
    chain.knobs['eval_only'], chain.args.eval_manifest = True, tmp_path / 'm.json'
    chain.args.eval_start_package = True
    launch = chain.launch_main

    def with_drivers(argv):
        code = launch(argv)
        run = tmp_path / f'run-{argv[1]}'
        (run / 'plan.json').write_text(json.dumps({'seed_stride': 2}))
        for p in (1, 2):
            (run / 'env-n0-1' / f'p{p}').mkdir(parents=True)
            (run / 'env-n0-1' / f'p{p}' / 'driver.jsonl').write_text(json.dumps(
                {'event': 'eval_seeds_done' if p <= done_drivers else 'closed'}) + '\n')
        return code
    chain.launch_main = with_drivers
    return chain, cluster


def test_eval_only_chain_ends_ok_only_when_every_driver_played_its_seeds(tmp_path, capsys):
    chain, cluster = eval_only_chain(tmp_path / 'ok', 2)
    assert chain.run() == 0
    argv = cluster.argvs[0]
    assert argv[argv.index('--eval-manifest') + 1] == str(tmp_path / 'ok' / 'm.json')
    assert '--eval-start-package' in argv
    stop = (tmp_path / 'ok' / 'run-lr1' / 'STOP').read_text()
    assert stop.startswith('service stop: eval-only: every env job ended, 2 of 2 drivers')
    assert chain.state['final']['cause'].startswith('eval-only list done')
    # a driver that crashed (no eval_seeds_done): a failure, never resumed
    chain, cluster = eval_only_chain(tmp_path / 'crash', 1)
    assert chain.run() == 1 and len(cluster.argvs) == 1
    assert 'eval_env_failed' in chain.state['final']['cause']
    assert '1 of 2 drivers done' in chain.state['final']['cause']
    for binding in ([], ['--resume-checkpoint', 'cp', '--eval-start-package']):
        with pytest.raises(SystemExit):
            supervise.main(['start', 'e1', '--profile', str(EVAL_ONLY), '--site', str(SITE),
                            '--cards', '1', '--card-type', 'A100-40', '--eval-manifest', 'm',
                            *binding])
        assert 'one of --resume-checkpoint / --eval-start-package' in capsys.readouterr().err


def test_eval_only_drivers_split_the_list_without_overlap_or_replays(tmp_path):
    world = fake_driver_world(tmp_path)
    seeds = [f'S{i}' for i in range(9)] + ['bad9']  # the fake env refuses bad*: open_refused
    (world / 'seeds.txt').write_text('\n'.join(seeds) + '\n')
    ladder = json.dumps(run_profile.values(run_profile.load_profile(EVAL_ONLY))[
        'exploration_ladder'])
    opened = []
    for offset in (0, 1):
        admit = AdmitAll()
        out = tmp_path / 'run' / 'env-n0-1' / f'p{offset + 1}'
        try:
            done = run_driver(world, out, admit.path, '--exploration-ladder', ladder, '--arm',
                              'greedy', '--replay-k', '1', '--eval-only', 'on',
                              '--seed-stride', '2', steady=50, seed_offset=offset)
        finally:
            admit.close()
        assert done.returncode == 0, done.stderr
        opened.append([json.loads(line)['seed']
                       for line in (out / 'opens.jsonl').read_text().splitlines()])
    # disjoint, complete; the refused bad9 is queued again twice (eval_not_started_retries)
    assert opened == [seeds[0::2], seeds[1::2] + ['bad9', 'bad9']]
    (tmp_path / 'run' / 'plan.json').write_text(json.dumps({'eval_only': {
        **EVAL_LIST, 'seeds': seeds}}))
    table = load_eval_pairs().table(tmp_path / 'run', 'gpu-service')
    assert table['games']['bad9']['status'] == 'not_started'  # refused 3 times: given up
    assert (table['games']['bad9']['attempts'], table['starts_per_seed']) == (3, {1: 9, 3: 1})
    assert sum(g['status'] == 'finished' for g in table['games'].values()) == 9


def test_eval_only_queues_again_only_seeds_that_never_started(tmp_path):
    """A never-started game (no native step) is opened again later, at most
    --eval-retries times; a game that sent a native step or ended unknown never is; the
    training driver (eval-only off) never queues anything again."""
    world = fake_driver_world(tmp_path)
    seeds = ['flaky0', 'S1', 'late2', 'unk3', 'bad4', 'stall5']
    (world / 'seeds.txt').write_text('\n'.join(seeds) + '\n')
    ladder = json.dumps(run_profile.values(run_profile.load_profile(EVAL_ONLY))[
        'exploration_ladder'])
    out = tmp_path / 'run' / 'env-n0-1' / 'p1'
    admit = AdmitAll()
    try:
        done = run_driver(world, out, admit.path, '--exploration-ladder', ladder, '--arm',
                          'greedy', '--replay-k', '1', '--eval-only', 'on', '--eval-retries',
                          '1', '--reopen-backoff-start-ms', '10', steady=50)
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    opens = [json.loads(line)['seed'] for line in (out / 'opens.jsonl').read_text().splitlines()]
    assert sorted(opens) == sorted(seeds + ['flaky0', 'bad4', 'stall5'])  # one requeue, at most
    lines = readout.jsonl(out / 'driver.jsonl')
    requeued = [(r['seed'], r['attempt'], r['reason'], r['native_steps']) for r in lines
                if r['event'] == 'eval_seed_requeued']
    assert sorted(requeued) == [('bad4', 2, 'reset_failed:x', 0),
                                ('flaky0', 2, 'not_started:inference_timeout', 0),
                                ('stall5', 2, 'not_started:inference_timeout', 40)]
    assert [r for r in lines if r['event'] == 'eval_seeds_done']
    (tmp_path / 'run' / 'plan.json').write_text(json.dumps({'eval_only': {
        **EVAL_LIST, 'seeds': seeds}}))
    games = load_eval_pairs().table(tmp_path / 'run', 'gpu-service')['games']
    assert (games['flaky0']['status'], games['flaky0']['attempts']) == ('finished', 2)
    assert (games['late2']['status'], games['late2']['attempts']) == ('not_started', 1)
    assert (games['unk3']['status'], games['unk3']['attempts']) == ('unknown', 1)
    assert (games['bad4']['status'], games['bad4']['attempts']) == ('not_started', 2)
    assert (games['stall5']['status'], games['stall5']['attempts']) == ('finished', 2)
    assert run_profile.values(run_profile.load_profile(EVAL_ONLY))[
        'driver_inference_timeout_ms'] == 60000
    assert run_profile.values(run_profile.load_profile(TWO_CELL))[
        'driver_inference_timeout_ms'] == 10000  # training unchanged
    # training: the same seeds, the next seed after a never-started game, nothing queued again
    train = tmp_path / 'train'
    admit = AdmitAll()
    try:
        done = run_driver(world, train, admit.path, '--exploration-ladder', ladder, '--arm',
                          'greedy', '--replay-k', '1', '--eval-retries', '1', steady=2)
    finally:
        admit.close()
    assert done.returncode == 0, done.stderr
    assert not [r for r in readout.jsonl(train / 'driver.jsonl')
                if r['event'] == 'eval_seed_requeued' or 'attempt' in r]
    assert 'eval_retries' not in next(r for r in readout.jsonl(train / 'driver.jsonl')
                                      if r['event'] == 'driver_flags')
    assert run_profile.values(run_profile.load_profile(PROFILE))[
        'eval_not_started_retries'] == 2
    assert '--eval-retries $FC_EVAL_NOT_STARTED_RETRIES' in (FASTCHAIN / 'env.sh').read_text()


# ---------------- recipe A: first training of the correction arm (11-26) ----------------

RECIPE_A = FASTCHAIN / 'rl5-recipe-a.toml'
RECIPE_A_FROZEN = json.loads(
    (Path(__file__).resolve().parents[1] / 'configs/rl5-recipe-a.json').read_text())


def recipe_a_gate():
    """The tn8h gate: the two-cell gate with segments.minibatches 1 (as the R2 / tn8h copy)."""
    gate = long_run_gate()
    gate['segments']['minibatches'] = 1
    return gate


def test_recipe_a_profile_is_the_two_cell_profile_plus_the_tn8h_settings_and_the_corrections():
    a = run_profile.values(run_profile.load_profile(RECIPE_A))
    two = run_profile.values(run_profile.load_profile(TWO_CELL))
    changed = {key for key in two if a[key] != two[key]}
    tn8h = {'frozen_learner_config', 'kl_stop_scope', 'lr_warmup_steps', 'train_target_seconds',
            'long_wall_seconds', 'checkpoint_keep_newest', 'min_generation_seconds',
            'env_core_budget', 'env_procs_fraction', 'env_wait_seconds', 'job_mem_g',
            'prep_groups', 'remote_prepare_connections', 'remote_prepare_wait_seconds'}
    corrections = {'hp_potion_mode', 'save_starts', 'prepared_batches',
                   'prepared_batch_expected_max_gb'}
    assert changed == tn8h | corrections
    assert (a['hp_potion_mode'], a['prepared_batches'], a['prepared_batch_expected_max_gb']) \
        == ('plain', 24, 1.21)
    assert a['save_starts'] == {
        **two['save_starts'], 'act_weights': [0.42, 0.37, 0.21], 'act_floor': 0.1,
        'act_target': 'greedy_cell', 'act_target_min_games': 300, 'act_target_read_seconds': 60,
        'greedy_saves': True, 'greedy_save_share': 0.25, 'greedy_import_seconds': 60}
    assert (a['train_target_seconds'], a['lr_warmup_steps'], a['kl_stop_scope']) == \
        (28800, 500, 'control')
    # the frozen recipe = the two-cell one + tn8h's minibatches 1, warm-up 500, KL scope control
    two_frozen = copy.deepcopy(TWO_CELL_FROZEN)
    two_frozen['segments'].update(minibatches=1, lr_warmup_steps=500, kl_stop_scope='control')
    assert RECIPE_A_FROZEN == two_frozen


def test_recipe_a_profile_passes_preflight_and_writes_the_frozen_recipe(tmp_path):
    site = long_run_site(tmp_path)
    k = run_profile.values(run_profile.load_profile(RECIPE_A))
    chain = {'id': 'c-a', 'deadline_at': time.time() + k['long_wall_seconds'], 'generation': 0,
             'total_seconds': 28800, 'train_target_seconds': 28800,
             'train_left_seconds': 28800, 'seed_start': 0}
    plan = launch.build_plan('ra', k, site, cards=1, card_type='A100-40', layout_spec=None,
                             env_cores=None, smoke=False, probe_rows=[probe_row()],
                             long_run=True, chain=chain)
    assert not k['declared_changes'] and plan['env_cores_max'] == 128 and plan['prep_hosts'] == 2
    facts = {**good_facts(plan), 'frozen_recipe': RECIPE_A_FROZEN,
             'gate_learner_base': recipe_a_gate()}
    results = by_name(preflight.checks(plan, facts))
    assert all(r.ok for r in results.values()), preflight.report(list(results.values()))
    need = preflight.required_features(plan, RECIPE_A_FROZEN)
    new = {'hp_potion_plain', 'save_act_floor', 'greedy_cell_target', 'greedy_cell_saves'}
    assert new | {'hp_potion_mode'} <= set(need)
    assert new <= set(launch.FEATURES)
    assert 'hp_potion_plain' in results['source_features'].detail
    learner, _ = learner_config.learner_base(recipe_a_gate(), RECIPE_A_FROZEN, k, {
        'run_name': 'r', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
        'device': 'cuda', 'generation': '-', 'warmup_artifact_id': None,
        'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': None})
    assert learner_config.recipe_drift(learner, RECIPE_A_FROZEN) == []
    assert (learner['segments']['minibatches'], learner['segments']['lr_warmup_steps'],
            learner['segments']['kl_stop_scope']) == (1, 500, 'control')
    assert learner['loss']['hp_advantage_coef'] == 0.003  # unchanged
    # the gate without tn8h's minibatches 1 is refused (the recipe is frozen, not filled)
    facts['gate_learner_base'] = long_run_gate()
    result = by_name(preflight.checks(plan, facts))['frozen_recipe']
    assert not result.ok and 'segments.minibatches' in result.detail, result.detail


@pytest.mark.parametrize('profile', sorted(p.name for p in FASTCHAIN.glob('rl5-*.toml')
                                           if p.name != 'rl5-recipe-a.toml'))
def test_recipe_a_switches_are_off_in_every_other_profile(tmp_path, profile):
    k = run_profile.values(run_profile.load_profile(FASTCHAIN / profile))
    assert k['hp_potion_mode'] != 'plain'
    assert not run_profile.SAVE_STARTS_OPTIONAL & set(k['save_starts'])
    plan = {'knobs': k}
    assert not {'hp_potion_plain', 'save_act_floor', 'greedy_cell_target',
                'greedy_cell_saves'} & set(preflight.required_features(plan))


TWO_CELL_LEARNER_SHA256 = '08bedebfc62ee9859fb4903515d20d839f0ee3591c096f6acbaa312ccb576c75'


def test_two_cell_learner_json_is_pinned_unchanged_by_recipe_a():
    """learner.json of the two-cell profile, written with the code at 2574aebc."""
    k = run_profile.values(run_profile.load_profile(TWO_CELL))
    learner, _ = learner_config.learner_base(long_run_gate(), TWO_CELL_FROZEN, k, {
        'run_name': 'r', 'peer_dir': '-', 'start_package': '-', 'wall_seconds': 1,
        'device': 'cuda', 'generation': '-', 'warmup_artifact_id': None,
        'rendezvous_path': '-', 'ranks': 1, 'resume_checkpoint': None})
    digest = hashlib.sha256(json.dumps(learner, sort_keys=True).encode()).hexdigest()
    assert digest == TWO_CELL_LEARNER_SHA256


def test_save_starts_act_floor_is_optional_and_bounded():
    check = run_profile._save_starts
    base = {'share': 0.5, 'random_saves': 2, 'act_weights': [1.0, 1.0, 1.0],
            'died_later_weight': 0.0, 'uses_per_save': 16, 'pool_gb': 10.0}
    assert check(base) is None and check({**base, 'act_floor': 0.1}) is None
    assert check({**base, 'act_floor': 0.34}) is not None
    for key, bad in (('act_target', 'live'), ('act_target_min_games', 0), ('greedy_saves', 1),
                     ('greedy_save_share', 1.5), ('greedy_import_seconds', 0),
                     ('act_target_read_seconds', 4000)):
        assert check({**base, key: bad}) is not None, key
    a = run_profile.values(run_profile.load_profile(RECIPE_A))
    assert run_profile.cross_problems(a) == []
    no_greedy = {**a, 'exploration_ladder': {'control': {
        **a['exploration_ladder']['control'], 'share': 1.0}}}
    assert any('new_runs_only' in p for p in run_profile.cross_problems(no_greedy))
    no_saves = {**a, 'save_starts': {**a['save_starts'], 'greedy_saves': False}}
    assert any('greedy_saves = true' in p for p in run_profile.cross_problems(no_saves))
    assert check({**base, 'other': 1}) is not None
    assert check({k: v for k, v in base.items() if k != 'share'}) is not None


def test_readout_potion_discard_and_floors_by_act(tmp_path):
    learning = readout._Learning()
    for e in ({'t': 1, 'kind': 'progress', 'stepped': True,
               'potion_discard': {'control': [10, 2], 'control+save': [4, 0]}},
              {'t': 2, 'kind': 'progress', 'stepped': True,
               'potion_discard': {'control': [10, 1]}}):
        learning.add(readout._slim(e))
    got = learning.result()['potion_discard']
    assert got == {'control': {'rows_offered': 20, 'chosen': 3, 'rate': 0.15},
                   'control+save': {'rows_offered': 4, 'chosen': 0, 'rate': 0.0}}
    lines = readout.render_record({'learning': {'latest': learning.result(), 'run_mean': None}})
    assert any('noncombat potion discard' in line and 'control 3/20 15.0%' in line
               for line in lines)
    driver = tmp_path / 'env-n0-1' / 'p1'
    driver.mkdir(parents=True)

    def closed(ref, floor, start='new_run', arm='control', save_floor=None, reason='terminal'):
        return {'event': 'closed', 't': 1000 + int(ref[1:]), 'game_ref': ref, 'reason': reason,
                'arm': arm, 'ascension': 0, 'replay_k': 1, 'group': ref, 'member': 0,
                'seed': 's', 'start': start, 'decisions': 100, 'floor': floor,
                'terminal': 'defeat', 'evidence_failed': False,
                **({'save_floor': save_floor, 'save_act': 2} if save_floor else {})}
    records = [{'event': 'admission', 'game_ref': f'g{i}', 'ok': True} for i in range(1, 5)]
    records += [closed('g1', 20), closed('g2', 40, start='from_save', save_floor=30),
                closed('g3', 5, arm='greedy'), closed('g4', 50, reason='unknown')]
    (driver / 'driver.jsonl').write_text(jsonl_text(records))
    acts = readout.Readout(tmp_path).update().floors_by_act()
    assert acts['by_arm_start']['control']['floors'] == [17, 3, 0]
    assert acts['by_arm_start']['control+save']['floors'] == [0, 3, 7]
    assert acts['by_arm_start']['greedy']['floors'] == [5, 0, 0]
    assert acts['all']['floors'] == [22, 6, 7]
    assert any(line.startswith('floors by act 1/2/3 %')
               for line in readout.render_record({'floors_by_act': acts}))


def test_readout_act_target_and_greedy_save_counters(tmp_path):
    driver = tmp_path / 'env-n0-1' / 'p1'
    driver.mkdir(parents=True)
    other = tmp_path / 'env-n1-1' / 'p1'
    other.mkdir(parents=True)
    line = {'event': 'save_counters', 't': 5, 'greedy_imported': 3, 'greedy_draws': 2,
            'greedy_fallback': 1, 'ordinary_fallback': 0, 'greedy_import_failed': {},
            'act_target_read_failed': {'parse': 1},
            'act_target': {'state': 'measured', 'target': [40, 30, 20], 'greedy_games': 31,
                           'read_at': 9, 'switched_at': 9}}
    old = {**line, 'act_target': {**line['act_target'], 'read_at': 2, 'greedy_games': 5,
                                  'state': 'start', 'target': [0.42, 0.37, 0.21]}}
    (driver / 'driver.jsonl').write_text(jsonl_text([line]))
    (other / 'driver.jsonl').write_text(jsonl_text([old]))
    saves = readout.Readout(tmp_path).update().save_starts()
    assert saves['act_target']['greedy_games'] == 31  # the latest read
    assert saves['driver_counters']['greedy_imported'] == 6
    assert 'act_target' not in saves['driver_counters']
    text = '\n'.join(readout.save_start_lines(saves, {}))
    assert 'act target (greedy cell): measured, target act 1/2/3 40/30/20, greedy games 31' in text
    assert "read failures {'parse': 2}" in text and 'fallback greedy->ordinary 2' in text
