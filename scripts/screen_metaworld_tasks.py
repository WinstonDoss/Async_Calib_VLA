#!/usr/bin/env python3
"""Separate, first-attempt-only task screening with the validated frozen policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from lerobot_metaworld_baseline.compare import wilson_interval
from lerobot_metaworld_baseline.protocol import SCORING_SEEDS
from lerobot_metaworld_baseline.runner import build_eval_command, build_runtime_environment
from lerobot_metaworld_baseline.runtime_hooks import AuditRecorder, capture_error, install_runtime_hooks

TASKS = ('reach-v3', 'drawer-open-v3', 'drawer-close-v3',
         'button-press-topdown-v3', 'door-open-v3', 'window-open-v3')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tree_hashes(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*')) if p.is_file()}


def episode(task, seed, root, upstream_args):
    recorder = AuditRecorder('no_padding', seed)
    trace = []
    try:
        import torch
        available = torch.cuda.is_available()
        recorder.record_runtime(cuda_available=available,
                                cuda_device_name=torch.cuda.get_device_name(0) if available else None)
        if not available:
            raise RuntimeError('CUDA is required')
        from lerobot.envs.metaworld import MetaworldEnv
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.scripts.lerobot_eval import eval_main
        original_step = MetaworldEnv.step

        def step(env, action):
            result = original_step(env, action)
            _, reward, terminated, truncated, info = result
            scalar_info = {str(k): float(v) for k, v in info.items()
                           if isinstance(v, (int, float, bool)) or getattr(v, 'ndim', -1) == 0}
            trace.append({'step': len(trace) + 1, 'reward': float(reward),
                          'terminated': bool(terminated), 'truncated': bool(truncated),
                          'info': scalar_info})
            return result

        MetaworldEnv.step = step
        sys.argv = [sys.argv[0], *upstream_args]
        try:
            with install_runtime_hooks(MetaworldEnv, SmolVLAPolicy, recorder,
                                       synchronize=torch.cuda.synchronize):
                eval_main()
        finally:
            MetaworldEnv.step = original_step
    except BaseException as exc:
        recorder.record_error(exc)
        write(root / 'error.json', capture_error(exc))
        raise
    finally:
        audit = recorder.to_dict()
        audit['task'] = task
        write(root / 'audit.json', audit)
        write(root / 'steps.json', trace)


def validate_episode(task, seed, audit, trace, result):
    """Reject silent camera/device changes and mismatched task/return evidence."""
    assert audit['task'] == task and audit['seed'] == seed
    assert audit['condition'] == 'no_padding'
    assert not audit['errors'] and not audit['audit_errors']
    assert audit['runtime']['cuda_available']
    assert len(audit['reset_events']) == 1 and audit['reset_events'][0]['seed'] == seed
    assert audit['model_calls']
    for call in audit['model_calls']:
        assert call['contract_valid']
        assert call['visual_inputs'] == {'real': 1, 'masked_placeholders': 0, 'total': 1}
        assert call['image_shapes'] == [[1, 3, 512, 512]]
        assert call['image_mask_values'] == [[True]]
        assert call['raw_state_shape'] == [1, 4] and call['prepared_state_shape'] == [1, 32]
        assert not call['model_batch']['task_id_input_present']
        assert call['model_batch']['image_keys'] == ['observation.images.camera1']
        assert set(call['model_batch']['language_token_keys']) == {
            'observation.language.tokens', 'observation.language.attention_mask'}
        devices = call['devices']
        assert devices['policy_parameter_devices'] and all(
            d.startswith('cuda') for d in devices['policy_parameter_devices'])
        assert devices['model_inputs'] and all(d.startswith('cuda') for d in devices['model_inputs'].values())
    assert 1 <= len(trace) <= 500
    assert [r['step'] for r in trace] == list(range(1, len(trace)+1))
    assert len(result['per_task']) == 1
    item = result['per_task'][0]
    assert item['task_group'] == 'metaworld-' + task
    assert result['overall']['n_episodes'] == 1
    metrics = item['metrics']
    assert len(metrics['successes']) == len(metrics['sum_rewards']) == 1
    success = metrics['successes'][0]
    assert isinstance(success, bool)
    assert success == any(bool(r['info'].get('is_success')) for r in trace)
    assert math.isclose(sum(r['reward'] for r in trace), metrics['sum_rewards'][0], rel_tol=1e-5, abs_tol=1e-4)
    return {'success': success, 'return': float(metrics['sum_rewards'][0]),
            'episode_length': len(trace), 'model_calls': len(audit['model_calls'])}


def collect(root, project):
    protocol = json.loads((root / 'protocol.json').read_text())
    rows = []
    for task in protocol['tasks']:
        episodes = []
        for seed in protocol['seeds']:
            cell = root / 'episodes' / task / str(seed)
            record = {'task': task, 'seed': seed, 'execution_succeeded': False}
            try:
                audit = json.loads((cell / 'audit.json').read_text())
                trace = json.loads((cell / 'steps.json').read_text())
                result = json.loads((cell / 'upstream/eval_info.json').read_text())
                assert json.loads((cell / 'exit.json').read_text())['exit_code'] == 0
                record.update(validate_episode(task, seed, audit, trace, result))
                assert audit['prompt']['text'] == protocol['task_descriptions'][task]
                video = Path(result['per_task'][0]['metrics']['video_paths'][0])
                assert video.is_file() and video.stat().st_size > 0
                record.update(execution_succeeded=True, errors=[], warnings=audit['warnings'],
                              prompt=audit['prompt'], initial_observation=audit['reset_events'][0],
                              video_path=str(video.relative_to(project)), video_sha256=digest(video),
                              final_step=trace[-1], camera_contract_valid=True,
                              sources={name: digest(cell/name) for name in ('audit.json','steps.json','upstream/eval_info.json')})
            except Exception as exc:
                error = json.loads((cell/'error.json').read_text()) if (cell/'error.json').exists() else capture_error(exc)
                record.update(errors=[error], success=None, return_=None, episode_length=None)
            write(cell / 'manifest.json', record)
            episodes.append(record)
        valid = all(e['execution_succeeded'] for e in episodes)
        row = {'task': task, 'episodes': episodes, 'metrics_available': valid,
               'execution_errors': sum(not e['execution_succeeded'] for e in episodes)}
        if valid:
            count = sum(e['success'] for e in episodes)
            lengths = [e['episode_length'] for e in episodes]
            row.update(success_count=count, episode_count=10, success_rate=count/10,
                       wilson_95=wilson_interval(count, 10),
                       mean_return=statistics.fmean(e['return'] for e in episodes),
                       mean_episode_length=statistics.fmean(lengths), episode_lengths=lengths,
                       min_episode_length=min(lengths), max_episode_length=max(lengths))
        rows.append(row)
    write(root/'comparison.json', {'run_id': root.name, 'tasks': rows, 'selection_uses_success_retries': False})
    return rows


def run(project, run_id):
    root = project / 'artifacts/metaworld/task-screening' / run_id
    root.mkdir(parents=True, exist_ok=False)
    env = build_runtime_environment(project, offline=True)
    baseline = project / 'results/single_camera_metaworld'
    before = tree_hashes(baseline)
    inputs = json.loads((baseline/'inputs.json').read_text())
    config = json.loads((project/'.external/lerobot/src/lerobot/envs/metaworld_config.json').read_text())
    import pandas as pd
    metadata_path = next((project/'.cache/huggingface/hub/datasets--lerobot--metaworld_mt50/snapshots').glob('*/meta/tasks.parquet'))
    descriptions = pd.read_parquet(metadata_path)
    prompts = {task: config['TASK_DESCRIPTIONS'][task] for task in TASKS}
    assert all(prompt in descriptions.index for prompt in prompts.values())
    write(root/'protocol.json', {
        'tasks': TASKS, 'seeds': SCORING_SEEDS, 'task_descriptions': prompts,
        'candidate_rule': 'six simple tasks chosen before seeing outcomes; all in pinned LeRobot easy group',
        'selection_rule': 'first attempt per seed; no success-based retry or filtering',
        'configuration': {'empty_cameras': 0, 'camera': 'corner2', 'batch_size': 1,
                          'n_episodes_per_process': 1, 'use_async_envs': False, 'device': 'cuda',
                          'horizon': 500, 'frozen_weights': True, 'temporal_delay_steps': 0},
        'inputs': inputs, 'baseline_file_hashes_before': before,
        'task_coverage_source': str(metadata_path), 'task_coverage_sha256': digest(metadata_path),
        'script_sha256': digest(Path(__file__)),
        'git_head': subprocess.check_output(['git','rev-parse','HEAD'], cwd=project, text=True).strip(),
    })
    shutil.copy2(__file__, root/'screen_metaworld_tasks.py')
    shutil.copy2(baseline/'inputs.json', root/'inputs.json')
    write(root/'runtime-environment.json', {k: v for k, v in env.items() if k.startswith(('IDL_', 'HF_', 'TRANSFORMERS_', 'CUDA_', 'MUJOCO_', 'PYOPENGL_', 'TOKENIZERS_', 'WANDB_', 'TORCH_', 'NUMBA_', 'MPLCONFIG', 'PYTHONPATH'))})
    def command(label, args):
        with (root/'commands.jsonl').open('a') as f:
            f.write(json.dumps({'label': label, 'argv': [str(a) for a in args]})+'\n')
        with (root/(label+'.log')).open('w') as log:
            return subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=project).returncode
    for label in ('pre',):
        status = command(label+'-input-hashes', [sys.executable, project/'scripts/download_metaworld_inputs.py',
            '--verify-existing', root/'inputs.json', '--output', root/(label+'-input-hashes.json')])
        assert status == 0
    assert command('environment', [project/'scripts/capture_metaworld_environment.sh', project, root/'environment', sys.executable]) == 0
    for task in TASKS:
        for seed in SCORING_SEEDS:
            cell = root/'episodes'/task/str(seed)
            cell.mkdir(parents=True)
            args = build_eval_command(python=Path(sys.executable), eval_script=Path(__file__).resolve(),
                checkpoint=Path(inputs['checkpoint']['path']), condition='no_padding', seed=seed,
                output_dir=cell/'upstream')
            args[2:2] = ['--episode-task', task, '--episode-seed', str(seed), '--episode-root', str(cell)]
            args = [('--env.task=metaworld-'+task) if a == '--env.task=metaworld-push-v3' else a for a in args]
            status = command(f'{task}-{seed}', args)
            write(cell/'exit.json', {'exit_code': status})
            print(f'{task} seed={seed} exit={status}', flush=True)
        rows = collect_partial(root, project, task)
        print(json.dumps(rows), flush=True)
    rows = collect(root, project)
    status = command('post-input-hashes', [sys.executable, project/'scripts/download_metaworld_inputs.py',
        '--verify-existing', root/'inputs.json', '--output', root/'post-input-hashes.json'])
    unchanged = before == tree_hashes(baseline)
    write(root/'verification.json', {'baseline_results_unchanged': unchanged, 'input_hash_check_exit': status,
                                    'all_episodes_valid': all(t['metrics_available'] for t in rows)})
    assert unchanged and status == 0 and all(t['metrics_available'] for t in rows)
    print('SCREENING_COMPLETE='+str(root), flush=True)


def collect_partial(root, project, task):
    successes = []
    for seed in SCORING_SEEDS:
        p = root/'episodes'/task/str(seed)/'upstream/eval_info.json'
        if p.exists():
            successes.append(json.loads(p.read_text())['overall']['n_success'])
    return {'task': task, 'provisional_success_count': sum(successes), 'completed': len(successes)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--episode-task')
    p.add_argument('--episode-seed', type=int)
    p.add_argument('--episode-root', type=Path)
    p.add_argument('--run-id', default='20261003Ttask-screen01')
    p.add_argument('--collect', type=Path)
    args, rest = p.parse_known_args()
    project = Path(__file__).resolve().parents[1]
    if args.episode_task:
        episode(args.episode_task, args.episode_seed, args.episode_root, rest)
    elif args.collect:
        collect(args.collect, project)
    else:
        assert not rest
        run(project, args.run_id)
