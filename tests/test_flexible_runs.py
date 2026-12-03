"""Flexible launch settings still preserve honest metrics and input checks."""
import argparse
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from pcu_select.experiments.results import ResultRow, aggregate
from pcu_select.types import WorkDirLayout

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_experiment_defaults_and_optional_ranking_labels(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/experiments'))
    common = importlib.import_module('_common')
    parser = argparse.ArgumentParser()
    common.add_common_args(parser)
    args = parser.parse_args(['--workdir', str(tmp_path), '--pool', 'pool', '--eval-dir', 'eval'])
    assert args.seeds == [0] and args.target_world_size == args.target_batch_size == 1
    assert not args.paper_protocol
    ctx = SimpleNamespace(args=args, layout=WorkDirLayout(tmp_path))
    assert common.RunContext._load_hi_labels(ctx) is None
    args.paper_protocol = True
    with pytest.raises(FileNotFoundError, match='high-fidelity labels'):
        common.RunContext._load_hi_labels(ctx)
    args.paper_protocol = False
    args.allow_missing_hi_labels = False
    with pytest.raises(FileNotFoundError):
        common.RunContext._load_hi_labels(ctx)


def launch_commands(tmp_path, stage='train', **overrides):
    env = {k: v for k, v in os.environ.items() if k not in {
        'RUN_PROFILE', 'SEEDS', 'TASKS', 'PEFTS', 'METHODS', 'TARGET_WORLD_SIZE',
        'TARGET_BATCH_SIZE', 'MAX_STEPS', 'BUDGETS', 'REQUIRE_SEMANTIC_REVIEW', 'EVAL_CAP'}}
    result = subprocess.run(['bash', str(ROOT / 'scripts/run_main_e1.sh'), stage],
        env={**env, 'DRY_RUN': '1', 'PCU_HOME': str(tmp_path / 'workspace'), **overrides},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return [shlex.split(line) for line in result.stdout.splitlines()]


def test_main_launcher_defaults_and_arbitrary_grid(tmp_path):
    commands = launch_commands(tmp_path)
    train = commands[-1]
    assert train[train.index('--seeds') + 1:train.index('--selection-seed')] == ['0']
    assert train[train.index('--target-world-size') + 1] == '1'
    assert train[train.index('--attn-implementation') + 1] == 'sdpa'
    assert '--paper-protocol' not in train
    assert '--no-require-semantic-review' in commands[0]
    assert not (tmp_path / 'workspace').exists()
    commands = launch_commands(tmp_path, TARGET_WORLD_SIZE='2', SEEDS='7 11', TASKS='gsm8k',
        PEFTS='L-r8-qv', METHODS='random pcu', TARGET_BATCH_SIZE='3', MAX_STEPS='25', EVAL_CAP='5')
    train = commands[-1]
    for flag, value in [('--target-world-size', '2'), ('--target-batch-size', '3'),
                        ('--max-steps', '25'), ('--eval-cap', '5')]:
        assert train[train.index(flag) + 1] == value
    assert train[train.index('--seeds') + 1:train.index('--selection-seed')] == ['7', '11']
    assert train[train.index('--tasks') + 1:train.index('--pefts')] == ['gsm8k']


def test_paper_profile_is_explicit_and_baseline_only_skips_scorer(tmp_path):
    paper = launch_commands(tmp_path, RUN_PROFILE='paper')
    assert '--paper-protocol' in paper[-1]
    assert paper[-1][paper[-1].index('--target-world-size') + 1] == '8'
    assert 'configs/pipeline/paper.json' in paper[0]
    commands = launch_commands(tmp_path, stage='all', METHODS='random', TASKS='gsm8k', PEFTS='L-r8-qv')
    scripts = [cmd[1] for cmd in commands]
    assert 'scripts/build_hi_fidelity.py' not in scripts
    assert 'scripts/train_scorer.py' not in scripts
    assert 'scripts/experiments/build_influence.py' not in scripts
    assert '--allow-partial' in commands[-1]
    lo = next(cmd for cmd in commands if cmd[1] == 'scripts/compute_lo_fidelity.py')
    assert len(lo[lo.index('--task-sketches') + 1:]) == 1


def test_pipeline_cli_overrides_are_passed_to_training(tmp_path, monkeypatch):
    script = load_script('flexible_pipeline', 'scripts/run_pipeline.py')
    import pcu_select.pipeline.full as full
    received = []
    monkeypatch.setattr(full, 'run_full_pipeline', lambda config, workdir: received.append(config))
    config = tmp_path / 'config.json'
    config.write_text((ROOT / 'configs/pipeline/paper.json').read_text())
    monkeypatch.setattr(sys, 'argv', ['run_pipeline.py', '--config', str(config),
        '--workdir', str(tmp_path / 'run'), '--seeds', '17', '--target-world-size', '1',
        '--target-batch-size', '2', '--gradient-accumulation-steps', '4', '--max-steps', '12',
        '--max-len', '64', '--device', 'cpu', '--dtype', 'float32', '--attn-implementation', 'sdpa',
        '--no-strict-paper', '--no-require-semantic-review'])
    script.main()
    cfg, = received
    assert cfg['seeds'] == [17]
    assert cfg['target']['world_size'] == 1 and cfg['target']['batch_size'] == 2
    assert cfg['target']['gradient_accumulation_steps'] == 4 and cfg['target']['max_steps'] == 12
    assert all(cfg[section]['max_len'] == 64 for section in ['target', 'offline', 'evaluation'])
    assert cfg['offline']['device'] == 'cpu' and cfg['offline']['model_dtype'] == 'float32'
    assert not cfg['data']['strict_paper'] and not cfg['data']['require_semantic_review']


def test_single_seed_has_no_estimated_variance():
    value, = aggregate([ResultRow('E1', 'pcu', 'p', 'gsm8k', .1, 9, 'model', metric=42.)]).values()
    assert value['mean'] == 42 and value['n'] == 1 and math.isnan(value['std'])


def test_partial_reports_pair_only_shared_seeds_and_plot_single_seed(tmp_path):
    report = load_script('flexible_report', 'scripts/experiments/report_supplementary.py')
    plan = report.planned_cells('E1', dict(model='model', methods=['less', 'pcu'], pefts=['p'],
        tasks=['gsm8k'], budgets=[.2], seeds=[0, 1, 2]))
    # Only seed 1 can be compared; the extra LESS seed must not bias its paired baseline.
    rows = [{**p, 'metric': 100. if p['seed'] == 0 else 20. if p['method'] == 'less' else 30.,
             'metric_name': 'accuracy'} for p in plan
            if (p['method'], p['seed']) in {('less', 0), ('less', 1), ('pcu', 1)}]
    path = tmp_path / 'results.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    frame = report.result_frame([path], expected_grid=plan, allow_partial=True)
    assert frame.attrs['coverage']['missing_cells'] == 3
    cells, summary = report.aggregate_quality(frame, 'less', 20)
    pcu = cells[cells.method == 'pcu'].iloc[0]
    assert pcu['mean'] == 30 and pcu.gap == 10 and pcu.paired_seeds == 1
    assert pd.isna(pcu.sd)
    assert summary[summary.method == 'pcu'].iloc[0].coverage == 'partial'
    extra = pd.concat([frame, pd.DataFrame([{**frame.iloc[0].to_dict(), 'seed': 99}])])
    with pytest.raises(ValueError, match='unexpected'):
        report.validate_grid(extra, plan, allow_partial=True)
    expected = tmp_path / 'expected.json'
    expected.write_text(json.dumps(plan))
    for script, out in [('scripts/experiments/report_supplementary.py', 'reports'),
                        ('scripts/plots/plot_e1.py', 'figures')]:
        result = subprocess.run([sys.executable, str(ROOT / script), '--results', str(path),
            '--expected-grid', str(expected), '--allow-partial', '--out-dir', str(tmp_path / out)],
            capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert json.loads((tmp_path / out / 'coverage.json').read_text())['status'] == 'partial'
    assert (tmp_path / 'figures/T1_method_x_peft.png').is_file()


def test_single_seed_ablation_curves_do_not_require_error_bars(tmp_path):
    rows = []
    for method, axis in [('pcu_alpha=0.6', 'G_alpha'), ('pcu_strat=topk', 'G_strategy')]:
        rows.append(dict(method=method, peft='p', task='gsm8k', budget=.1, seed=0,
                         model='model', metric=30., metric_name='accuracy', ndcg_at_k=None,
                         extra={'axis': axis}))
    results, plan = tmp_path / 'results.jsonl', tmp_path / 'grid.json'
    results.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    plan.write_text(json.dumps(rows))
    out = tmp_path / 'figs'
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/plots/plot_e3.py'),
        '--results', str(results), '--expected-grid', str(plan), '--out-dir', str(out)],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (out / 'F4_alpha_sweep.png').exists() and (out / 'F4b_strategy.png').exists()


def test_cli_overrides_execute_real_tiny_training(tmp_path):
    from pcu_select.pipeline.smoke import make_smoke_request

    fixtures, workdir = tmp_path / 'fixtures', tmp_path / 'run'
    config = make_smoke_request(fixtures)
    config['target']['gradient_checkpointing'] = True
    (fixtures / 'request.json').write_text(json.dumps(config))
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_pipeline.py'),
        '--config', str(fixtures / 'request.json'), '--workdir', str(workdir),
        '--seeds', '17', '--target-world-size', '1', '--target-batch-size', '1',
        '--gradient-accumulation-steps', '2', '--max-steps', '1',
        '--device', 'cpu', '--attn-implementation', 'sdpa'],
        capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in (workdir / 'results.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and {row['seed'] for row in rows} == {17}
    for row in rows:
        assert row['extra']['train_world_size'] == 1
        assert row['extra']['effective_batch_size'] == 2
        assert math.isfinite(row['metric'])
    request = json.loads((workdir / 'request.json').read_text())
    assert request['target']['attn_implementation'] == 'sdpa'
    assert request['target']['max_steps'] == 1
