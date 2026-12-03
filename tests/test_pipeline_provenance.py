"""Launch-time source retention and change detection independent of Git history."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from pcu_select.pipeline.provenance import (
    capture_launch, complete_source_provenance, current_launch_reference, launch_scope,
)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    for name, text in {"src/pcu_select/model.py": "VALUE = 1\n",
                       "scripts/run.py": "print('run')\n",
                       "configs/run.yaml": "steps: 2\n",
                       "pyproject.toml": "[project]\nname = 'example'\n",
                       "requirements.lock": "numpy==1.0\n"}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_launch_without_git_retains_only_allowed_text(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("PCU_TEST_SECRET", "environment-secret-must-not-be-recorded")
    for name in (".env", "configs/secrets.json", "configs/.private.yaml", "result/run.json",
                 "scripts/runs/output.json", "src/pcu_select/__pycache__/cached.py"):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private")
    (checkout / "configs/weights.npy").write_bytes(b"binary")
    (checkout / "configs/link.json").symlink_to(checkout / "configs/secrets.json")
    workdir = tmp_path / "run"
    launch = capture_launch(workdir, source_root=checkout)
    assert launch["git"] == {"revision": None, "dirty": None}
    assert launch["argv"] == sys.argv and launch["cwd"] == str(Path.cwd())
    assert set(launch["files_sha256"]) == {"src/pcu_select/model.py", "scripts/run.py",
                                             "configs/run.yaml", "pyproject.toml", "requirements.lock"}
    assert "environment-secret" not in (workdir / "launch.json").read_text()
    with tarfile.open(workdir / "source_snapshot.tar.gz") as archive:
        assert set(archive.getnames()) == set(launch["files_sha256"])
        for member in archive.getmembers():
            assert member.isfile() and not member.name.startswith("/")
            data = archive.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest() == launch["files_sha256"][member.name]
    completed = complete_source_provenance(workdir, launch)
    assert completed["source_check"]["changed_since_launch"] is False
    assert completed["source_sha256"] == launch["source_sha256"]


def test_source_change_does_not_replace_launch_version(checkout, tmp_path):
    workdir = tmp_path / "run"
    launch = capture_launch(workdir, source_root=checkout)
    initial_manifest = (workdir / "launch.json").read_bytes()
    (checkout / "src/pcu_select/model.py").write_text("VALUE = 2\n")
    (checkout / "scripts/new.py").write_text("print('new')\n")
    (checkout / "configs/run.yaml").unlink()
    completed = complete_source_provenance(workdir, launch)
    check = completed["source_check"]
    assert check["changed_since_launch"] is True
    assert check["modified"] == ["src/pcu_select/model.py"]
    assert check["added"] == ["scripts/new.py"]
    assert check["removed"] == ["configs/run.yaml"]
    assert completed["source_sha256"] == launch["source_sha256"]
    assert (workdir / "launch.json").read_bytes() == initial_manifest
    with tarfile.open(workdir / "source_snapshot.tar.gz") as archive:
        assert archive.extractfile("src/pcu_select/model.py").read() == b"VALUE = 1\n"
    for name, digest in completed["launch_artifacts_sha256"].items():
        assert hashlib.sha256((workdir / name).read_bytes()).hexdigest() == digest


def test_git_checkout_records_revision_and_dirty_state(checkout, tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git is optional and is not installed")

    def git(*args):
        return subprocess.run(["git", "-C", str(checkout), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "initial sources")
    launch = capture_launch(tmp_path / "clean_run", source_root=checkout)
    assert launch["git"] == {"revision": git("rev-parse", "HEAD"), "dirty": False}
    (checkout / "src/pcu_select/model.py").write_text("VALUE = 2\n")
    dirty = capture_launch(tmp_path / "dirty_run", source_root=checkout)
    assert dirty["git"] == {"revision": launch["git"]["revision"], "dirty": True}


@pytest.mark.parametrize("artifact", ["launch.json", "source_snapshot.tar.gz"])
def test_modified_launch_artifacts_are_rejected(checkout, tmp_path, artifact):
    workdir = tmp_path / "run"
    launch = capture_launch(workdir, source_root=checkout)
    path = workdir / artifact
    if artifact.endswith("json"):
        path.write_text(json.dumps({**launch, "argv": ["changed"]}))
    else:
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed during execution"):
        complete_source_provenance(workdir, launch)


def test_launch_is_written_before_model_configuration_is_loaded(tmp_path, monkeypatch):
    from transformers import AutoConfig
    from pcu_select.pipeline.full import run_full_pipeline

    data = tmp_path / "input.jsonl"
    data.write_text('{}\n')
    workdir = tmp_path / "run"
    config = {"pool": {"path": str(data)}, "model": "unloaded-model",
              "tasks": [{"name": "gsm8k", "train": str(data), "eval": str(data)}]}

    def stop_before_load(*args, **kwargs):
        assert (workdir / "launch.json").is_file()
        assert (workdir / "source_snapshot.tar.gz").is_file()
        raise RuntimeError("stopped before model load")

    monkeypatch.setattr(AutoConfig, "from_pretrained", stop_before_load)
    with pytest.raises(RuntimeError, match="stopped before model load"):
        run_full_pipeline(config, workdir)
    assert not (workdir / "completed.json").exists()
    outcome = json.loads((workdir / "outcome.json").read_text())
    assert outcome["status"] == "failed" and outcome["exception_type"] == "RuntimeError"
    assert current_launch_reference() is None


def test_data_preparation_failure_retains_the_request_and_outcome(tmp_path, monkeypatch):
    import pcu_select.pipeline.full as full

    workdir = tmp_path / "run"
    config = {"model": "unloaded-model", "data": {"manifest": "missing.json"}}

    def fail(_):
        assert (workdir / "launch.json").is_file()
        raise ValueError("data review incomplete")

    monkeypatch.setattr(full, "prepare_pipeline_data", fail)
    with pytest.raises(ValueError, match="data review incomplete"):
        full.run_full_pipeline(config, workdir)
    launch = json.loads((workdir / "launch.json").read_text())
    assert launch["command"]["arguments"]["config"] == config
    outcome = json.loads((workdir / "outcome.json").read_text())
    assert outcome["status"] == "failed" and outcome["exception_type"] == "ValueError"
    assert "source_provenance" in outcome
    assert not (workdir / "completed.json").exists()


def test_commands_sharing_workdir_retain_distinct_launches_and_result_links(checkout, tmp_path):
    from pcu_select.experiments.results import ResultRow, read_results, write_result

    workdir = tmp_path / "run"
    root_launch = capture_launch(workdir, source_root=checkout)
    original = (workdir / "launch.json").read_bytes()
    row = ResultRow("E1", "random", "p", "t", .1, 0, "model")
    paths = []
    for task in ("task_a", "task_b"):
        with launch_scope(workdir, entrypoint="encode_task.py",
                          arguments={"workdir": workdir, "task": task}, source_root=checkout) as path:
            assert (path / "launch.json").is_file()
            assert (path / "source_snapshot.tar.gz").is_file()
            write_result(workdir / "results.jsonl", row)
            paths.append(path)
        assert current_launch_reference() is None
    assert paths[0] != paths[1]
    assert (workdir / "launch.json").read_bytes() == original
    assert json.loads(original) == root_launch
    rows = read_results(workdir / "results.jsonl")
    for path, result in zip(paths, rows):
        reference = result.extra["launch"]
        assert reference["manifest"] == str(path / "launch.json")
        assert reference["manifest_sha256"] == hashlib.sha256((path / "launch.json").read_bytes()).hexdigest()
        launch = json.loads((path / "launch.json").read_text())
        assert launch["command"]["arguments"]["workdir"] == str(workdir)
        outcome = json.loads((path / "outcome.json").read_text())
        assert outcome["status"] == "succeeded"
        assert not outcome["source_provenance"]["source_check"]["changed_since_launch"]


def test_failed_command_retains_failure_and_changed_source(checkout, tmp_path):
    with pytest.raises(RuntimeError, match="model failed"):
        with launch_scope(tmp_path / "run", entrypoint="train.py", arguments={},
                          source_root=checkout) as path:
            (checkout / "src/pcu_select/model.py").write_text("VALUE = 3\n")
            raise RuntimeError("model failed")
    outcome = json.loads((path / "outcome.json").read_text())
    assert outcome["status"] == "failed" and outcome["exception_type"] == "RuntimeError"
    assert outcome["source_provenance"]["source_check"]["modified"] == ["src/pcu_select/model.py"]
    assert current_launch_reference() is None


def test_failure_is_not_masked_by_altered_provenance(checkout, tmp_path):
    with pytest.raises(RuntimeError, match="original failure"):
        with launch_scope(tmp_path / "run", entrypoint="train.py", arguments={},
                          source_root=checkout) as path:
            (path / "launch.json").write_text("{}")
            raise RuntimeError("original failure")
    outcome = json.loads((path / "outcome.json").read_text())
    assert outcome["status"] == "failed" and outcome["provenance_error"] == "ValueError"


@pytest.mark.parametrize("script", ["run_e1", "run_e2", "run_e3", "run_e4", "run_e5"])
def test_experiment_launch_is_saved_before_context_load(script, tmp_path, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    module = importlib.import_module(script)
    workdir = tmp_path / "run"
    flags = {"run_e3": ["--scorer-variants"], "run_e5": ["--allow-uncalibrated-only"]}
    monkeypatch.setattr(sys, "argv", [script + ".py", "--workdir", str(workdir),
                        "--pool", "unloaded-pool", "--eval-dir", "unloaded-eval",
                        "--budgets", ".1", *flags.get(script, [])])

    def stop_before_load(*args, **kwargs):
        reference = current_launch_reference()
        assert reference is not None
        path = Path(reference["manifest"]).parent
        assert (path / "source_snapshot.tar.gz").is_file()
        raise RuntimeError("stopped before context load")

    monkeypatch.setattr(module, "RunContext", stop_before_load)
    with pytest.raises(RuntimeError, match="stopped before context load"):
        module.main()
    launches = list((workdir / "launches").glob("*/outcome.json"))
    assert len(launches) == 1
    assert json.loads(launches[0].read_text())["status"] == "failed"


def test_offline_launch_is_saved_before_model_resolution(tmp_path, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("build_features")
    workdir = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["build_features.py", "--workdir", str(workdir),
                                    "--pool", "unloaded-pool"])

    def stop_before_load(*args, **kwargs):
        reference = current_launch_reference()
        assert reference is not None and Path(reference["manifest"]).is_file()
        raise RuntimeError("stopped before model resolution")

    monkeypatch.setattr(module, "resolve_model", stop_before_load)
    with pytest.raises(RuntimeError, match="stopped before model resolution"):
        module.main()
