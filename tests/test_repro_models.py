import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "prepare_repro_models", Path(__file__).resolve().parents[1] / "scripts/prepare_repro_models.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_model_preparation_writes_local_paths_and_versions(tmp_path, monkeypatch):
    requested = []

    def download(*, repo_id, revision, cache_dir, allow_patterns):
        requested.append((repo_id, revision))
        assert allow_patterns == ["config.json", "model.safetensors"]
        path = Path(cache_dir) / revision
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(repo_id.encode())
        return str(path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr("huggingface_hub.list_repo_files", lambda *args, **kwargs: [
        "config.json", "model.safetensors", "pytorch_model.bin", "onnx/model.onnx",
        "openvino/openvino_model.bin"])
    config = tmp_path / "source.json"
    config.write_text(json.dumps({"model": "org/backbone", "offline": {
        "semantic_model": "org/semantic"}, "target": {"world_size": 8}}))
    output = tmp_path / "pinned.json"
    versions = module.prepare_models(config_path=config, output_config=output,
        cache_dir=tmp_path / "models", model_revision="a" * 40, semantic_revision="b" * 40)
    pinned = json.loads(output.read_text())
    assert requested == [("org/backbone", "a" * 40), ("org/semantic", "b" * 40)]
    assert Path(pinned["model"]).is_dir()
    assert Path(pinned["offline"]["semantic_model"]).is_dir()
    assert pinned["target"]["world_size"] == 8
    assert pinned["model_versions"] == versions == {
        "backbone": {"repo_id": "org/backbone", "revision": "a" * 40},
        "semantic": {"repo_id": "org/semantic", "revision": "b" * 40},
    }
    assert "model_snapshots" not in pinned
    assert not output.with_suffix(".models.json").exists()
    with pytest.raises(FileExistsError):
        module.prepare_models(config_path=config, output_config=output,
            cache_dir=tmp_path / "models", model_revision="a" * 40, semantic_revision="b" * 40)
    assert len(requested) == 2


def test_model_preparation_requires_a_fixed_commit(tmp_path):
    with pytest.raises(ValueError, match="immutable"):
        module.prepare_models(config_path=tmp_path / "missing.json",
            output_config=tmp_path / "pinned.json", cache_dir=tmp_path / "models",
            model_revision="main", semantic_revision="a" * 40)


def test_snapshot_files_preserve_tokenizers_and_modules_but_avoid_duplicate_weights():
    files = ["config.json", "tokenizer.model", "tokenizer.json", "vocab.txt", "modules.json",
             "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/pytorch_model.bin",
             "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
             "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
             "onnx/model.onnx", "onnx/config.json", "openvino/openvino_model.bin",
             "original/consolidated.00.pth", "tf_model.h5", "flax_model.msgpack"]
    selected = module._snapshot_files(files)
    assert selected == sorted(files[:11])


def test_snapshot_files_support_bin_only_repositories():
    files = ["config.json", "pytorch_model-00001-of-00002.bin",
             "pytorch_model-00002-of-00002.bin", "pytorch_model.bin.index.json", "tokenizer.json"]
    assert module._snapshot_files(files) == sorted(files)


