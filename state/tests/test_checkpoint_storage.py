import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils import checkpoint_storage


@pytest.fixture
def remote(monkeypatch):
    objects, blobs, writes = {}, {}, []

    def blob(name):
        def upload(data):
            objects[name] = data
            writes.append(name)

        if name not in blobs:
            blobs[name] = SimpleNamespace(
                upload_from_filename=Mock(
                    side_effect=lambda filename: upload(Path(filename).read_bytes())
                ),
                upload_from_string=Mock(
                    side_effect=lambda text, **kwargs: upload(text.encode())
                ),
                exists=Mock(side_effect=lambda: name in objects),
                download_as_text=Mock(side_effect=lambda: objects[name].decode()),
                download_to_filename=Mock(
                    side_effect=lambda filename: Path(filename).write_bytes(objects[name])
                ),
            )
        return blobs[name]

    bucket = SimpleNamespace(blob=blob)
    monkeypatch.setattr(checkpoint_storage, "_bucket", lambda uri: (bucket, "run"))
    return objects, bucket, writes


def write_snapshot(directory, step, replay=True):
    directory.mkdir(exist_ok=True)
    files = {
        f"params_{step}.pkl": f"agent-{step}".encode(),
        "flags.json": json.dumps({"seed": step}).encode(),
        "wandb_run_id.txt": b"same-run-id",
    }
    if replay:
        files[f"replay_buffer_{step}.pkl"] = f"replay-{step}".encode()
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return files


@pytest.mark.parametrize("replay", [False, True])
def test_fresh_vm_downloads_only_published_checkpoint(tmp_path, remote, replay):
    objects, _, writes = remote
    source, restored = tmp_path / "source", tmp_path / "restored"
    files = write_snapshot(source, 2, replay)
    checkpoint_storage.upload_checkpoint(source, "gs://bucket/run", 2, replay)
    assert writes[-1] == "run/LATEST"
    assert json.loads(objects["run/LATEST"]) == {"step": 2, "files": list(files)}
    # A later interrupted upload must not be mistaken for a published checkpoint.
    objects["run/99/params_99.pkl"] = b"unfinished"
    restored.mkdir()
    checkpoint_storage.download_checkpoint(restored, "gs://bucket/run")
    assert {path.name: path.read_bytes() for path in restored.iterdir()} == files


def test_failed_replay_upload_preserves_previous_snapshot(tmp_path, remote):
    objects, bucket, _ = remote
    source, restored = tmp_path / "source", tmp_path / "restored"
    previous = write_snapshot(source, 1)
    checkpoint_storage.upload_checkpoint(source, "gs://bucket/run", 1, True)
    marker = objects["run/LATEST"]
    write_snapshot(source, 2)
    bucket.blob("run/2/replay_buffer_2.pkl").upload_from_filename.side_effect = (
        OSError("upload interrupted")
    )
    with pytest.raises(OSError, match="upload interrupted"):
        checkpoint_storage.upload_checkpoint(source, "gs://bucket/run", 2, True)
    assert "run/2/params_2.pkl" in objects
    assert objects["run/LATEST"] == marker
    restored.mkdir()
    checkpoint_storage.download_checkpoint(restored, "gs://bucket/run")
    assert {path.name: path.read_bytes() for path in restored.iterdir()} == previous


def test_absent_marker_starts_fresh_but_access_errors_propagate(tmp_path, remote):
    _, bucket, _ = remote
    checkpoint_storage.download_checkpoint(tmp_path, "gs://bucket/run")
    assert not list(tmp_path.iterdir())
    bucket.blob("run/LATEST").exists.side_effect = PermissionError("access denied")
    with pytest.raises(PermissionError, match="access denied"):
        checkpoint_storage.download_checkpoint(tmp_path, "gs://bucket/run")
