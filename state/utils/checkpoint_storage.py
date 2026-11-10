"""Publish complete local checkpoints to GCS for TPU VM restarts."""

import json
import os
from pathlib import Path


def _bucket(uri):
    from google.cloud import storage

    name, prefix = uri.removeprefix("gs://").split("/", 1)
    return storage.Client().bucket(name), prefix.rstrip("/")


def upload_checkpoint(save_dir, uri, step, save_replay):
    files = [f"params_{step}.pkl", "flags.json", "wandb_run_id.txt"]
    if save_replay:
        files.append(f"replay_buffer_{step}.pkl")
    bucket, prefix = _bucket(uri)
    for name in files:
        bucket.blob(f"{prefix}/{step}/{name}").upload_from_filename(
            str(Path(save_dir) / name)
        )
    # A VM lost during upload leaves the preceding complete snapshot published.
    bucket.blob(f"{prefix}/LATEST").upload_from_string(
        json.dumps(dict(step=step, files=files)), content_type="application/json"
    )
    print(f"Published checkpoint {step} to {uri}", flush=True)


def download_checkpoint(save_dir, uri):
    bucket, prefix = _bucket(uri)
    latest = bucket.blob(f"{prefix}/LATEST")
    if not latest.exists():
        return
    snapshot = json.loads(latest.download_as_text())
    for name in snapshot["files"]:
        path = Path(save_dir) / name
        temporary = str(path) + ".download"
        bucket.blob(f"{prefix}/{snapshot['step']}/{name}").download_to_filename(
            temporary
        )
        os.replace(temporary, path)
    print(f"Downloaded checkpoint {snapshot['step']} from {uri}", flush=True)
