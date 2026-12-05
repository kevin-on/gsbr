#!/usr/bin/env bash
# Run from state/ on an ILIAD TPUQ worker.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa JAX_PLATFORMS=tpu
export PYTHONUNBUFFERED=1 WANDB__SERVICE_WAIT=300

runtime="${GSBR_RUNTIME_DIR:-$HOME/.cache/gsbr-tpu}"
mkdir -p "$runtime"
(
    flock -x 9
    if ! echo 'ddd4baf37c19841d4486ec1eefabf6a2cf0c593ca8ee528c86afe9a217e7347c  '"$runtime/uv" | sha256sum --check --status; then
        gcloud storage cp gs://soe-iliad-kevin-euw4/ogpo/runtime/uv/0.11.11/a767848254391855c96df271e9ca8b7f72dd172d310460447853d25d907b9ae0.tar.gz "$runtime/uv.tar.gz" --quiet
        echo 'a767848254391855c96df271e9ca8b7f72dd172d310460447853d25d907b9ae0  '"$runtime/uv.tar.gz" | sha256sum --check
        tar -xzf "$runtime/uv.tar.gz" -C "$runtime" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
        echo 'ddd4baf37c19841d4486ec1eefabf6a2cf0c593ca8ee528c86afe9a217e7347c  '"$runtime/uv" | sha256sum --check
    fi
    if [[ ! -f "$runtime/system-ready" ]]; then
        sudo apt-get -o DPkg::Lock::Timeout=3600 update -qq
        sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=3600 install -y -qq libosmesa6 libgl1 libglib2.0-0 libegl1-mesa-dev cmake build-essential
        touch "$runtime/system-ready"
    fi
) 9>"$runtime/setup.lock"
digest=$(cat pyproject.toml uv.lock | sha256sum | cut -c1-16)
export UV_PROJECT_ENVIRONMENT="$runtime/env-$digest"
(
    flock -x 9
    "$runtime/uv" sync --locked --no-dev --extra tpu --extra robomimic --python 3.11
) 9>"$runtime/setup.lock"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH" PYTHONPATH="$PWD"
python - <<'PY'
import importlib.metadata as md
import jax
assert jax.default_backend() == 'tpu'
print('TPU_RUNTIME', {name: md.version(name) for name in
      ('jax', 'jaxlib', 'libtpu', 'flax', 'mujoco', 'robosuite')}, jax.devices(), flush=True)
PY
