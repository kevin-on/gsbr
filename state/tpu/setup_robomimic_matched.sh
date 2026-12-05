#!/usr/bin/env bash
# Source from state/; keep the original TPU environment unchanged.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa JAX_PLATFORMS=tpu
export PYTHONUNBUFFERED=1 WANDB__SERVICE_WAIT=300

digest=$(cat pyproject.toml uv.lock tpu/setup.sh tpu/setup_robomimic_matched.sh | sha256sum | cut -c1-16)
export GSBR_RUNTIME_DIR="$HOME/.cache/gsbr-matched-tpu/$digest"
mkdir -p "$GSBR_RUNTIME_DIR"
learner_digest=$(cat pyproject.toml uv.lock | sha256sum | cut -c1-16)
export UV_PROJECT_ENVIRONMENT="$GSBR_RUNTIME_DIR/env-$learner_digest"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PYTHONPATH="$GSBR_RUNTIME_DIR/overlay:$PWD"
(
    flock -x 8
    if [[ ! -f "$GSBR_RUNTIME_DIR/matched-ready" ]]; then
        # Install the existing locked learner dependencies in an isolated cache.
        source tpu/setup.sh
        "$runtime/uv" pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
            --no-deps 'mujoco==2.3.2' 'numba==0.67.0' 'llvmlite==0.49.0' 'termcolor==3.3.0'
        gcloud storage cp \
            gs://soe-iliad-kevin-euw4/expos/robomimic-ph/runtime/robomimic-141-overlay.tar \
            "$GSBR_RUNTIME_DIR/overlay.tar" --quiet
        echo '429f46d5024390491b046a30d91f05d10ba909e52a7c830245d814eb7759deac  '"$GSBR_RUNTIME_DIR/overlay.tar" | sha256sum --check
        mkdir -p "$GSBR_RUNTIME_DIR/overlay"
        # The archive also contains an old cp310 MuJoCo binary: use the wheel above.
        tar -xf "$GSBR_RUNTIME_DIR/overlay.tar" -C "$GSBR_RUNTIME_DIR/overlay" \
            robosuite robomimic
    fi
    export PYTHONPATH="$GSBR_RUNTIME_DIR/overlay:$PWD"
    python - <<'PY'
import importlib.metadata as md
import jax
import mujoco
import robomimic
import robosuite
assert jax.default_backend() == 'tpu'
assert md.version('jax') == '0.4.38'
assert md.version('flax') == '0.10.0'
assert mujoco.__version__ == '2.3.2'
assert robosuite.__version__ == '1.4.1'
print('MATCHED_RUNTIME', {'jax': jax.__version__, 'flax': md.version('flax'),
      'mujoco': mujoco.__version__, 'robosuite': robosuite.__version__,
      'robosuite_source': robosuite.__file__, 'robomimic_source': robomimic.__file__},
      jax.devices(), flush=True)
PY
    touch "$GSBR_RUNTIME_DIR/matched-ready"
) 8>"$GSBR_RUNTIME_DIR/matched.lock"
