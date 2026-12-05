# GSBR matched RoboMimic PH protocol

`robomimic_matched.py` loads the official GSBR task JSONs through `recipe.py`
and `base_recipe.py`, then applies the comparison settings below. It calls
`main.py` directly because `train.py` requires a BC checkpoint or positive BC
budget. The base starts randomly initialized and learns online.

| Task | Dataset selection | Episode horizon | Alpha | Train maximum | Report point |
| --- | --- | --- | --- | --- | --- |
| Can PH | Numerically first 50 demos | 400 | 0.1 | 300k | 300k |
| Square PH | Numerically first 100 demos | 400 | 3 | 300k | 300k |
| ToolHang PH | All 200 demos | 700 | 1 | 300k | 250k |
| Lift PH | Numerically first 5 demos | 400 | 0.1 | 300k | 300k |

The official release has no Lift recipe. Lift reuses the official Can recipe
(including alpha 0.1 and learning rates), with the same matched overrides below;
it is an extension of the released method, not an official Lift configuration.

All tasks use seeds 1/2/3, zero offline BC/RL updates, no base-policy prefill,
5k online warmup, action chunk 1, discount 0.99, half offline/half replay
batches of 256, and UTD20 for both actor and critics. After each trained
primitive environment step's 20 RL updates, `--update_flow=true` performs
exactly one base update on the final mixed batch. The existing warmup boundary
starts updates at online step 5000. Timeout transitions bootstrap.

Actor width/depth 512×4, N=8 and 16 flow steps remain official defaults; base
width/depth becomes 512×6 and tube quantile becomes 0.1. Actor/critic and base
learning rates remain their source recipe defaults (all are 3e-4).
Evaluations use 100 episodes every 25k, and checkpoints save every 5k.
Other settings, including critic architecture and reward handling, retain the
released recipe. This matched launcher uses the same original v1.4.1 PH
HDF5 arrays and simulator overlay as the in-house comparison, with MuJoCo2.3.2.
The original official v1.5 launcher and its dependency lock remain unchanged.

Preview or run one task from `state/`:

```bash
python experiments/robomimic_matched.py --task can --seed 1 \
  --dataset-path=/path/to/can/low_dim_v141.hdf5 --dry-run
python experiments/robomimic_matched.py --task can --seed 1 \
  --dataset-path=/path/to/can/low_dim_v141.hdf5
```

`--dataset-path` is required by this experiment launcher and supplies original
HDF5 arrays and environment metadata to both training and evaluation. Local
execution requires the matched simulator runtime described below. The general
trainer still defaults to its official `~/.robomimic/.../low_dim_v15.hdf5` path
when `--robomimic_dataset_path` is omitted.
`--robomimic_num_demos=0` preserves the full-data loader default; positive N
selects demos by numeric demo index. `--robomimic_episode_horizon` changes the
training, single-evaluation and vector-evaluation limits together. Without
this flag the official per-task episode limits remain unchanged.

From the repository root, the twelve-run TPUQ array is:

```bash
tpuq --config "$HOME/Library/Application Support/tpuq-iliad/config.toml" \
  submit state/tpu/launch_robomimic_matched.sh --repo git@github.com:kevin-on/gsbr.git \
  --commit '<pushed-commit>' --name gsbr-official-robomimic-matched
```

`tpu/setup_robomimic_matched.sh` reuses `tpu/setup.sh` in a separate cache,
then installs MuJoCo2.3.2 and the checksum-verified historical simulator overlay
(robosuite commit `de64fa5935f9f30ce01b36a3ef1a3242060b9cdb`, robomimic commit
`dde3a6e74886e0768cedf18f8f9c813d47d31ebd`). The existing overlay includes its
Python compatibility patch. JAX0.4.38/Flax0.10.0 and other learner dependencies
retain their official lock. A setup lock and completion marker prevent later
array tasks from reinstalling dependencies beneath a running process.
The launcher uses EUW4 preemptible v5e one-chip workers and existing checkpoint
recovery. Indices 0–2 are Can, 3–5 Square, 6–8 ToolHang (seeds 1–3).
Lift is appended at indices 9–11 (seeds 1–3), preserving the original mapping.
The launcher stages pinned SHA256-verified original PH HDF5 artifacts and writes to
`gs://soe-iliad-kevin-euw4/gsbr/gsbr-official-robomimic-matched/` by default.
Keep the commit, group, task, seed and checkpoint prefix unchanged when
retrying a preempted run. For a fresh experiment, set `GSBR_GROUP` in the
submitted launcher script before its `group=` assignment and push that change.
TPUQ submit has no `--env` option; do not rely on a local `GSBR_GROUP` export
being forwarded to workers.

GCS publishes `LATEST` only after learner (including base/optimizers/learner
RNG), replay, flags and W&B ID are uploaded. Auto-resume restores the latest
complete snapshot; SIGTERM requests a save at the next loop boundary.
Abrupt loss rolls back to the last published snapshot. Existing recovery
resets the simulator episode and collection/NumPy sampling RNGs; it does not
provide bitwise continuation. GCS retains saved snapshots and local model
checkpoints accumulate; the existing local replay retention is unchanged.
No TPU jobs are submitted by dry-run or by preparing these files.

Validation (CPU; simulator imports are stubbed only in the dataset unit tests):

```bash
python -m pytest tests/test_robomimic_matched.py tests/test_training_phases.py \
  tests/test_trainer.py tests/test_checkpoint_storage.py -q
```

These checks cover numeric first-N selection, every transition field, episode
horizon propagation, official recipe defaults, 20:1 RL/base update counts,
warmup, model/replay resume, and interrupted GCS publication. A separate CPU
simulator smoke passed construction, reset and two steps for all three tasks
using original v1.4 metadata, Python3.11.16, NumPy1.26.4, MuJoCo2.3.2 and
Robosuite1.4.1 (finite 23/23/53-dimensional observations and 7D actions).
Full TPU update/evaluation/save/restore validation remains to be run.
