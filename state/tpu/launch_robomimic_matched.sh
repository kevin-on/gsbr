#!/usr/bin/env bash
#TPUQ --pool=il-euw4-v5e
#TPUQ --bucket=gs://soe-iliad-kevin-euw4
#TPUQ --chips=1
#TPUQ --array=0-11
set -euo pipefail
cd state
source tpu/setup_robomimic_matched.sh

tasks=(can square tool_hang lift)
index=${TPUQ_ARRAY_TASK_ID:?}
task=${tasks[$((index / 3))]}
seed=$((index % 3 + 1))
kind=ph
case "$task" in
    can) expected=6ce6e6c7f60b04e3fd180327de7c2dbe456373efe4b2682299cb2350fdc68cdd ;;
    square) expected=afc1fc1bd72193d1fd89c689b738cb9eb1a17352217aea2a2e029ccc49eefcbd ;;
    tool_hang) expected=f06538a0634d6c39f9621e044450916371fae12dd82c30343f13ece0f20b886c ;;
    lift) expected=e11f940bf6e70573e371699aa0c615094b6aeeaaf3ffd60f8777a4c68573b50f ;;
    *) echo "Unsupported task: $task" >&2; exit 1 ;;
esac
dataset="expos/robomimic-ph/data/$task/low_dim_v141.hdf5"
data_dir="$HOME/.cache/gsbr-matched-data/$task/$kind"
mkdir -p "$data_dir"
(
    flock -x 9
    if ! echo "$expected  $data_dir/low_dim_v141.hdf5" | sha256sum --check --status; then
        gcloud storage cp "$TPUQ_BUCKET/$dataset" "$data_dir/low_dim_v141.hdf5.partial" --quiet
        echo "$expected  $data_dir/low_dim_v141.hdf5.partial" | sha256sum --check
        mv "$data_dir/low_dim_v141.hdf5.partial" "$data_dir/low_dim_v141.hdf5"
    fi
) 9>"$data_dir/.download.lock"

group=${GSBR_GROUP:-gsbr-official-robomimic-matched}
run_dir="$HOME/.cache/gsbr-runs/$group/$task-s$seed"
mkdir -p "$run_dir"
export WANDB_ENTITY=kevinon-stanford-university
# exec preserves the trainer's SIGTERM checkpoint handler.
exec python experiments/robomimic_matched.py \
    --task="$task" --seed="$seed" --group="$group" --save-dir="$run_dir" \
    --dataset-path="$data_dir/low_dim_v141.hdf5" \
    --checkpoint-uri="$TPUQ_BUCKET/gsbr/$group/$task/seed-$seed"
