#!/usr/bin/env bash
#TPUQ --pool=il-euw4-v5e
#TPUQ --bucket=gs://soe-iliad-kevin-euw4
#TPUQ --chips=1
#TPUQ --array=0-8%9
set -euo pipefail
cd state
source tpu/setup.sh

tasks=(square can tool_hang)
index=${TPUQ_ARRAY_TASK_ID:?}
task=${tasks[$((index / 3))]}
seed=$((index % 3 + 1))
kind=mh
case "$task" in
    square) dataset=ogpo/datasets/74fa018461f479cd9fd15b924a16103012096203/square/mh/low_dim_v15.hdf5; expected=da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d ;;
    can) dataset=expos/gsbr/datasets/74fa018461f479cd9fd15b924a16103012096203/can/mh/low_dim_v15.hdf5; expected=c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7 ;;
    tool_hang) kind=ph; dataset=ogpo/datasets/74fa018461f479cd9fd15b924a16103012096203/tool_hang/ph/low_dim_v15.hdf5; expected=c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4 ;;
esac
data_dir="$HOME/.robomimic/$task/$kind"
mkdir -p "$data_dir"
(
    flock -x 9
    if ! echo "$expected  $data_dir/low_dim_v15.hdf5" | sha256sum --check --status; then
        gcloud storage cp "$TPUQ_BUCKET/$dataset" "$data_dir/low_dim_v15.hdf5.partial" --quiet
        echo "$expected  $data_dir/low_dim_v15.hdf5.partial" | sha256sum --check
        mv "$data_dir/low_dim_v15.hdf5.partial" "$data_dir/low_dim_v15.hdf5"
    fi
) 9>"$data_dir/.download.lock"

group=${GSBR_GROUP:-gsbr-official-robomimic}
run_dir="$HOME/.cache/gsbr-runs/$group/$task-s$seed"
mkdir -p "$run_dir"
export WANDB_ENTITY=kevinon-stanford-university
# Execute the resolved trainer command directly so SIGTERM reaches its handler.
exec python - "$task-$kind-low_dim" "$seed" "$group" "$run_dir" "$TPUQ_BUCKET" <<'PY'
import argparse, os, sys
from train import command
task, seed, group, directory, bucket = sys.argv[1:]
args = argparse.Namespace(task=task, method='gsbr', seed=int(seed), bc_steps=1000000,
    base_policy_checkpoint=None, base_policy_step=1000000, data_dir=None,
    wandb=True, dry_run=False)
overrides = [f'--save_dir={directory}', f'--wandb_run_group={group}', '--wandb_project=expos',
    f'--checkpoint_uri={bucket}/gsbr/{group}/{task}/seed-{seed}',
    '--render_videos=false', '--video_episodes=0']
cmd = command(args, overrides)
os.execv(cmd[0], cmd)
PY
