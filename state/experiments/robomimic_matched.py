"""Launch the matched PH comparison through the official recipe loaders."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(task, seed, save_dir, group, dataset_path, checkpoint_uri=None):
    if task == "can":
        recipe_task, num_demos, horizon = "can-mh-low_dim", 50, 400
    elif task == "square":
        recipe_task, num_demos, horizon = "square-mh-low_dim", 100, 400
    elif task == "tool_hang":
        recipe_task, num_demos, horizon = "tool_hang-ph-low_dim", 0, 700
    elif task == "lift":
        # The release has no Lift recipe; reuse Can's official learner settings.
        recipe_task, num_demos, horizon = "can-mh-low_dim", 5, 400
    else:
        raise ValueError(f"Unsupported task: {task}")
    recipe = ROOT / "configs" / recipe_task / "gsbr.json"
    settings = json.loads(recipe.read_text())["training"]
    settings.update(
        env_name=f"{task}-ph-low_dim", seed=seed, robomimic_num_demos=num_demos,
        robomimic_dataset_path=dataset_path,
        robomimic_episode_horizon=horizon, bc_steps=0, offline_steps=0,
        online_steps=300000, online_start_training=5000, random_steps=0,
        prefill_episodes=0, horizon_length=1, n_step=1, chunk_discount="step",
        utd=20, update_flow=True, actor_update_block=1, balanced_sampling=True,
        bootstrap_on_truncation=True, truncate_dataset_at_first_success=False,
        online_eval_interval=25000, eval_episodes=100, million_step_eval_episodes=100,
        online_save_interval=5000, save_online_buffer=True,
        save_dir=save_dir, wandb_run_group=group, wandb_project="expos",
        wandb_log_code=False, render_videos=False, video_episodes=0,
        auto_resume=True,
    )
    if checkpoint_uri:
        settings["checkpoint_uri"] = checkpoint_uri
    cmd = [
        sys.executable, str(ROOT / "main.py"),
        f"--agent=recipe.py:{recipe}", f"--base_policy=base_recipe.py:{recipe}",
        "--agent.discount=0.99", "--agent.batch_size=256",
        "--agent.actor_update_period=1", "--agent.tube_quantile=0.1",
        "--base_policy.hidden_dims=(512,512,512,512,512,512)",
        "--base_policy.batch_size=256",
    ]
    cmd.extend(
        f"--{key}={str(value).lower() if isinstance(value, bool) else value}"
        for key, value in settings.items() if value is not None
    )
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("can", "square", "tool_hang", "lift"), required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--save-dir", default="exp/robomimic-matched")
    parser.add_argument("--group", default="gsbr-official-robomimic-matched")
    parser.add_argument("--dataset-path", required=True, help="Original v1.4 PH HDF5 training data")
    parser.add_argument("--checkpoint-uri")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cmd = command(args.task, args.seed, args.save_dir, args.group, args.dataset_path, args.checkpoint_uri)
    if args.dry_run:
        print(shlex.join(cmd))
    else:
        os.chdir(ROOT)
        os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
