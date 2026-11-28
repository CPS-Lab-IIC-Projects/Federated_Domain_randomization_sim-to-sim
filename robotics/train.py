"""Train or resume fixed-physics and centralized SAC+HER policies."""
import argparse
import datetime
import json
import os
import platform
import sys

import gymnasium as gym
import panda_gym  # noqa: F401
import stable_baselines3 as sb3
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from .callbacks import AtomicCheckpointCallback, ProgressLogCallback
from .physics_randomization_wrapper import PhysicsRandomizationWrapper


def build_run_id(env_id, algo, her_on, condition, seed, lr, ent_coef, buffer_size):
    """Build a unique, human-readable run identifier from the full config.

    Example: pickandplace_sac_her_baseline_seed0_lr0.0003_entauto_buf1000000
    """
    env_short = env_id.lower().replace("panda", "").replace("-v3", "").replace("-", "")
    algo_short = algo.lower()
    her_tag = "her" if her_on else "noher"
    ent_tag = f"ent{ent_coef}"
    return (
        f"{env_short}_{algo_short}_{her_tag}_{condition}_seed{seed}"
        f"_lr{lr}_{ent_tag}_buf{buffer_size}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train SAC on PandaPickAndPlace with HER."
    )
    parser.add_argument(
        "--condition",
        choices=["baseline", "domain_randomized"],
        default="baseline",
        help="Training condition (default: baseline)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=2_000_000,
        help="Total target timesteps for the whole run",
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default="PandaPickAndPlace-v3",
        help="Environment ID",
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/models/", help="Directory to save models"
    )
    parser.add_argument(
        "--log-dir", type=str, default="outputs/logs/", help="Directory to save tensorboard logs"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.0003, help="Learning rate for SAC"
    )
    parser.add_argument(
        "--ent-coef",
        type=str,
        default="auto",
        help="Entropy coefficient for SAC ('auto' or fixed float)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=1_000_000,
        help="Replay buffer size (default: 1_000_000)",
    )
    parser.add_argument(
        "--no-her",
        action="store_true",
        help="Skip HER replay buffer, use SB3 default (DictReplayBuffer)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint for this run_id",
    )

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    ent_coef = args.ent_coef if args.ent_coef == "auto" else float(args.ent_coef)

    run_id = build_run_id(
        env_id=args.env_id,
        algo="sac",
        her_on=(not args.no_her),
        condition=args.condition,
        seed=args.seed,
        lr=args.learning_rate,
        ent_coef=args.ent_coef,
        buffer_size=args.buffer_size,
    )
    print(f"Run ID: {run_id}")

    model_final_path = os.path.join(args.save_dir, f"{run_id}.zip")
    buffer_final_path = os.path.join(args.save_dir, f"{run_id}_replay_buffer.pkl")
    config_path = os.path.join(args.save_dir, f"{run_id}_config.json")
    latest_model_path = os.path.join(args.save_dir, f"{run_id}_latest.zip")
    latest_buffer_path = os.path.join(args.save_dir, f"{run_id}_latest_replay_buffer.pkl")
    eval_log_dir = os.path.join(args.save_dir, f"{run_id}_eval")
    tb_log_name = run_id

    if not args.resume:
        guard_files = [
            (model_final_path, "Final model"),
            (latest_model_path, "Latest model checkpoint"),
            (buffer_final_path, "Final replay buffer"),
            (latest_buffer_path, "Latest replay buffer checkpoint"),
            (config_path, "Config JSON"),
        ]
        existing = [f"{label}: {path}" for path, label in guard_files if os.path.exists(path)]
        if existing:
            print(f"ERROR: Existing artifacts found for run_id '{run_id}':", file=sys.stderr)
            for item in existing:
                print(f"  - {item}", file=sys.stderr)
            print("Refusing to overwrite without --resume. Use --resume to continue or remove old files manually.", file=sys.stderr)
            sys.exit(1)

    env = gym.make(args.env_id)
    if args.condition == "domain_randomized":
        env = PhysicsRandomizationWrapper(env, seed=args.seed)

    eval_env = Monitor(gym.make(args.env_id))

    sac_kwargs = dict(
        policy="MultiInputPolicy",
        env=env,
        seed=args.seed,
        tensorboard_log=args.log_dir,
        device="cpu",
        learning_rate=args.learning_rate,
        ent_coef=ent_coef,
        buffer_size=args.buffer_size,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
    )

    her_kwargs = None
    if not args.no_her:
        her_kwargs = dict(n_sampled_goal=4, goal_selection_strategy="future")
        sac_kwargs["replay_buffer_class"] = HerReplayBuffer
        sac_kwargs["replay_buffer_kwargs"] = her_kwargs

    if args.resume:
        if not os.path.exists(latest_model_path):
            print(f"ERROR: --resume set but latest model not found: {latest_model_path}", file=sys.stderr)
            sys.exit(1)
        if not os.path.exists(latest_buffer_path):
            print(f"ERROR: --resume set but latest replay buffer not found: {latest_buffer_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Loading model from: {latest_model_path}")
        model = SAC.load(latest_model_path, env=env, device="cpu")

        model.load_replay_buffer(latest_buffer_path)

        print("Restored replay buffer:")
        print(f"  model.num_timesteps         : {model.num_timesteps}")
        print(f"  replay buffer class name    : {type(model.replay_buffer).__name__}")
        print(f"  buffer fill count (size())  : {model.replay_buffer.size()}")

        target = args.total_timesteps
        remaining = target - model.num_timesteps
        if remaining <= 0:
            print(f"Model already at/after target timesteps ({model.num_timesteps} >= {target}). Nothing to train.")
            env.close()
            eval_env.close()
            sys.exit(0)

        total_timesteps_to_learn = remaining
        reset_num_timesteps = False
        print(f"Resuming: current step {model.num_timesteps}, target {target}, training for {remaining} steps.")
    else:
        model = SAC(**sac_kwargs)
        total_timesteps_to_learn = args.total_timesteps
        reset_num_timesteps = True

    replay_buffer_class_name = type(model.replay_buffer).__name__
    actual_buffer_size = model.replay_buffer.buffer_size

    if not args.resume:
        config = {
            "run_id": run_id,
            "env_id": args.env_id,
            "algo": "SAC",
            "condition": args.condition,
            "seed": args.seed,
            "total_timesteps": args.total_timesteps,
            "start_time": datetime.datetime.now().isoformat(),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "sb3_version": sb3.__version__,
            "panda_gym_version": panda_gym.__version__,
            "sac_hyperparameters": {
                "learning_rate": args.learning_rate,
                "ent_coef": args.ent_coef,
                "gamma": model.gamma,
                "tau": model.tau,
                "batch_size": model.batch_size,
                "buffer_size": model.buffer_size,
                "learning_starts": model.learning_starts,
                "train_freq": str(model.train_freq),
                "gradient_steps": model.gradient_steps,
                "target_entropy": str(model.target_entropy),
                "use_sde": model.use_sde,
                "policy": "MultiInputPolicy",
                "device": str(model.device),
            },
            "replay_buffer_class": replay_buffer_class_name,
            "replay_buffer_buffer_size": actual_buffer_size,
            "resumes": [],
        }
        if her_kwargs is not None:
            config["her_kwargs"] = {
                "n_sampled_goal": her_kwargs["n_sampled_goal"],
                "goal_selection_strategy": her_kwargs["goal_selection_strategy"],
            }
        if args.condition == "domain_randomized":
            config["physics_randomization"] = {
                "mass_scale": list(env.mass_scale),
                "friction_scale": list(env.friction_scale),
                "gravity_z": list(env.gravity_z),
                "sampling": "independent uniform per episode",
            }

        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"Config saved: {config_path}")
    else:
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {"run_id": run_id}

        config.setdefault("resumes", []).append({
            "time": datetime.datetime.now().isoformat(),
            "num_timesteps_at_resume": model.num_timesteps,
            "hostname": platform.node(),
        })

        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"Config updated with resume entry: {config_path}")

    print(f"Replay buffer class: {replay_buffer_class_name}")
    print(f"Buffer size: {actual_buffer_size}")
    print(f"Training configuration: {config_path}")

    os.makedirs(eval_log_dir, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=None,
        log_path=eval_log_dir,
        eval_freq=50_000,
        n_eval_episodes=50,
        deterministic=True,
        verbose=1,
    )

    checkpoint_callback = AtomicCheckpointCallback(
        save_freq=100_000,
        save_dir=args.save_dir,
        run_id=run_id,
        verbose=1,
    )

    progress_callback = ProgressLogCallback(log_freq=10_000)

    callbacks = CallbackList([eval_callback, checkpoint_callback, progress_callback])

    model.learn(
        total_timesteps=total_timesteps_to_learn,
        progress_bar=True,
        tb_log_name=tb_log_name,
        callback=callbacks,
        reset_num_timesteps=reset_num_timesteps,
    )

    model.save(model_final_path)
    print(f"Final model saved: {model_final_path}")

    model.save_replay_buffer(buffer_final_path)
    print(f"Final replay buffer saved: {buffer_final_path}")

    checkpoint_callback.save_checkpoint(model, model.num_timesteps)
    print(f"Latest checkpoint updated at step {model.num_timesteps}")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
