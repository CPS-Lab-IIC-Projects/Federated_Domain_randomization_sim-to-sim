"""Evaluate one SAC checkpoint with nominal or explicitly supplied physics."""
import argparse
import json
import sys

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401
from stable_baselines3 import SAC


def apply_fixed_physics(env, physics):
    """Apply fixed physics values (mass, friction, gravity_z) to the unwrapped sim.

    Must be called after env.reset() so the sim is initialized.
    """
    sim = env.unwrapped.sim
    physics_client = sim.physics_client
    object_id = sim._bodies_idx["object"]

    if "mass" in physics:
        physics_client.changeDynamics(bodyUniqueId=object_id, linkIndex=-1,
                                       mass=physics["mass"])
    if "friction" in physics:
        physics_client.changeDynamics(bodyUniqueId=object_id, linkIndex=-1,
                                       lateralFriction=physics["friction"])
    if "gravity_z" in physics:
        physics_client.setGravity(0, 0, physics["gravity_z"])


def run_episode(model, env, observation):
    """Return the total reward and terminal success flag from a deterministic rollout."""
    total_reward = 0.0
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            return total_reward, bool(info["is_success"])


def evaluate(model, env, n_episodes, physics=None, seed=0):
    rewards, successes = [], []
    for episode_seed in range(seed, seed + n_episodes):
        observation, _ = env.reset(seed=episode_seed)
        if physics is not None:
            apply_fixed_physics(env, physics)
        reward, success = run_episode(model, env, observation)
        rewards.append(reward)
        successes.append(success)
    return np.asarray(rewards), np.asarray(successes)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained SB3 model.")
    parser.add_argument("--model", required=True, help="Path to the model .zip file")
    parser.add_argument("--env", required=True, help="Gymnasium environment ID")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for evaluation")
    parser.add_argument("--physics-file", type=str, default=None,
                        help="JSON file with fixed physics values to apply (mass, friction, gravity_z)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    physics = None
    if args.physics_file:
        with open(args.physics_file) as f:
            physics = json.load(f)
        if not isinstance(physics, dict) or not any(
            key in physics for key in ("mass", "friction", "gravity_z")
        ):
            parser.error("Physics file must contain mass, friction or gravity_z at the top level. A held_out_sets collection must be evaluated one scenario at a time.")
        print(f"Physics overrides loaded from {args.physics_file}: {physics}")

    env = gym.make(args.env)
    model = SAC.load(args.model, env=env, device="cpu")

    rewards, successes = evaluate(model, env, args.episodes, physics=physics, seed=args.seed)

    mean_reward = rewards.mean()
    std_reward = rewards.std()
    success_rate = successes.mean()

    print(f"Evaluation over {args.episodes} episodes")
    print(f"Model: {args.model}")
    print(f"Env:   {args.env}")
    print(f"Seed:  {args.seed}")
    print(f"Mean reward:  {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Success rate: {success_rate:.1%} ({int(successes.sum())}/{args.episodes})")
    if physics:
        print(f"Physics:      {physics}")


    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
