"""Measure nominal success by the initial height of the goal."""
import argparse
import csv
from datetime import datetime

import gymnasium as gym
import numpy as np
import panda_gym  # Register the Panda environment.
from stable_baselines3 import SAC

from .evaluate import run_episode
from .experiment import CHECKPOINTS, ENVIRONMENT, ROOT

LABELS = ("Table level", "Up to 5 cm", "Above 5 cm")


def count_by_height(policy, env, episodes):
    counts = np.zeros((len(LABELS), 2), dtype=int)
    task = env.unwrapped.task
    for seed in range(10000, 10000 + episodes):
        observation, _ = env.reset(seed=seed)
        height = observation["desired_goal"][2] - task.object_size / 2
        group = 0 if abs(height) < 1e-7 else 1 if height <= task.distance_threshold else 2
        _, success = run_episode(policy, env, observation)
        counts[group] += (int(success), 1)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = ROOT / "outputs" / f"height_{stamp}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "height_group", "successes", "episodes"])
        for method, checkpoint in CHECKPOINTS.items():
            env = gym.make(ENVIRONMENT)
            try:
                policy = SAC.load(checkpoint, env=env, device="cpu")
                counts = count_by_height(policy, env, args.episodes)
            finally:
                env.close()
            for label, count in zip(LABELS, counts):
                writer.writerow([method, label, *count])
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
