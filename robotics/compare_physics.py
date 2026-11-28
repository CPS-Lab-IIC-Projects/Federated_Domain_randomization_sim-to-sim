"""Compare frozen policies on the nine physics settings using matched episode seeds."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC

from .evaluate import evaluate
from .experiment import CHECKPOINTS, CONDITIONS, ENVIRONMENT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--method", choices=CONDITIONS, help="Evaluate only this method")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    methods = (args.method,) if args.method else CONDITIONS
    scenarios = json.loads((ROOT / "config/physics.json").read_text())["held_out_sets"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or ROOT / "outputs" / f"physics_{stamp}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving evaluation to {output}", flush=True)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "mass", "friction", "gravity_z", "condition", "training_seed",
                         "first_eval_seed", "episodes", "successes", "success_pct", "mean_reward"])
        for method in methods:
            # HER needs an environment when restoring a policy for inference.
            with gym.make(ENVIRONMENT) as loading_env:
                policy = SAC.load(CHECKPOINTS[method], env=loading_env, device="cpu")
            for scenario in scenarios:
                physics = {key: scenario[key] for key in ("mass", "friction", "gravity_z")}
                env = gym.make(ENVIRONMENT)
                try:
                    rewards, successes = evaluate(policy, env, args.episodes, physics, seed=10000)
                finally:
                    env.close()
                count = int(successes.sum())
                writer.writerow([scenario["name"], *physics.values(), method, 0, 10000,
                                 args.episodes, count, 100 * successes.mean(), rewards.mean()])
                stream.flush()
                print(f"{method} | {scenario['name']} | {count}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
