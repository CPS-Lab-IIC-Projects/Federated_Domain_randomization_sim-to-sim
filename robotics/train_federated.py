"""Train SAC+HER across two Panda environments with federated averaging."""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import panda_gym  # noqa: F401
import torch
from stable_baselines3 import HerReplayBuffer, SAC

from .experiment import ENVIRONMENT, ROOT
from .physics_randomization_wrapper import PhysicsRandomizationWrapper

MASS_SLICES = ((0.5, 1.25), (1.25, 2.0))


@torch.no_grad()
def synchronize(first, second):
    # policy.parameters includes actor, critics and target critics for this MLP.
    largest_gap = 0.0
    for left, right in zip(first.policy.parameters(), second.policy.parameters(), strict=True):
        largest_gap = max(largest_gap, (left - right).abs().max().item())
        left.lerp_(right, 0.5)
        right.copy_(left)
    first.log_ent_coef.lerp_(second.log_ent_coef, 0.5)
    second.log_ent_coef.copy_(first.log_ent_coef)
    return largest_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--local-steps", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    round_steps = 2 * args.local_steps
    if args.local_steps <= 50 or args.total_steps <= 0 or args.total_steps % round_steps:
        parser.error("Use local steps > 50 and a positive budget divisible by twice the local steps.")
    folder = args.output_dir or ROOT / "outputs" / f"fedavg_mass_seed{args.seed}_steps{args.total_steps}_local{args.local_steps}"
    folder.mkdir(parents=True, exist_ok=False)
    buffer_size = min(500_000, args.total_steps // 2)
    config = dict(seed=args.seed, total_steps=args.total_steps, local_steps=args.local_steps,
                  mass_scale=MASS_SLICES, friction_scale=[0.4, 1.6], gravity_z=[-11.3, -8.3],
                  buffer_per_client=buffer_size, learning_starts_per_client=50,
                  sync="equal average actor, critics, target critics and log entropy coefficient",
                  optimizer_state="kept local", replay="local HER, future, n_sampled_goal=4")
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saving to {folder}", flush=True)
    clients = []
    for i, mass in enumerate(MASS_SLICES):
        env = PhysicsRandomizationWrapper(gym.make(ENVIRONMENT), seed=args.seed + i, mass_scale=mass)
        agent = SAC("MultiInputPolicy", env, seed=args.seed + i, device="cpu",
                    buffer_size=buffer_size, learning_starts=50, train_freq=1, gradient_steps=1,
                    batch_size=256, learning_rate=0.0003, gamma=0.99, tau=0.005, ent_coef="auto",
                    replay_buffer_class=HerReplayBuffer,
                    replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"))
        clients.append(agent)
    clients[1].policy.load_state_dict(clients[0].policy.state_dict())
    started = time.monotonic()
    rounds = args.total_steps // round_steps
    for r in range(1, rounds + 1):
        for client in clients:
            client.learn(args.local_steps, reset_num_timesteps=False, log_interval=None)
        gap = synchronize(*clients)
        steps = sum(c.num_timesteps for c in clients)
        updates = sum(c._n_updates for c in clients)
        if gap == 0 or steps != r * round_steps or updates != steps - 100:
            raise RuntimeError(f"Unexpected client training: gap={gap}, steps={steps}, updates={updates}")
        if not all(torch.equal(a, b) for a, b in zip(clients[0].policy.parameters(), clients[1].policy.parameters(), strict=True)):
            raise RuntimeError("Client parameters differ after averaging")
        # Inference checkpoint; SB3 num_timesteps inside the zip is client-local.
        latest = folder / ("final.zip" if r == rounds else "latest.zip")
        tmp = folder / "writing.zip"
        clients[0].save(tmp)
        tmp.replace(latest)
        print(f"Round {r}/{rounds}, global steps {steps}, total updates {updates}, "
              f"pre-sync max difference {gap:.5g}, synced, elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
    for client in clients:
        client.get_env().close()


if __name__ == "__main__":
    main()
