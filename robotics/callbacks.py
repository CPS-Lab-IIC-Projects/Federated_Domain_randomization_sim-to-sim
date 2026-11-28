"""Checkpoint persistence and throughput reporting for centralized SAC training."""
import datetime
import json
import os
from pathlib import Path
import time

from stable_baselines3.common.callbacks import BaseCallback


class AtomicCheckpointCallback(BaseCallback):
    """Replace each checkpoint file atomically and record the saved step count."""

    def __init__(self, save_freq: int, save_dir: str, run_id: str, verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_dir = save_dir
        self.run_id = run_id
        self.model_path = os.path.join(save_dir, f"{run_id}_latest.zip")
        self.buffer_path = os.path.join(save_dir, f"{run_id}_latest_replay_buffer.pkl")
        self.sidecar_path = os.path.join(save_dir, f"{run_id}_latest_sidecar.json")

    def save_checkpoint(self, model, num_timesteps: int):
        """Save the model, replay buffer and step metadata using temporary files."""
        def write_sidecar(path):
            with path.open("w") as stream:
                json.dump({"num_timesteps": num_timesteps,
                           "timestamp": datetime.datetime.now().isoformat()}, stream, indent=2)

        for target, write in ((self.model_path, model.save),
                              (self.buffer_path, model.save_replay_buffer),
                              (self.sidecar_path, write_sidecar)):
            path = Path(target)
            temporary = path.with_name(f".{path.stem}.{os.getpid()}{path.suffix}")
            try:
                write(temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            ts = self.model.num_timesteps
            if self.verbose:
                print(f"\n[AtomicCheckpoint] step {ts}: saving model + buffer …", flush=True)

            self.save_checkpoint(self.model, ts)

            if self.verbose:
                model_size = os.path.getsize(self.model_path)
                buf_size = os.path.getsize(self.buffer_path)
                print(f"[AtomicCheckpoint] model: {model_size:,} bytes, buffer: {buf_size:,} bytes", flush=True)

        return True


class ProgressLogCallback(BaseCallback):
    """Print a progress line every `log_freq` steps with current steps/s."""

    def __init__(self, log_freq: int = 10_000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._start_time = None
        self._start_steps = 0

    def _on_training_start(self):
        self._start_time = time.time()
        self._start_steps = self.model.num_timesteps

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            elapsed = time.time() - self._start_time
            steps_done = self.model.num_timesteps - self._start_steps
            sps = steps_done / max(elapsed, 1e-9)
            print(
                f"[Progress] step {self.model.num_timesteps:>10,} | "
                f"elapsed {elapsed:>8.1f}s | {sps:>7.1f} steps/s",
                flush=True,
            )
        return True
