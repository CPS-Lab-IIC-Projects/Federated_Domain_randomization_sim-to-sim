# Training and checkpointing

Run from the repository root with the virtual environment active. Training writes to `outputs/`. Each full run took several hours on the reference laptop.

```bash
python -m robotics.train --condition baseline --seed 0 --total-timesteps 2000000
python -m robotics.train --condition domain_randomized --seed 0 --total-timesteps 2000000
python -m robotics.train_federated --seed 0 --total-steps 2000000 --local-steps 10000
```

For centralized runs, `--resume` loads the latest model and replay buffer from the same run directory. The requested timestep count is the whole-run target. Federated checkpoints support inference. To evaluate a new checkpoint on nominal physics, run `python -m robotics.evaluate --model PATH_TO_MODEL --env PandaPickAndPlace-v3 --episodes 200 --seed 10000`.

## Client dynamics

Each client trains on one half of the cube mass range. Both use the same friction and gravity ranges as centralized training. Across the two clients, a round collects 20,000 interactions. The run log records global steps, optimizer updates and synchronization. The SB3 step count in a federated checkpoint belongs to the client that saved the shared policy.

For the exact settings, see the [centralized configuration](../models/domain_randomized/config.json), [federated configuration](../models/federated/config.json), and [round log](../results/federated_training.txt).
