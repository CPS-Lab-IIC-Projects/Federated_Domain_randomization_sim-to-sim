# Centralized vs Federated Domain Randomization

How does sharing policy weights across simulated robot sites affect pick-and-place success under unfamiliar physics? This repository contains the three trained SAC+HER policies, the experiment code, and the evidence used in the internship report.

**Rajneesh Kumar** · Mentor: **Sushant Jain**  
**Cyber Physical Systems Laboratory (CPS Lab)**, Institute of Informatics and Communication, University of Delhi South Campus

## Install

On Linux, open a terminal in the directory containing this README. The reference environment used Python 3.14.8 and CPU execution. Use a Python installation with venv support. PyBullet may require a C++ build toolchain if a wheel is unavailable for your platform.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the demo

```bash
python demo.py --seed 10000
```

This opens the Panda simulator and plays one nominal episode using the bundled federated policy. For a headless recording, install FFmpeg and run `python demo.py --seed 10000 --video episode.mp4`. A [recorded run](media/federated-episode.mp4) is included.

## Reproduce the comparison

```bash
python -m robotics.compare_physics --episodes 200
python -m robotics.height_diagnostic
python -m robotics.make_figures
```

The first command evaluates all three policies on the same nine settings and writes success counts and mean rewards to a new CSV in `outputs/`. Use `--method federated --episodes 1` for a quick check. The second command groups nominal outcomes by target height. The third renders the report figures from the archived counts into `outputs/figures/`.

| Success rate | Fixed physics | Centralized DR | Federated DR |
|---|---:|---:|---:|
| Nominal, 200 episodes | 32.0% | 32.5% | 28.0% |
| Six outside-range settings, 1,200 episodes per policy | 30.25% | 27.75% | 24.25% |

Each policy used two million environment interactions. The two federated clients divided the cube mass range at 1.25 kg, retained separate replay buffers and averaged parameters every 10,000 local steps. Results describe one training seed and one client partition. All three policies scored 0/111 on nominal targets higher than 5 cm above the cube’s resting position. [All scenario results](results/physics.csv) · [Target-height counts](results/height_counts.csv)

## Project files

| Directory | Purpose |
| --- | --- |
| [robotics](robotics/) | Training, evaluation and analysis |
| [config](config/physics.json) | Physics ranges and evaluation scenarios |
| [models](models/) | Frozen policies and training configurations |
| [results](results/) | Recorded measurements, figures, TensorBoard events and federation log |
| [media](media/) | Demo recording and dashboard screenshots |

[Train or resume a policy](docs/training.md) · [View the scenario comparison](results/figures/physics_settings.png) · [Inspect target-height performance](results/figures/target_height.png)

To open the original learning curves, run:

```bash
tensorboard --logdir results/tensorboard --host 127.0.0.1 --port 6006
```

Open http://127.0.0.1:6006 and select `eval/success_rate` or `eval/mean_reward`. Each training checkpoint used 50 nominal episodes. The final comparison above used 200 matched episodes per setting.
