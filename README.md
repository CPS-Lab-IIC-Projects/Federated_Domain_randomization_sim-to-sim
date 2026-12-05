# Centralized vs Federated Training

**CPS Lab internship project by Rajneesh Kumar**, mentored by Sushant Jain, at the Cyber Physical Systems Laboratory, Institute of Informatics and Communication, University of Delhi South Campus.

This project compares three ways to train a simulated Franka Panda robot arm to pick up and place a cube:

- **Fixed physics:** mass, friction and gravity stay the same during training.
- **Centralized randomization:** one learner trains while the physics values change.
- **Federated training:** two clients use different cube-mass ranges, keep their own experience and share policy updates.

Each policy used SAC with HER and was trained for 3 million steps. The fixed and centralized policies continued from saved 2 million step models. The federated policy was trained from the start because its earlier saved model did not include the client experience needed to continue.

## Trained models

The trained model files are shared separately through Google Drive and are not included in this repository. Use the Google Drive link shared by the author to download them.

## Install

Use Python 3.14.x to match the tested setup. A graphical desktop is needed for the windowed demo. Install FFmpeg if you want to record an MP4.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import panda_gym, gymnasium as gym; e=gym.make('PandaPickAndPlace-v3'); e.reset(seed=10000); e.close()"
```

The policies run on CPU. Some systems may need C++ build tools to install PyBullet.

## Show the robot

```bash
python demo.py --seed 10000
python demo.py --seed 10000 --video episode.mp4
```

The second command records one episode. The saved example at `media/federated-episode.mp4` shows one successful episode; it is separate from the full test results.

## Run the tests again

Run from the repository root. Each evaluation writes a new CSV in `outputs/`.

```bash
python -m robotics.compare_physics --episodes 200
python -m robotics.compare_physics --episodes 200 --method federated
python -m robotics.height_diagnostic --episodes 200
python -m robotics.make_figures
```

The policies were tested on the same nine physics settings and episode seeds. Six settings used values outside the training ranges. The height check groups the usual-physics episodes by target height.

## View training charts

```bash
tensorboard --logdir results/tensorboard --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006` and choose `eval/success_rate` or `eval/mean_reward`. Training checks used 50 episodes per saved model. The final tests used separate groups of 200 episodes per setting. On usual physics, the final test scores were 37.5% for fixed physics, 14.0% for centralized randomization and 37.0% for federated training.

## Results and limits

Across the six unfamiliar settings, fixed physics succeeded in 389/1,200 episodes (32.42%), centralized randomization in 149/1,200 (12.42%) and federated training in 403/1,200 (33.58%). These are results from one training run per method.

In the target-height check, fixed physics reached 52/55 table-level goals and 23/34 goals up to 5 cm high. Centralized randomization reached 21/55 and 7/34. Federated training reached 52/55 and 22/34. All three failed on all 111 goals more than 5 cm high.

The results describe these runs. More training runs with different random seeds and another client split are needed to see whether the same results repeat. See the [3M results note](docs/3m_update.md), [blog draft](docs/blog.md), [report](docs/Internship%20report.pdf), and [slide deck](docs/Project%20summary%20slides.pptx).
