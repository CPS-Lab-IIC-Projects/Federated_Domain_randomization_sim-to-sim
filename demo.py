"""Show the frozen federated policy in a GUI, or save an episode as an MP4."""
import argparse
import subprocess
import time

from pathlib import Path

import gymnasium as gym
import panda_gym
from stable_baselines3 import SAC

from robotics.experiment import CHECKPOINTS, ENVIRONMENT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    env = gym.make(ENVIRONMENT, render_mode='rgb_array' if args.video else 'human',
                   renderer='Tiny' if args.video else 'OpenGL', render_width=640, render_height=480)
    checkpoint = CHECKPOINTS['federated']
    policy = SAC.load(checkpoint, env=env, device='cpu')
    obs, _ = env.reset(seed=args.seed)
    encoder = None
    if args.video:
        encoder = subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','640x480','-r','12','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(args.video)],stdin=subprocess.PIPE)
    try:
        while True:
            if encoder:
                encoder.stdin.write(env.render()[:,:,:3].copy().tobytes())
            else:
                time.sleep(0.09)
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
            if done or truncated:
                if encoder:
                    encoder.stdin.write(env.render()[:,:,:3].copy().tobytes())
                print('Evaluation seed', args.seed, 'success', bool(info['is_success']))
                break
    finally:
        env.close()
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    main()
