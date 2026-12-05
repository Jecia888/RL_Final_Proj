"""Roll out a trained panda-gym agent and report how often the object reaches the goal."""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, SAC, TD3

from utils import ENV_IDS, EXPERIMENT_ENV_ID, make_env, model_path

ALGOS = {"sac": SAC, "td3": TD3, "ddpg": DDPG}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default=EXPERIMENT_ENV_ID, choices=ENV_IDS)
    parser.add_argument("--algo", default="sac", choices=sorted(ALGOS))
    parser.add_argument("--reward-type", default="sparse", choices=["sparse", "dense"])
    parser.add_argument("--model", type=Path, default=None, help="Defaults to the path train.py writes.")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true", help="Open the PyBullet viewer.")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.model or model_path(Path("models"), args.algo, args.env, args.reward_type)
    if not path.exists():
        raise SystemExit(f"No model at {path}. Train one with train.py first.")

    render_mode = "human" if args.render else "rgb_array"
    env = make_env(args.env, reward_type=args.reward_type, render_mode=render_mode)
    # HER models need the env on load so they can call compute_reward.
    model = ALGOS[args.algo].load(path, env=env, device=args.device)

    successes = []
    returns = []
    lengths = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        episode_return = 0.0
        steps = 0
        success = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            steps += 1
            done = terminated or truncated
            if done:
                success = float(info.get("is_success", 0.0))
        successes.append(success)
        returns.append(episode_return)
        lengths.append(steps)
        print(f"episode={episode + 1:02d}  success={bool(success)}  return={episode_return:.1f}  steps={steps}")

    env.close()
    print(
        f"\n{path.name} on {args.env}: "
        f"success={np.mean(successes):.1%}  "
        f"return={np.mean(returns):.1f}  "
        f"length={np.mean(lengths):.1f}  "
        f"over {args.episodes} episodes"
    )


if __name__ == "__main__":
    main()
