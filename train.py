"""Train a goal-conditioned agent to move objects with the Franka Panda arm.

The default task is the table-level Panda pick-and-place experiment: the goal
sits on the table, the gripper holds a light close after contact, and an
episode succeeds after the cube stays down with the gripper open. The agent
reads state, and the only camera is the fixed side view.
"""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from utils import ENV_IDS, EXPERIMENT_ENV_ID, make_env, model_path

ALGOS = {"sac": SAC, "td3": TD3, "ddpg": DDPG}


class SuccessRateCallback(BaseCallback):
    """Log the fraction of recent episodes in which the object reached the goal."""

    def __init__(self, window: int = 100):
        super().__init__()
        self.window = window
        self.successes: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        finished = False
        for info, done in zip(infos, dones):
            if done and "is_success" in info:
                self.successes.append(float(info["is_success"]))
                finished = True
        if finished:
            recent = self.successes[-self.window :]
            rate = float(np.mean(recent))
            self.logger.record("rollout/success_rate", rate)
            if len(self.successes) % 10 == 0:
                print(f"episodes={len(self.successes)}  success_rate_last_{len(recent)}={rate:.2%}")
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default=EXPERIMENT_ENV_ID, choices=ENV_IDS)
    parser.add_argument("--algo", default="sac", choices=sorted(ALGOS))
    parser.add_argument("--reward-type", default="sparse", choices=["sparse", "dense"])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--n-eval-episodes", type=int, default=10)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--save-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue from the saved model.")
    return parser.parse_args()


def build_model(args: argparse.Namespace, env):
    kwargs = dict(
        policy="MultiInputPolicy",
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=4,
            goal_selection_strategy="future",
        ),
        learning_rate=1e-3,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=0.95,
        tau=0.05,
        learning_starts=args.learning_starts,
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        tensorboard_log=str(args.log_dir / "tb"),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )
    # SAC explores through its entropy term. DDPG and TD3 need action noise.
    if args.algo in {"ddpg", "td3"}:
        n_actions = env.action_space.shape[-1]
        kwargs["action_noise"] = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.2 * np.ones(n_actions),
        )
    return ALGOS[args.algo](**kwargs)


def main() -> None:
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(args.env, reward_type=args.reward_type)
    eval_env = make_env(args.env, reward_type=args.reward_type)
    save_path = model_path(args.save_dir, args.algo, args.env, args.reward_type)
    replay_path = save_path.with_name(save_path.stem + "_replay_buffer.pkl")
    if args.resume:
        if not save_path.exists():
            raise SystemExit(f"No model at {save_path} to resume.")
        model = ALGOS[args.algo].load(save_path, env=env, device=args.device)
        if replay_path.exists():
            model.load_replay_buffer(replay_path)
            print(f"Loaded replay buffer {replay_path}")
        else:
            # Updates sample a full batch. Wait until new transitions exist.
            model.learning_starts = model.num_timesteps + max(args.learning_starts, args.batch_size)
            print("No replay buffer in the checkpoint. The policy continues; updates wait for new steps.")
        timesteps = args.timesteps - model.num_timesteps
        if timesteps <= 0:
            raise SystemExit(f"Checkpoint already has {model.num_timesteps} steps, which meets {args.timesteps}.")
        reset_timesteps = False
        print(f"Resuming at {model.num_timesteps} steps on {model.device}; {timesteps} steps left")
    else:
        model = build_model(args, env)
        timesteps = args.timesteps
        reset_timesteps = True
    callbacks = CallbackList(
        [
            SuccessRateCallback(),
            CheckpointCallback(
                save_freq=max(args.eval_freq, 1),
                save_path=str(args.save_dir / "checkpoints"),
                name_prefix=save_path.stem,
            ),
            EvalCallback(
                eval_env,
                best_model_save_path=str(args.save_dir / "best" / save_path.stem),
                log_path=str(args.log_dir / "eval" / save_path.stem),
                eval_freq=args.eval_freq,
                n_eval_episodes=args.n_eval_episodes,
                deterministic=True,
            ),
        ]
    )

    print(f"Training {args.algo.upper()} + HER on {args.env} ({args.reward_type} reward)")
    print("Side camera only. Success is a stable open-gripper placement on the table.")
    print(f"Saving the final model to {save_path}")
    try:
        model.learn(
            total_timesteps=timesteps,
            callback=callbacks,
            tb_log_name=save_path.stem,
            reset_num_timesteps=reset_timesteps,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("Training interrupted. Saving the current model.")
    finally:
        model.save(save_path)
        model.save_replay_buffer(replay_path)
        env.close()
        eval_env.close()
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
