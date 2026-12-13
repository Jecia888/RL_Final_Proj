"""Train a frozen-vision Double DQN gate for ACT versus five recovery actions.

Train: python train_switch.py --checkpoint act_runs/.../last.pt
Evaluate: python train_switch.py --evaluate switch_rl_runs/.../best.pt
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared.act_runtime import ACTController, step_env
from shared.recovery import RecoveryController
from shared.rl_policy import FrozenSAC
from shared.simulator import GripperHold, reset_scene
from shared.act_training import ACTPolicy, choose_device

ROOT = Path(__file__).resolve().parents[1]
EXPERT_STEPS = 5
HISTORY = 4


class SwitchNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2),
        )

    def forward(self, state):
        return self.layers(state)


def load_act(checkpoint, device):
    config = checkpoint["config"]
    model = ACTPolicy(config["chunk_size"], config["hidden"], config["latent"],
                      config["layers"], config.get("state_features", 5)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.requires_grad_(False)
    return model, config


class SwitchEnvironment:
    def __init__(self, model, config, device, settings, render=False, sac: FrozenSAC | None = None):
        if sac is None and settings.get("camera_setup") != "act_collection_v1":
            warnings.warn(
                "This switch was trained with the old, mismatched side camera. "
                "Using the ACT collection camera now; retrain the switch for this view.",
                stacklevel=2,
            )
        self.env = gym.make(
            "PandaPickAndPlace-v3", render_mode="human" if render else "rgb_array",
            render_target_position=np.array([-0.25, 0.0, 0.26]),
            render_distance=0.65, render_yaw=0, render_pitch=0,
        ).unwrapped
        self.model, self.config, self.device = model, config, device
        self.sac = sac
        self.settings = settings
        self.history = deque(maxlen=HISTORY)
        if sac is None:
            cameras = config.get("cameras", ["side", "gripper"])
            # Per-camera embedding, robot state, hold, ACT proposal, and task counters.
            self.input_size = HISTORY * (len(cameras) * config["hidden"] + 15)
        else:
            # Policy state and goal, gripper hold, proposed action, and task counters.
            self.input_size = HISTORY * (sac.embed_dim + 8)

    def reset(self, seed):
        self.obs = reset_scene(self.env, seed=seed)
        self.hold = GripperHold()
        self.act = None if self.sac else ACTController(self.model, self.config, self.device)
        self.expert = RecoveryController()
        self.step = self.streak = self.expert_chunks = self.expert_actions = 0
        self.last_expert_step = 0
        self.history.clear()
        return self.features()

    def expert_allowed(self):
        limit = self.settings["max_expert_chunks"]
        return limit is None or self.expert_chunks < limit

    def features(self):
        horizon = self.settings["max_steps"]
        limit = self.settings["max_expert_chunks"]
        remaining = 1.0 if limit is None else max(0, limit - self.expert_chunks) / limit
        counters = np.array([
            self.step / horizon,
            (self.step - self.last_expert_step) / horizon,
            remaining,
        ], dtype=np.float32)
        if self.sac is not None:
            self.proposal, embedding = self.sac.proposal_and_embed(self.obs, self.env)
            frame = np.r_[embedding, float(self.hold.active), self.proposal, counters].astype(np.float32)
        else:
            self.proposal, images, _, _ = self.act.action(self.env, self.obs, self.hold, self.step)
            with torch.inference_mode():
                tokens = self.model.cameras(images)
                embedding = tokens.reshape(1, images.shape[1], 9, -1).mean(dim=2).flatten().cpu().numpy()
            frame = np.r_[embedding, self.obs["observation"][:7], float(self.hold.active),
                          self.proposal, counters].astype(np.float32)
        if not np.isfinite(frame).all():
            raise ValueError("Nonfinite switch observation")
        if not self.history:
            self.history.extend([frame.copy() for _ in range(HISTORY)])
        else:
            self.history.append(frame)
        state = np.concatenate(self.history)
        if state.shape != (self.input_size,):
            raise ValueError(f"Unexpected switch feature shape {state.shape}")
        return state

    def advance(self, choice, on_step=None, expert_commands=None):
        if choice == 1 and not self.expert_allowed():
            raise ValueError("Expert budget exhausted")
        if expert_commands is not None:
            expert_commands = np.asarray(expert_commands, dtype=float)
            if (choice != 1 or expert_commands.shape != (EXPERT_STEPS, 4)
                    or not np.isfinite(expert_commands).all()
                    or (np.abs(expert_commands) > 1).any()):
                raise ValueError("External expert must supply five bounded, finite actions")
        gamma = self.settings["gamma"]
        penalty = self.settings["expert_cost"] if choice else 0.0
        discounted_reward = total_reward = -penalty
        if choice:
            self.expert_chunks += 1
            if self.act is not None:
                self.act.pending.clear()
            if expert_commands is None:
                self.expert.plan(self.env, self.obs)
        duration = 0
        done = False
        for index in range(EXPERT_STEPS if choice else 1):
            if expert_commands is not None:
                command = expert_commands[index]
            else:
                command = self.expert.action(self.env, self.obs) if choice else self.proposal
            self.obs, self.streak, _, _ = step_env(self.env, self.obs, self.hold, command, self.streak)
            self.step += 1
            duration += 1
            self.expert_actions += int(choice)
            done = self.streak >= 5 or self.step >= self.settings["max_steps"]
            reward = -self.settings["step_cost"]
            if done:
                reward += 1.0 if self.streak >= 5 else -1.0
            total_reward += reward
            discounted_reward += gamma ** index * reward
            if on_step is not None:
                on_step(self)
            if done:
                break
        if choice:
            self.last_expert_step = self.step
            if self.act is not None:
                self.act.pending.clear()
        next_state = np.zeros(self.input_size, dtype=np.float32) if done else self.features()
        return next_state, discounted_reward, total_reward, done, duration


def select_action(network, state, allowed, device):
    with torch.inference_mode():
        q = network(torch.as_tensor(state, device=device)[None])[0]
        if not allowed:
            return 0
        return int(q.argmax().item())


def update(network, target, optimizer, replay, rng, batch_size, gamma, device):
    indices = rng.choice(len(replay), batch_size, replace=False)
    rows = [replay[int(index)] for index in indices]
    states, choices, rewards, following, done, duration, allowed = zip(*rows)
    state = torch.as_tensor(np.stack(states), device=device)
    next_state = torch.as_tensor(np.stack(following), device=device)
    action = torch.tensor(choices, device=device, dtype=torch.long)
    with torch.no_grad():
        next_online = network(next_state)
        next_online[:, 1].masked_fill_(~torch.tensor(allowed, device=device), -torch.inf)
        next_action = next_online.argmax(dim=1, keepdim=True)
        next_value = target(next_state).gather(1, next_action).squeeze(1)
        discount = torch.tensor([gamma ** k for k in duration], device=device)
        expected = torch.tensor(rewards, device=device, dtype=torch.float32) + discount * (
            1 - torch.tensor(done, device=device, dtype=torch.float32)) * next_value
    prediction = network(state).gather(1, action[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(prediction, expected)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def evaluate(environment, network, seeds, device):
    rows = []
    for seed in seeds:
        state = environment.reset(seed)
        done = False
        episode_return = 0.0
        while not done:
            choice = select_action(network, state, environment.expert_allowed(), device)
            state, _, reward, done, _ = environment.advance(choice)
            episode_return += reward
        rows.append({"seed": seed, "success": environment.streak >= 5,
                     "expert_chunks": environment.expert_chunks,
                     "expert_actions": environment.expert_actions,
                     "steps": environment.step, "return": episode_return})
    return {"success_rate": float(np.mean([row["success"] for row in rows])),
            "mean_expert_chunks": float(np.mean([row["expert_chunks"] for row in rows])),
            "expert_action_fraction": sum(row["expert_actions"] for row in rows) / sum(row["steps"] for row in rows),
            "mean_return": float(np.mean([row["return"] for row in rows])), "episodes": rows}


def load_base(act_checkpoint, device):
    """Return the frozen base policy, its config, and a SAC controller when needed."""
    if act_checkpoint.get("kind") == "sac":
        sac = FrozenSAC(Path(act_checkpoint["model_path"]), device)
        return sac.model.policy, act_checkpoint["config"], sac
    model, config = load_act(act_checkpoint, device)
    return model, config, None


def save_checkpoint(path, network, act_checkpoint, settings, input_size, episode):
    if act_checkpoint.get("kind") == "sac":
        stored_act = {"kind": "sac", "model_path": act_checkpoint["model_path"], "config": act_checkpoint["config"]}
    else:
        stored_act = {"model": act_checkpoint["model"], "config": act_checkpoint["config"]}
    temporary = path.with_suffix(".tmp")
    torch.save({"kind": "manual_recovery_double_dqn", "network": network.state_dict(),
                "act": stored_act,
                "settings": settings, "input_size": input_size, "episode": episode,
                "expert_steps": EXPERT_STEPS, "history": HISTORY}, temporary)
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.25 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="ACT checkpoint; defaults to most recently modified last.pt")
    parser.add_argument("--evaluate", type=Path, help="evaluate a saved switch without training")
    parser.add_argument("--render", action="store_true", help="show simulator during evaluation")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=100,
                        help="simulator action horizon; failure at this limit earns -1")
    parser.add_argument("--expert-cost", type=float, default=0.05)
    parser.add_argument("--max-expert-chunks", type=int, default=None)
    parser.add_argument("--step-cost", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--replay-size", type=int, default=50000)
    parser.add_argument("--epsilon-start", type=float, default=0.3)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--explore-expert-prob", type=float, default=0.1,
                        help="probability of expert conditional on random exploration")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int, default=2000)
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    positive = (args.episodes, args.max_steps, args.batch_size, args.warmup,
                args.replay_size, args.eval_every, args.eval_trials)
    floats = (args.expert_cost, args.step_cost, args.gamma, args.learning_rate,
              args.epsilon_start, args.epsilon_end, args.explore_expert_prob)
    if (min(positive) < 1 or not np.isfinite(floats).all()
            or min(args.expert_cost, args.step_cost) < 0 or args.learning_rate <= 0
            or not 0 < args.gamma <= 1
            or not 0 <= args.epsilon_end <= args.epsilon_start <= 1
            or not 0 <= args.explore_expert_prob <= 1
            or args.replay_size < max(args.batch_size, args.warmup)
            or min(args.seed, args.train_seed, args.eval_seed) < 0
            or (args.max_expert_chunks is not None and args.max_expert_chunks < 1)):
        parser.error("Invalid training settings")
    training_seeds = set(range(args.train_seed, args.train_seed + args.episodes))
    validation_seeds = list(range(args.eval_seed, args.eval_seed + args.eval_trials))
    if not args.evaluate and training_seeds.intersection(validation_seeds):
        parser.error("Training and validation seeds must be disjoint")
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    saved = torch.load(args.evaluate, map_location="cpu", weights_only=False) if args.evaluate else None
    if saved:
        if saved.get("kind") != "manual_recovery_double_dqn" or saved["expert_steps"] != EXPERT_STEPS or saved["history"] != HISTORY:
            parser.error("Incompatible switch checkpoint")
        act_checkpoint, settings = saved["act"], saved["settings"]
    else:
        paths = list((ROOT / "act_runs").glob("*/last.pt"))
        act_path = args.checkpoint or (max(paths, key=lambda path: path.stat().st_mtime) if paths else None)
        if act_path is None or not act_path.is_file():
            parser.error("Provide an existing --checkpoint")
        settings = {key: getattr(args, key) for key in ("max_steps", "expert_cost", "step_cost", "gamma", "max_expert_chunks")}
        settings["act_source"] = str(act_path.resolve())
        if act_path.suffix == ".zip":
            act_checkpoint = {"kind": "sac", "model_path": str(act_path.resolve()), "config": {"base": "sac"}}
            settings["base"] = "sac"
            settings["camera_setup"] = "state_sac_v1"
        else:
            act_checkpoint = torch.load(act_path, map_location="cpu", weights_only=False)
            settings["camera_setup"] = "act_collection_v1"
    model, config, sac = load_base(act_checkpoint, device)
    if sac is not None and sac.camera and not saved:
        settings["base"] = "asymmetric"
        settings["camera_setup"] = "asymmetric_side_v1"
    environment = SwitchEnvironment(model, config, device, settings, render=args.render and bool(saved), sac=sac)
    output = args.output or ROOT / "switch_rl_runs" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    try:
        network = SwitchNet(environment.input_size).to(device)
        if saved:
            network.load_state_dict(saved["network"])
            report = evaluate(environment, network, validation_seeds, device)
            (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({key: value for key, value in report.items() if key != "episodes"}))
            return
        target = SwitchNet(environment.input_size).to(device)
        target.load_state_dict(network.state_dict())
        target.requires_grad_(False)
        optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
        replay = deque(maxlen=args.replay_size)
        best_score = -float("inf")
        updates = 0
        (output / "config.json").write_text(json.dumps({**vars(args), "settings": settings,
                                                      "expert_steps": EXPERT_STEPS}, default=str, indent=2) + "\n")
        if sac is not None and sac.camera:
            base_name = "Frozen camera SAC"
        elif sac is not None:
            base_name = "Frozen SAC"
        else:
            base_name = "Frozen ACT"
        print(f"Output: {output}\n{base_name}; expert chunk = 5; cost = {settings['expert_cost']}", flush=True)
        for episode in range(1, args.episodes + 1):
            state = environment.reset(args.train_seed + episode - 1)
            progress = min(1.0, (episode - 1) / max(1, args.episodes * 0.7))
            epsilon = args.epsilon_start + progress * (args.epsilon_end - args.epsilon_start)
            done = False
            total_return = 0.0
            losses = []
            while not done:
                allowed = environment.expert_allowed()
                # Warmup follows mostly ACT to collect relevant recovery states.
                if len(replay) < args.warmup or rng.random() < epsilon:
                    choice = int(allowed and rng.random() < args.explore_expert_prob)
                else:
                    choice = select_action(network, state, allowed, device)
                following, reward, raw_reward, done, duration = environment.advance(choice)
                replay.append((state, choice, reward, following, done, duration, environment.expert_allowed()))
                state = following
                total_return += raw_reward
                if len(replay) >= max(args.warmup, args.batch_size):
                    losses.append(update(network, target, optimizer, replay, rng, args.batch_size, settings["gamma"], device))
                    updates += 1
                    if updates % 200 == 0:
                        target.load_state_dict(network.state_dict())
            row = {"episode": episode, "success": environment.streak >= 5,
                   "expert_chunks": environment.expert_chunks, "steps": environment.step,
                   "return": total_return, "epsilon": epsilon,
                   "loss": float(np.mean(losses)) if losses else None}
            if episode % args.eval_every == 0 or episode == args.episodes:
                report = evaluate(environment, network, validation_seeds, device)
                row["validation"] = report
                if report["mean_return"] > best_score:
                    best_score = report["mean_return"]
                    save_checkpoint(output / "best.pt", network, act_checkpoint, settings, environment.input_size, episode)
                print(f"Validation success={report['success_rate']:.1%}, expert chunks={report['mean_expert_chunks']:.2f}", flush=True)
            save_checkpoint(output / "last.pt", network, act_checkpoint, settings, environment.input_size, episode)
            with (output / "history.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")
            print(f"Episode {episode}/{args.episodes}: success={row['success']} expert={row['expert_chunks']} return={total_return:.3f}", flush=True)
        assert all(parameter.grad is None for parameter in model.parameters())
        print(f"Best switch: {output / 'best.pt'}", flush=True)
    finally:
        environment.env.close()


if __name__ == "__main__":
    main()
