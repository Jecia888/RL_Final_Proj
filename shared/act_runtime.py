"""Shared ACT camera preprocessing, temporal action averaging, and simulator stepping."""

import numpy as np
import torch
from PIL import Image

from shared.trajectory import frame_pair
from shared.simulator import GripperHold, placement_is_stable
from shared.act_training import ACTPolicy, policy_state


def camera_input(env, size: int, device: torch.device, cameras=("side", "gripper")):
    frames = frame_pair(env)
    views = []
    for name in cameras:
        pixels = np.asarray(Image.fromarray(frames[name]).resize((size, size)), dtype=np.uint8).copy()
        views.append(torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0))
    return torch.stack(views)[None].to(device), frames


def visible_state(observation: dict, hold: GripperHold) -> dict:
    return {
        "eef_pos": observation["observation"][:3].tolist(),
        "gripper_width": float(observation["observation"][6]),
        "gripper_hold_active": bool(hold.active),
    }


class ACTController:
    def __init__(self, model: ACTPolicy, config: dict, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.pending: list[tuple[int, np.ndarray]] = []

    def action(self, env, observation: dict, hold: GripperHold, step: int):
        images, frames = camera_input(env, self.config["image_size"], self.device,
                                      self.config.get("cameras", ["side", "gripper"]))
        visible = visible_state(observation, hold)
        state = torch.from_numpy(policy_state({"policy_state": visible}, step,
                                              self.config.get("state_features", 5)))[None].to(self.device)
        with torch.inference_mode():
            chunk, _ = self.model(images, state)
        self.pending.append((step, chunk[0].cpu().numpy()))
        self.pending = [(start, values) for start, values in self.pending if step - start < len(values)]
        weights = np.asarray([0.7 ** (step - start) for start, _ in self.pending], dtype=np.float64)
        proposals = np.stack([values[step - start] for start, values in self.pending])
        action = np.clip(np.average(proposals, axis=0, weights=weights), -1.0, 1.0)
        lower = np.quantile(proposals, 0.05, axis=0)
        upper = np.quantile(proposals, 0.95, axis=0)
        band = {"prediction_count": len(proposals), "lower": lower.tolist(),
                "upper": upper.tolist(), "width": (upper - lower).tolist(),
                "kind": "overlapping_chunk_disagreement"}
        return action, images, frames, band


def step_env(env, observation: dict, hold: GripperHold, requested: np.ndarray, streak: int):
    applied = hold.apply(requested)
    observation, reward, goal_reached, _, _ = env.step(applied)
    hold.update(requested, observation)
    streak = streak + 1 if placement_is_stable(observation, goal_reached) else 0
    return observation, streak, float(reward), applied


