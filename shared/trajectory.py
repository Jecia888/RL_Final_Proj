"""Persist every camera observation and action in an intervention branch."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from shared.cameras import gripper_camera, side_camera
from shared.simulator import TARGET_OPACITY


def frame_pair(env) -> dict:
    return {
        "side": side_camera(env),
        "gripper": gripper_camera(env, target_opacity=TARGET_OPACITY),
    }


def policy_state(observation: dict, hold) -> dict:
    return {
        "eef_pos": observation["observation"][:3].tolist(),
        "gripper_width": float(observation["observation"][6]),
        "gripper_hold_active": bool(hold.active),
    }


class TrajectoryRecorder:
    def __init__(self, trial_dir: Path, branch: str):
        self.directory = trial_dir / branch
        self.image_dir = self.directory / "images"
        self.image_dir.mkdir(parents=True, exist_ok=False)
        self.steps = (self.directory / "steps.jsonl").open("w")
        self.rows = 0

    def save_frames(self, frames: dict, index: int) -> dict[str, str]:
        paths = {}
        for camera, image in frames.items():
            filename = f"{index:06d}_{camera}.png"
            path = self.image_dir / filename
            if not path.exists():
                Image.fromarray(image).save(path)
            paths[camera] = str(path.relative_to(self.directory))
        return paths

    def record(self, *, step: int, before: dict, after: dict, before_hold: bool,
               after_hold: bool, requested, applied, reward: float, confirmed: bool,
               before_frames: dict, after_frames: dict, model_action=None,
               action_band=None) -> None:
        row = {
            "step": step,
            "before_images": self.save_frames(before_frames, step),
            "after_images": self.save_frames(after_frames, step + 1),
            "before_policy_state": {
                "eef_pos": before["observation"][:3].tolist(),
                "gripper_width": float(before["observation"][6]),
                "gripper_hold_active": before_hold,
            },
            "after_policy_state": {
                "eef_pos": after["observation"][:3].tolist(),
                "gripper_width": float(after["observation"][6]),
                "gripper_hold_active": after_hold,
            },
            "model_action": None if model_action is None else model_action.tolist(),
            "action_band": action_band,
            "requested_action": requested.tolist(),
            "applied_action": applied.tolist(),
            "reward": reward,
            "placement_confirmed": confirmed,
            "teacher_only_before": {
                "cube_pos": before["achieved_goal"].tolist(),
                "goal_pos": before["desired_goal"].tolist(),
            },
        }
        self.steps.write(json.dumps(row) + "\n")
        self.steps.flush()
        self.rows += 1

    def close(self) -> None:
        if not self.steps.closed:
            self.steps.close()
