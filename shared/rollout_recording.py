"""Save ACT deployment observations and actions for intervention learning."""

from __future__ import annotations

import base64
import json
from pathlib import Path


def visible_state(state: dict) -> dict:
    return {
        "eef_pos": state["end_effector_position"],
        "gripper_width": state["gripper_width"],
        "gripper_hold_active": state["gripper_hold_active"],
    }


class RolloutRecorder:
    def __init__(self, directory: Path, checkpoint: str, epoch: int, seed: int | None):
        self.directory = directory
        self.images = directory / "images"
        self.images.mkdir(parents=True, exist_ok=False)
        self.steps = (directory / "steps.jsonl").open("w")
        self.checkpoint = checkpoint
        self.epoch = epoch
        self.seed = seed
        self.actions = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        if not self.steps.closed:
            reason = "interrupted" if exc_type is KeyboardInterrupt else "error" if exc_type else "incomplete"
            self.finish(False, reason)

    def save_images(self, packet: dict, index: int) -> dict[str, str]:
        paths = {}
        for camera in ("side", "gripper"):
            relative = f"images/{index:06d}_{camera}.png"
            path = self.directory / relative
            if not path.exists():
                path.write_bytes(base64.b64decode(packet["images"][camera]))
            paths[camera] = relative
        return paths

    def record(self, step: int, before: dict, after: dict, model_action,
               requested_action, intervention: str = "none") -> None:
        before_state = before["state"]
        after_state = after["state"]
        row = {
            "step": step,
            "before_images": self.save_images(before, step),
            "after_images": self.save_images(after, step + 1),
            "before_policy_state": visible_state(before_state),
            "after_policy_state": visible_state(after_state),
            "model_action": model_action.tolist(),
            "requested_action": requested_action.tolist(),
            "applied_action": after_state["action"],
            "intervention": intervention,
            "reward": after_state["reward"],
            "placement_confirmed": after_state["placement_confirmed"],
            "teacher_only_before": {
                "cube_pos": before_state["cube_position"],
                "goal_pos": before_state["goal_position"],
            },
        }
        self.steps.write(json.dumps(row) + "\n")
        self.steps.flush()
        self.actions += 1

    def finish(self, success: bool, reason: str) -> None:
        if self.steps.closed:
            return
        self.steps.close()
        (self.directory / "summary.json").write_text(json.dumps({
            "checkpoint": self.checkpoint,
            "checkpoint_epoch": self.epoch,
            "seed": self.seed,
            "actions": self.actions,
            "success": success,
            "reason": reason,
            "policy_coordinates_are_teacher_only": True,
        }, indent=2) + "\n")
