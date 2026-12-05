"""Collect seeded Panda pick-and-place demonstrations with paired camera frames."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

from shared.cameras import gripper_camera, side_camera  # registers panda_gym
from shared.simulator import GripperHold, TARGET_OPACITY, placement_is_stable, reset_scene

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "inspect-robots" / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "inspect_robots_panda" / "src"))

from inspect_robots import Scene  # noqa: E402
from inspect_robots.types import Observation  # noqa: E402
from inspect_robots_panda.policy import PandaScriptedPolicy  # noqa: E402


def state_record(observation: dict, hold: GripperHold) -> dict:
    """Keep policy inputs separate from coordinates used by the demonstrator."""
    return {
        "policy_state": {
            "eef_pos": observation["observation"][:3].tolist(),
            "gripper_width": float(observation["observation"][6]),
            "gripper_hold_active": bool(hold.active),
        },
        "teacher_only_state": {
            "cube_pos": observation["achieved_goal"].tolist(),
            "goal_pos": observation["desired_goal"].tolist(),
        },
        "timestamp_unix_s": time.time(),
    }


def save_frame_pair(env, image_dir: Path, index: int) -> None:
    Image.fromarray(side_camera(env)).save(image_dir / f"{index:06d}_side.png")
    Image.fromarray(gripper_camera(env, target_opacity=TARGET_OPACITY)).save(
        image_dir / f"{index:06d}_gripper.png"
    )


def image_paths(index: int) -> dict[str, str]:
    return {camera: f"images/{index:06d}_{camera}.png" for camera in ("side", "gripper")}


def collect_trial(env, policy: PandaScriptedPolicy, seed: int, trial_dir: Path, max_steps: int) -> dict:
    scene = Scene(
        id=f"layout-{seed}",
        instruction="Pick up the green cube and place it at the pale blue goal",
        init_seed=seed,
    )
    policy.reset(scene)
    hold = GripperHold()
    observation = reset_scene(env, seed=seed)
    initial_cube_goal_distance_m = float(np.linalg.norm(
        observation["achieved_goal"] - observation["desired_goal"]
    ))
    image_dir = trial_dir / "images"
    image_dir.mkdir(parents=True)
    save_frame_pair(env, image_dir, 0)
    before = state_record(observation, hold)
    success_streak = 0
    success = False
    termination = "step_limit"
    started = time.monotonic()
    actions = 0

    with (trial_dir / "steps.jsonl").open("w") as file:
        for step in range(max_steps):
            teacher_observation = Observation(
                state={
                    "eef_pos": np.asarray(observation["observation"][:3], dtype=np.float64),
                    "cube_pos": np.asarray(observation["achieved_goal"], dtype=np.float64),
                    "goal_pos": np.asarray(observation["desired_goal"], dtype=np.float64),
                    "gripper_width": np.asarray([observation["observation"][6]], dtype=np.float64),
                },
                instruction=scene.instruction,
            )
            chunk = policy.act(teacher_observation)
            if not chunk.actions:
                termination = "teacher_done"
                break
            requested = np.asarray(chunk.actions[0].data, dtype=np.float64)
            applied = hold.apply(requested)
            observation, reward, goal_reached, _, _ = env.step(applied)
            hold.update(requested, observation)
            success_streak = success_streak + 1 if placement_is_stable(observation, goal_reached) else 0
            success = success_streak >= 5
            after = state_record(observation, hold)
            save_frame_pair(env, image_dir, step + 1)
            file.write(json.dumps({
                "step": step,
                "action": requested.tolist(),
                "applied_action": applied.tolist(),
                "before_state": before,
                "after_state": after,
                "before_images": image_paths(step),
                "after_images": image_paths(step + 1),
                "reward": float(reward),
                "success": success,
            }) + "\n")
            actions += 1
            before = after
            if success:
                termination = "stable_placement"
                break

    summary = {
        "seed": seed,
        "success": success,
        "initial_cube_goal_distance_m": initial_cube_goal_distance_m,
        "initial_goal_reached": initial_cube_goal_distance_m < 0.05,
        "termination": termination,
        "actions": actions,
        "observations": actions + 1,
        "camera_views": ["side", "gripper"],
        "duration_s": time.monotonic() - started,
        "policy": "panda_scripted",
        "policy_inputs": ["side", "gripper", "eef_pos", "gripper_width", "gripper_hold_active"],
        "teacher_only_fields": ["cube_pos", "goal_pos"],
    }
    (trial_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "imitation_data")
    args = parser.parse_args()
    if args.trials < 1 or args.max_steps < 1 or args.start_seed < 0:
        parser.error("trials and max-steps must be positive; start-seed must be nonnegative")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    env = gym.make(
        "PandaPickAndPlace-v3",
        render_mode="rgb_array",
        render_target_position=np.array([-0.25, 0.0, 0.26]),
        render_distance=0.65,
        render_yaw=0,
        render_pitch=0,
    ).unwrapped
    policy = PandaScriptedPolicy()
    successes = 0
    nontrivial_successes = 0
    initial_goal_reached_trials = []
    total_actions = 0
    try:
        for number in range(1, args.trials + 1):
            seed = args.start_seed + number - 1
            trial_dir = run_dir / f"trial_{number:03d}"
            trial_dir.mkdir()
            summary = collect_trial(env, policy, seed, trial_dir, args.max_steps)
            summary["trial_number"] = number
            (trial_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            successes += summary["success"]
            nontrivial_successes += summary["success"] and not summary["initial_goal_reached"]
            total_actions += summary["actions"]
            if summary["initial_goal_reached"]:
                initial_goal_reached_trials.append(trial_dir.name)
            print(
                f"trial {number:03d}/{args.trials}: seed={seed} "
                f"{'success' if summary['success'] else summary['termination']} "
                f"actions={summary['actions']} ({successes} successes)",
                flush=True,
            )
    finally:
        env.close()
        (run_dir / "manifest.json").write_text(json.dumps({
            "requested_trials": args.trials,
            "completed_trials": len(list(run_dir.glob("trial_*/summary.json"))),
            "successful_trials": successes,
            "nontrivial_successful_trials": nontrivial_successes,
            "initial_goal_reached_trials": initial_goal_reached_trials,
            "total_actions": total_actions,
            "total_images": 2 * (total_actions + len(list(run_dir.glob("trial_*/summary.json")))),
            "start_seed": args.start_seed,
            "max_steps": args.max_steps,
            "format": "steps.jsonl with paired side and gripper PNGs",
            "policy_coordinates_are_teacher_only": True,
        }, indent=2) + "\n")
        print(f"dataset: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
