"""Run a trained ACT vision policy on the live Panda simulator server."""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import torch
from PIL import Image

from shared.simulator_client import SimulatorClient
from shared.rollout_recording import RolloutRecorder
from shared.act_training import ACTPolicy, choose_device, policy_state


def _apply_gripper_key(key: str, override: str | None) -> str | None:
    if key == " ":
        override = "close" if override != "close" else "open"
        print(f"Manual gripper: {override}", flush=True)
    elif key.lower() == "m":
        override = None
        print("Manual gripper: model control", flush=True)
    return override


class _UnixKeyReader:
    def __init__(self, fd: int):
        self.fd = fd

    def read_override(self, override: str | None) -> str | None:
        import select

        while select.select([self.fd], [], [], 0)[0]:
            key = os.read(self.fd, 1).decode("utf-8", errors="ignore")
            if not key:
                break
            override = _apply_gripper_key(key, override)
        return override


class _WindowsKeyReader:
    def read_override(self, override: str | None) -> str | None:
        import msvcrt

        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            override = _apply_gripper_key(key, override)
        return override


@contextmanager
def manual_gripper_keys(enabled: bool):
    """Read terminal keys without blocking the policy control loop."""
    if not enabled or not sys.stdin.isatty():
        yield None
        return
    if sys.platform == "win32":
        yield _WindowsKeyReader()
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield _UnixKeyReader(fd)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def snapshot(client: SimulatorClient, episode: int, completed_action_id: int = 0) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            packet = client.get("/snapshot")
        except HTTPError as error:
            if error.code != 503:
                raise
            time.sleep(0.02)
            continue
        state = packet["state"]
        if state["episode"] == episode and state["last_completed_action_id"] >= completed_action_id:
            return packet
        time.sleep(0.02)
    raise TimeoutError("Timed out waiting for a matching camera snapshot")


def model_input(packet: dict, image_size: int, device: torch.device,
                step: int = 0, state_features: int = 5,
                cameras=("side", "gripper")) -> tuple[torch.Tensor, torch.Tensor]:
    images = []
    for name in cameras:
        pixels = base64.b64decode(packet["images"][name])
        with Image.open(io.BytesIO(pixels)) as image:
            array = np.asarray(image.convert("RGB").resize((image_size, image_size)), dtype=np.uint8).copy()
        images.append(torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0))
    state = packet["state"]
    visible = {
        "policy_state": {
            "eef_pos": state["end_effector_position"],
            "gripper_width": state["gripper_width"],
            "gripper_hold_active": state["gripper_hold_active"],
        }
    }
    return (
        torch.stack(images)[None].to(device),
        torch.from_numpy(policy_state(visible, step, state_features))[None].to(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8766")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--manual-gripper", action="store_true",
                        help="Space toggles close/open in the terminal; m returns gripper control to the model")
    parser.add_argument("--record-dir", type=Path, help="save camera frames and actions for this rollout")
    args = parser.parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if config.get("objective_version", 1) < 2:
        print(
            "Warning: this checkpoint used future actions during validation; "
            "its reported loss does not measure deployment actions. Resume training with train_act.py.",
            flush=True,
        )
    elif config.get("state_features", 5) < 6:
        print(
            "Warning: this checkpoint has no elapsed-step input; it may keep carrying "
            "the cube instead of learning when to release it. Train a new checkpoint.",
            flush=True,
        )
    state_features = config.get("state_features", 5)
    model = ACTPolicy(config["chunk_size"], config["hidden"], config["latent"],
                      config["layers"], state_features).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    client = SimulatorClient(args.server)
    previous = client.wait_for(lambda _: True)["episode"]
    client.post("/reset", {} if args.seed is None else {"seed": args.seed})
    state = client.wait_for(lambda current: current["episode"] > previous)
    episode = state["episode"]
    print(f"episode={episode}, seed={args.seed}, checkpoint epoch={checkpoint['epoch']}", flush=True)
    if args.manual_gripper:
        print("Click a simulator window: Space toggles grip, Up/Down raise/lower, Left/Right move along X, A/D move along Y, M returns control to ACT. "
              "Terminal Space and M also work when the terminal is focused.", flush=True)

    # A new chunk is predicted at every step; overlapping predictions are averaged.
    pending: list[tuple[int, np.ndarray]] = []
    recording = (RolloutRecorder(args.record_dir, str(args.checkpoint), checkpoint["epoch"], args.seed)
                 if args.record_dir is not None else nullcontext())
    with recording as recorder, manual_gripper_keys(args.manual_gripper) as key_reader:
        override = None
        for step in range(args.max_steps):
            packet = snapshot(client, episode)
            before_packet = packet
            images, robot_state = model_input(packet, config["image_size"], device, step, state_features,
                                               config.get("cameras", ["side", "gripper"]))
            with torch.inference_mode():
                chunk, _ = model(images, robot_state)
            pending.append((step, chunk[0].cpu().numpy()))
            pending = [(start, values) for start, values in pending if step - start < len(values)]
            weights = np.asarray([0.7 ** (step - start) for start, _ in pending], dtype=np.float64)
            proposals = np.stack([values[step - start] for start, values in pending])
            action = np.clip(np.average(proposals, axis=0, weights=weights), -1.0, 1.0)
            model_action = action.copy()
            model_gripper = float(action[3])
            model_z = float(action[2])
            if key_reader is not None:
                override = key_reader.read_override(override)
                if override is not None:
                    action[3] = -0.1 if override == "close" else 1.0
            result = client.post("/topics/robot_action", {"action": action.tolist(), "steps": 1})
            packet = snapshot(client, episode, result["action_id"])
            state = packet["state"]
            if recorder is not None:
                recorder.record(step, before_packet, packet, model_action, action,
                                "manual_gripper" if action[3] != model_gripper or state["action"][3] != action[3]
                                else "manual_lift" if state["action"][2] != action[2] else "none")
            if state["placement_confirmed"]:
                if recorder is not None:
                    recorder.finish(True, "stable_placement")
                print(f"success after {step + 1} actions", flush=True)
                return
            if args.manual_gripper or (step + 1) % 10 == 0:
                cube = np.asarray(state["cube_position"])
                goal = np.asarray(state["goal_position"])
                eef = np.asarray(state["end_effector_position"])
                gripper_log = (f"model_gripper={model_gripper:+.2f} "
                               f"applied_gripper={state['action'][3]:+.2f} "
                               f"model_z={model_z:+.2f} applied_z={state['action'][2]:+.2f} "
                               if args.manual_gripper else f"gripper_command={action[3]:+.2f} ")
                print(
                    f"step {step + 1}: eef_cube={np.linalg.norm(eef - cube):.3f} m "
                    f"cube_goal={np.linalg.norm(cube - goal):.3f} m "
                    f"cube_height={cube[2]:.3f} m "
                    f"{gripper_log}"
                    f"gripper_width={state['gripper_width']:.3f} m",
                    flush=True,
                )
        if recorder is not None:
            recorder.finish(False, "step_limit")
    print(f"no confirmed placement after {args.max_steps} actions", flush=True)
    raise SystemExit(3)


if __name__ == "__main__":
    main()
