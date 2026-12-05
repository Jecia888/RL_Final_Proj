"""Map the local Panda server's HTTP snapshots and actions to Inspect Robots."""

from __future__ import annotations

import base64
import io
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from inspect_robots.embodiment import (
    PRIVILEGED_SUCCESS,
    RENDERABLE,
    RESETTABLE,
    SEEDABLE,
    SELF_PACED,
    EmbodimentInfo,
)
from inspect_robots.scene import Scene
from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace, StateField, StateSpec
from inspect_robots.types import Action, Observation, StepResult


ACTION_SPACE = Box(
    shape=(4,),
    low=np.full(4, -1.0),
    high=np.full(4, 1.0),
    semantics=ActionSemantics(
        control_mode="eef_delta_pos",
        frame="world",
        gripper="continuous",
        dim_labels=("dx", "dy", "dz", "gripper"),
    ),
)
OBSERVATION_SPACE = ObservationSpace(
    cameras=(
        CameraSpec(name="side", height=320, width=480, channels=3),
        CameraSpec(name="gripper", height=240, width=320, channels=3),
    ),
    state=StateSpec(
        fields=(
            StateField("eef_pos", (3,), "m"),
            StateField("cube_pos", (3,), "m"),
            StateField("goal_pos", (3,), "m"),
            StateField("gripper_width", (1,), "m"),
            StateField("gripper_hold_active", (1,)),
        )
    ),
)
AGENT_OBSERVATION_SPACE = ObservationSpace(
    cameras=OBSERVATION_SPACE.cameras,
    state=StateSpec(
        fields=(
            StateField("eef_pos", (3,), "m"),
            StateField("gripper_width", (1,), "m"),
            StateField("gripper_hold_active", (1,)),
        )
    ),
)


class PandaServerEmbodiment:
    """Drive one Panda Gym scene through the separately running native server."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8766",
        timeout_s: float = 10.0,
        expose_task_state: bool = True,
    ):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.expose_task_state = expose_task_state
        self._episode: int | None = None
        self._instruction: str | None = None
        self.state_traces: dict[str, list[list[dict]]] = {}
        self._current_trace: list[dict] | None = None
        self.info = EmbodimentInfo(
            name="panda_local",
            action_space=ACTION_SPACE,
            observation_space=OBSERVATION_SPACE if expose_task_state else AGENT_OBSERVATION_SPACE,
            control_hz=30.0,
            is_simulated=True,
            capabilities=frozenset(
                {SEEDABLE, RESETTABLE, PRIVILEGED_SUCCESS, RENDERABLE, SELF_PACED}
            ),
            supported_target_kinds=frozenset({"place_cube"}),
            docs=(
                "Panda Gym pick and place. Actions are [dx, dy, dz, gripper], each in [-1, 1]. "
                "The first three are world-frame direction commands: one unit moves the end "
                "effector approximately 0.05 m per simulator step. Gripper -1 closes and +1 "
                "opens; 0 asks to hold its current width. Once the fingers close around the "
                "cube, the simulator applies a small closing correction between commands so "
                "the cube does not slip while you think. Each command acts for one simulator "
                "step. "
                "For a gentle grasp, center the 4 cm cube between the fingers and close in "
                "short steps. A held cube normally leaves a measured finger width around "
                "0.035 to 0.045 m. Once the width stops decreasing in that range, stop "
                "commanding strong negative gripper values; use gripper 0 or a small negative "
                "value such as -0.05 while lifting and carrying. Repeated -1 commands keep "
                "squeezing with high motor force. If the width "
                "approaches zero, the fingers likely missed the cube: reopen and realign. "
                "If the cube slips, make one small closing correction and observe again. "
                "After closing, lift mostly straight up to about 0.15 to 0.20 m before "
                "moving sideways. Confirm in the side camera that the cube rises with the "
                "fingers; a 4 cm finger width alone does not prove a successful grasp. If "
                "the cube stays on the table, reopen and realign before carrying. "
                "At the goal, open the fingers and let the cube settle on the table. "
                "The green cube is the object; the pale blue cube is the table goal. "
                "Robot pose, gripper width, and gripper_hold_active are always provided. "
                "Cube and goal positions "
                "are provided only when expose_task_state is enabled."
            ),
        )

    def _request(self, path: str, payload: dict[str, object] | None = None) -> object:
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(
            self.url + path,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method="POST" if body is not None else "GET",
        )
        with urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def _wait_for(self, path: str, predicate) -> dict:
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            try:
                value = self._request(path)
            except HTTPError as error:
                if error.code != 503:
                    raise
                time.sleep(0.02)
                continue
            if not isinstance(value, dict):
                raise RuntimeError(f"Panda server returned a non-object from {path}")
            if predicate(value):
                return value
            time.sleep(0.02)
        raise TimeoutError(f"Panda server did not publish a matching {path} within {self.timeout_s}s")

    def _observation(self, snapshot: dict) -> Observation:
        state = snapshot["state"]
        if "gripper_hold_active" not in state:
            raise RuntimeError(
                "The Panda server is running older code without gripper hold. "
                "Stop it and restart panda_sim_server.py --no-auto-reset."
            )
        images = {
            name: np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"))
            for name, encoded in snapshot["images"].items()
        }
        robot_state = {
            "eef_pos": np.asarray(state["end_effector_position"], dtype=np.float64),
            "gripper_width": np.asarray([state["gripper_width"]], dtype=np.float64),
            "gripper_hold_active": np.asarray(
                [float(state["gripper_hold_active"])], dtype=np.float64
            ),
        }
        if self.expose_task_state:
            robot_state["cube_pos"] = np.asarray(state["cube_position"], dtype=np.float64)
            robot_state["goal_pos"] = np.asarray(state["goal_position"], dtype=np.float64)
        return Observation(
            images=images,
            state=robot_state,
            instruction=self._instruction,
            state_time=float(state["timestamp"]),
            image_times={name: float(state["timestamp"]) for name in images},
            extra={"episode": state["episode"], "sequence": state["sequence"]},
        )

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Request exactly one seeded scene reset and wait for its first camera snapshot."""
        previous = self._wait_for("/topics/state", lambda state: True)["episode"]
        selected_seed = seed if seed is not None else scene.init_seed
        payload = {} if selected_seed is None else {"seed": selected_seed}
        self._request("/reset", payload)
        state = self._wait_for("/topics/state", lambda current: current["episode"] > previous)
        self._episode = state["episode"]
        self._instruction = scene.instruction
        snapshot = self._wait_for(
            "/snapshot", lambda item: item["state"]["episode"] == self._episode
        )
        observation = self._observation(snapshot)
        self._current_trace = [dict(snapshot["state"])]
        self.state_traces.setdefault(scene.id, []).append(self._current_trace)
        return observation

    def step(self, action: Action) -> StepResult:
        """Send one robot action and return the matching completed simulator step."""
        if self._episode is None:
            raise RuntimeError("Call reset() before step()")
        command = np.asarray(action.data, dtype=np.float64)
        if command.shape != (4,) or not np.all(np.isfinite(command)) or np.any(np.abs(command) > 1):
            raise ValueError("Panda action must contain four finite values in [-1, 1]")
        result = self._request(
            "/topics/robot_action", {"action": command.tolist(), "steps": 1}
        )
        action_id = result["action_id"]
        state = self._wait_for(
            "/topics/state",
            lambda current: current["episode"] != self._episode
            or current["last_completed_action_id"] >= action_id,
        )
        if state["episode"] != self._episode:
            raise RuntimeError("Panda server changed scenes during the trial; start it with --no-auto-reset")
        snapshot = self._wait_for(
            "/snapshot",
            lambda item: item["state"]["episode"] == self._episode
            and item["state"]["last_completed_action_id"] >= action_id,
        )
        state = snapshot["state"]
        confirmed = bool(state["placement_confirmed"])
        observation = self._observation(snapshot)
        if self._current_trace is not None:
            self._current_trace.append(dict(state))
        return StepResult(
            observation=observation,
            reward=float(state["reward"]),
            terminated=confirmed,
            termination_reason="success" if confirmed else None,
            info={
                "success": confirmed,
                "cube_goal_distance_m": float(
                    np.linalg.norm(
                        np.asarray(state["cube_position"]) - np.asarray(state["goal_position"])
                    )
                ),
                "episode": self._episode,
            },
        )

    def close(self) -> None:
        """Leave the separately launched simulator running for other clients."""
        self._episode = None


def panda_local_embodiment(**kwargs):
    """Construct the registered Panda embodiment from CLI keyword arguments."""
    return PandaServerEmbodiment(**kwargs)
