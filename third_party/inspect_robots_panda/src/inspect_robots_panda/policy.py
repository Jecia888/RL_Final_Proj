"""Scripted Panda pick-and-place policy for an Inspect Robots baseline."""

from __future__ import annotations

import numpy as np

from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.spaces import ObservationSpace
from inspect_robots.types import Action, ActionChunk, Observation, Termination

from .embodiment import ACTION_SPACE


class PandaScriptedPolicy:
    """Reproduce the original staged controller from state observations."""

    def __init__(self):
        self.info = PolicyInfo(
            name="panda_scripted",
            action_space=ACTION_SPACE,
            observation_space=ObservationSpace(
                state_keys=frozenset({"eef_pos", "cube_pos", "goal_pos", "gripper_width"})
            ),
            terminal_actions=frozenset({"done"}),
        )
        self.config = PolicyConfig(action_horizon=1)
        self._phase = 0
        self._steps = 0
        self._previous_error = float("inf")
        self._cube: np.ndarray | None = None
        self._goal: np.ndarray | None = None

    def reset(self, scene: Scene) -> None:
        """Forget the prior trial's scene and phase progress."""
        self._phase = 0
        self._steps = 0
        self._previous_error = float("inf")
        self._cube = None
        self._goal = None

    def act(self, observation: Observation) -> ActionChunk:
        """Emit one bounded action toward the active phase target."""
        if self._cube is None:
            self._cube = np.asarray(observation.state["cube_pos"], dtype=np.float64).copy()
            self._goal = np.asarray(observation.state["goal_pos"], dtype=np.float64).copy()
        cube, goal = self._cube, self._goal
        assert goal is not None
        phases = (
            ("open", None, 1.0, 4),
            ("above_cube", np.array([cube[0], cube[1], 0.16]), 1.0, 20),
            ("lower_to_cube", np.array([cube[0], cube[1], 0.0]), 1.0, 20),
            ("grasp", None, -0.1, 8),
            ("lift", np.array([cube[0], cube[1], 0.20]), -0.05, 20),
            ("carry", np.array([goal[0], goal[1], 0.20]), -0.05, 30),
            ("lower_to_goal", np.array([goal[0], goal[1], 0.0]), -0.05, 25),
            ("release", None, 1.0, 8),
            ("retreat", np.array([goal[0], goal[1], 0.18]), 1.0, 20),
            ("settle", None, 0.0, 30),
        )
        while self._phase < len(phases):
            _, target, _, limit = phases[self._phase]
            reached = target is not None and self._steps >= 4 and self._previous_error < 0.008
            if self._steps < limit and not reached:
                break
            self._phase += 1
            self._steps = 0
            self._previous_error = float("inf")
        if self._phase == len(phases):
            return ActionChunk(actions=[], terminal=Termination("done"))
        _, target, gripper, _ = phases[self._phase]
        position = np.asarray(observation.state["eef_pos"], dtype=np.float64)
        error = np.zeros(3) if target is None else target - position
        self._previous_error = float(np.linalg.norm(error))
        self._steps += 1
        command = np.append(np.clip(8.0 * error, -1.0, 1.0), gripper)
        return ActionChunk(actions=[Action(data=command)])


def panda_scripted_policy(**kwargs):
    """Construct the registered Panda baseline policy."""
    return PandaScriptedPolicy(**kwargs)
