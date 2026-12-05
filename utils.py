"""Shared experiment settings for the Panda pick-and-place task.

Training, evaluation, and the live simulator use this same table-level
pick-and-place task and the same fixed side camera. The policy still reads
the state dict. Images, when rendered, come from that one camera.
"""

import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  — registers the Panda* environments
import panda_gym.assets as panda_assets
from stable_baselines3.common.monitor import Monitor

# The published wheel omits this file, and PandaFlip-v3 will not start without it.
_CUBE_TEXTURE = Path(__file__).resolve().parent / "assets" / "colored_cube.png"

ENV_IDS = [
    "PandaReach-v3",
    "PandaPush-v3",
    "PandaSlide-v3",
    "PandaPickAndPlace-v3",
    "PandaStack-v3",
    "PandaFlip-v3",
]

EXPERIMENT_ENV_ID = "PandaPickAndPlace-v3"

# Fixed side camera. This is the only view the experiment renders for the agent.
CAMERA_TARGET = np.array([-0.25, 0.0, 0.26])
CAMERA_DISTANCE = 0.65
CAMERA_YAW = 0.0
CAMERA_PITCH = 0.0
CAMERA_ROLL = 0.0
SIDE_CAMERA_WIDTH = 480
SIDE_CAMERA_HEIGHT = 320
SIDE_CAMERA_FOV = 60

# Placement matches the simulator server: cube on the goal, resting on the
# table, gripper open, for this many consecutive steps.
PLACEMENT_SUCCESS_STEPS = 5
CUBE_ON_TABLE_Z = 0.05
GRIPPER_OPEN_WIDTH = 0.06
GRIPPER_CONTACT_WIDTH = 0.055
IDLE_GRIP_COMMAND = -0.01
TARGET_RGBA = [0.1, 0.2, 1.0, 0.1]


def ensure_flip_texture() -> None:
    destination = Path(panda_assets.get_data_path()) / "colored_cube.png"
    if destination.exists() or not _CUBE_TEXTURE.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_CUBE_TEXTURE, destination)


class _GripperHold:
    """Keep a small closing command after the fingers touch the cube."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.active = False

    def reset(self) -> None:
        self.active = False

    def apply(self, requested: np.ndarray) -> np.ndarray:
        action = np.array(requested, copy=True)
        if action[-1] > 0:
            self.active = False
        elif self.enabled and self.active and action[-1] == 0:
            action[-1] = IDLE_GRIP_COMMAND
        return action

    def update(self, requested: np.ndarray, observation: dict) -> None:
        width = observation["observation"][6]
        if self.enabled and requested[-1] < 0 and width <= GRIPPER_CONTACT_WIDTH:
            self.active = True


class ExperimentTaskWrapper(gym.Wrapper):
    """Table-level goals, pale target, gripper hold, and placement success.

    panda-gym ends an episode as soon as the cube is within 5 cm of the goal.
    The simulator instead keeps the goal on the table and ends the episode
    after the cube stays there with the gripper open. The 50-step limit from
    gymnasium still applies.
    """

    def __init__(self, env, gripper_hold: bool = True):
        super().__init__(env)
        self._hold = _GripperHold(enabled=gripper_hold)
        self._streak = 0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        raw = self.env.unwrapped
        goal = observation["desired_goal"].copy()
        goal[2] = raw.task.object_size / 2
        raw.task.goal = goal
        raw.sim.set_base_pose("target", goal, np.array([0.0, 0.0, 0.0, 1.0]))
        raw.sim.physics_client.changeVisualShape(
            raw.sim._bodies_idx["target"], -1, rgbaColor=TARGET_RGBA
        )
        observation["desired_goal"] = goal.copy()
        self._hold.reset()
        self._streak = 0
        info["goal_reached"] = False
        info["placement_confirmed"] = False
        info["is_success"] = False
        info["gripper_hold_active"] = False
        return observation, info

    def step(self, action):
        requested = np.asarray(action, dtype=np.float32)
        applied = self._hold.apply(requested)
        observation, reward, goal_reached, truncated, info = self.env.step(applied)
        self._hold.update(requested, observation)
        cube_z = observation["achieved_goal"][2]
        gripper_width = observation["observation"][6]
        stable = (
            bool(goal_reached)
            and cube_z <= CUBE_ON_TABLE_Z
            and gripper_width >= GRIPPER_OPEN_WIDTH
        )
        self._streak = self._streak + 1 if stable else 0
        confirmed = self._streak >= PLACEMENT_SUCCESS_STEPS
        info["goal_reached"] = bool(goal_reached)
        info["placement_confirmed"] = confirmed
        info["is_success"] = confirmed
        info["gripper_hold_active"] = self._hold.active
        return observation, reward, confirmed, truncated, info


def make_env(
    env_id: str = EXPERIMENT_ENV_ID,
    reward_type: str = "sparse",
    render_mode: str = "rgb_array",
    gripper_hold: bool = True,
):
    """Create the monitored experiment environment.

    ``rgb_array`` runs headless. ``human`` opens the PyBullet window on the
    side-camera pose. Pick-and-place also uses the table-level task wrapper.
    """
    ensure_flip_texture()
    env = gym.make(
        env_id,
        reward_type=reward_type,
        render_mode=render_mode,
        render_target_position=CAMERA_TARGET.copy(),
        render_distance=CAMERA_DISTANCE,
        render_yaw=CAMERA_YAW,
        render_pitch=CAMERA_PITCH,
        render_roll=CAMERA_ROLL,
    )
    if env_id == EXPERIMENT_ENV_ID:
        env = ExperimentTaskWrapper(env, gripper_hold=gripper_hold)
    return Monitor(env)


def model_path(save_dir: Path, algo: str, env_id: str, reward_type: str) -> Path:
    return Path(save_dir) / f"{algo}_her_{env_id}_{reward_type}.zip"
