"""Shared experiment settings for the Panda pick-and-place task.

Training, evaluation, and the live simulator use this same table-level
pick-and-place task and the same fixed side camera. The default policy reads
the state dict. The vision policy hides the target xyz and reads that camera.
"""

import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  — registers the Panda* environments
import panda_gym.assets as panda_assets
import pybullet as p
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
# Same view as the side camera, scaled down so a replay buffer of frames fits in memory.
# Rendered at twice this size and averaged, so the small cube and target survive the scale.
POLICY_CAMERA_WIDTH = 96
POLICY_CAMERA_HEIGHT = 64

# Placement matches the simulator server: cube on the goal, resting on the
# table, gripper open, for this many consecutive steps.
PLACEMENT_SUCCESS_STEPS = 5
CUBE_ON_TABLE_Z = 0.05
GRIPPER_OPEN_WIDTH = 0.06
GRIPPER_CONTACT_WIDTH = 0.055
IDLE_GRIP_COMMAND = -0.01
TARGET_RGBA = [0.1, 0.2, 1.0, 0.1]
# The display marker is nearly transparent. The vision policy needs a marker it can see.
VISION_TARGET_RGBA = [0.2, 0.45, 1.0, 0.9]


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


def render_side_camera(env, width: int, height: int) -> np.ndarray:
    """Render the fixed side camera. Works headless and with the GUI open."""
    raw = env.unwrapped
    client = raw.sim.physics_client
    view = client.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=raw.render_target_position,
        distance=raw.render_distance,
        yaw=raw.render_yaw,
        pitch=raw.render_pitch,
        roll=raw.render_roll,
        upAxisIndex=2,
    )
    projection = client.computeProjectionMatrixFOV(
        fov=SIDE_CAMERA_FOV, aspect=width / height, nearVal=0.1, farVal=100.0
    )
    result = client.getCameraImage(
        width, height, viewMatrix=view, projectionMatrix=projection, renderer=p.ER_TINY_RENDERER
    )
    if (result is None or result[2] is None) and client.isConnected():
        result = client.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=projection, renderer=p.ER_TINY_RENDERER
        )
    if result is None or result[2] is None:
        raise RuntimeError("PyBullet side camera is unavailable")
    rgba = np.asarray(result[2], dtype=np.uint8).reshape(height, width, 4)
    return rgba[..., :3].copy()


def _box_downsample(image: np.ndarray, factor: int) -> np.ndarray:
    height, width, channels = image.shape
    small_h, small_w = height // factor, width // factor
    trimmed = image[: small_h * factor, : small_w * factor]
    pooled = trimmed.reshape(small_h, factor, small_w, factor, channels).mean(axis=(1, 3))
    return np.ascontiguousarray(pooled, dtype=np.uint8)


class SideCameraPolicyWrapper(gym.ObservationWrapper):
    """Hide the target coordinates and show the side camera instead.

    The simulator still knows the true target, so the reward and the placement
    check are unchanged. The policy sees the marker in the image. Gripper and
    cube state stay; the target xyz and the duplicate achieved-goal vector do not.
    """

    def __init__(self, env, width: int = POLICY_CAMERA_WIDTH, height: int = POLICY_CAMERA_HEIGHT):
        super().__init__(env)
        self._width = width
        self._height = height
        state_space = env.observation_space.spaces["observation"]
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8),
                "state": gym.spaces.Box(
                    state_space.low, state_space.high, dtype=np.float32
                ),
            }
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        raw = self.env.unwrapped
        raw.sim.physics_client.changeVisualShape(
            raw.sim._bodies_idx["target"], -1, rgbaColor=VISION_TARGET_RGBA
        )
        return self.observation(observation), info

    def observation(self, observation):
        frame = render_side_camera(self.env, self._width * 2, self._height * 2)
        return {
            "image": _box_downsample(frame, 2),
            "state": np.asarray(observation["observation"], dtype=np.float32),
        }


class AsymmetricCameraWrapper(gym.ObservationWrapper):
    """Camera for the actor, coordinates for the critic.

    The side image hides the target marker. The actor is given that image, its
    own gripper state, and a goal image painted from the target coordinates.
    The critic still sees the full state and the target coordinates, which is
    what hindsight replay relabels. This is the split from Pinto et al., 2018.
    """

    def __init__(self, env, width: int = POLICY_CAMERA_WIDTH, height: int = POLICY_CAMERA_HEIGHT):
        super().__init__(env)
        self._width = width
        self._height = height
        full = env.observation_space.spaces["observation"]
        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8),
                "proprio": gym.spaces.Box(full.low[:7], full.high[:7], dtype=np.float32),
                "privileged": gym.spaces.Box(full.low, full.high, dtype=np.float32),
                "achieved_goal": env.observation_space.spaces["achieved_goal"],
                "desired_goal": env.observation_space.spaces["desired_goal"],
            }
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._hide_target()
        return self.observation(observation), info

    def _hide_target(self) -> None:
        raw = self.env.unwrapped
        raw.sim.physics_client.changeVisualShape(
            raw.sim._bodies_idx["target"], -1, rgbaColor=[0.0, 0.0, 0.0, 0.0]
        )

    def observation(self, observation):
        frame = render_side_camera(self.env, self._width * 2, self._height * 2)
        state = np.asarray(observation["observation"], dtype=np.float32)
        return {
            "observation": _box_downsample(frame, 2),
            "proprio": state[:7].copy(),
            "privileged": state.copy(),
            "achieved_goal": np.asarray(observation["achieved_goal"], dtype=np.float32),
            "desired_goal": np.asarray(observation["desired_goal"], dtype=np.float32),
        }


def make_env(
    env_id: str = EXPERIMENT_ENV_ID,
    reward_type: str = "sparse",
    render_mode: str = "rgb_array",
    gripper_hold: bool = True,
    vision: bool = False,
    asymmetric: bool = False,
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
    if asymmetric:
        env = AsymmetricCameraWrapper(env)
    elif vision:
        env = SideCameraPolicyWrapper(env)
    return Monitor(env)


def model_path(
    save_dir: Path,
    algo: str,
    env_id: str,
    reward_type: str,
    vision: bool = False,
    asymmetric: bool = False,
) -> Path:
    if asymmetric:
        kind = "asymmetric"
    elif vision:
        kind = "camera"
    else:
        kind = "her"
    return Path(save_dir) / f"{algo}_{kind}_{env_id}_{reward_type}.zip"
