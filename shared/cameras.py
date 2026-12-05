"""Side and gripper camera rendering shared with ACT demonstrations."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p

# The cloned project lives beside this script; its Python package is one level inside it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "panda_gym"))
import panda_gym  # noqa: F401 - registers the Panda environments


class CameraUnavailable(RuntimeError):
    """PyBullet did not return a frame, usually after its GUI disconnected."""


def _render_camera(client, width, height, view, projection):
    """Retry one missing Tiny Renderer frame while the physics client is alive."""
    result = client.getCameraImage(
        width, height, viewMatrix=view, projectionMatrix=projection,
        renderer=p.ER_TINY_RENDERER,
    )
    if (result is None or result[2] is None) and client.isConnected():
        result = client.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=projection,
            renderer=p.ER_TINY_RENDERER,
        )
    return result


def side_camera(env, width=480, height=320):
    """Render the environment's configured side view in any render mode."""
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
        fov=60, aspect=width / height, nearVal=0.1, farVal=100.0
    )
    result = _render_camera(client, width, height, view, projection)
    if result is None or result[2] is None:
        raise CameraUnavailable("PyBullet side camera is unavailable")
    rgba = result[2]
    return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()


def gripper_camera(env, width=320, height=240, target_opacity=None):
    """Render the gripper view, optionally blending a translucent target."""
    robot = env.unwrapped.robot
    sim = env.unwrapped.sim
    client = sim.physics_client

    position = sim.get_link_position(robot.body_name, robot.ee_link)
    orientation = sim.get_link_orientation(robot.body_name, robot.ee_link)
    rotation = np.asarray(client.getMatrixFromQuaternion(orientation)).reshape(3, 3)

    # Keep the fingers at the lower edge while looking toward the table.
    eye = position + rotation @ np.array([0.08, 0.0, -0.08])
    eye[2] = max(eye[2], 0.08)  # keep the camera above the table during a grasp
    forward = rotation @ np.array([-0.30, 0.0, 1.0])
    up = rotation @ np.array([1.0, 0.0, 0.0])
    view = client.computeViewMatrix(eye, eye + forward, up)
    projection = client.computeProjectionMatrixFOV(
        fov=100, aspect=width / height, nearVal=0.02, farVal=5.0
    )
    result = _render_camera(client, width, height, view, projection)
    if result is None or result[2] is None or result[4] is None:
        raise CameraUnavailable("PyBullet gripper camera is unavailable")
    rgba, segmentation = result[2], result[4]
    frame = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()
    if target_opacity is None:
        return frame

    target_id = sim._bodies_idx["target"]
    target_pixels = (np.asarray(segmentation).reshape(height, width) & 0xFFFFFF) == target_id
    if not np.any(target_pixels):
        return frame

    # Tiny Renderer ignores alpha, so render the scene once without the target.
    target_position = sim.get_base_position("target")
    target_orientation = sim.get_base_orientation("target")
    try:
        sim.set_base_pose("target", np.array([0.0, 0.0, -10.0]), target_orientation)
        background_result = _render_camera(client, width, height, view, projection)
    finally:
        if client.isConnected():
            sim.set_base_pose("target", target_position, target_orientation)

    if background_result is None or background_result[2] is None:
        return frame  # the optional transparency pass failed; use the first render

    background = np.asarray(background_result[2], dtype=np.uint8).reshape(height, width, 4)[..., :3]
    frame[target_pixels] = (
        target_opacity * frame[target_pixels]
        + (1.0 - target_opacity) * background[target_pixels]
    ).astype(np.uint8)
    return frame


