"""Show the experiment scene from the fixed side camera."""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

# The project root holds utils.py. A local panda-gym checkout, if present, registers first.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "panda_gym"))
import panda_gym  # noqa: F401 - registers the Panda environments

from utils import (  # noqa: E402
    CAMERA_DISTANCE,
    EXPERIMENT_ENV_ID,
    SIDE_CAMERA_FOV,
    SIDE_CAMERA_HEIGHT,
    SIDE_CAMERA_WIDTH,
    make_env,
)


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


def side_camera(env, width=SIDE_CAMERA_WIDTH, height=SIDE_CAMERA_HEIGHT):
    """Render the experiment's fixed side view in any render mode."""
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
    result = _render_camera(client, width, height, view, projection)
    if result is None or result[2] is None:
        raise CameraUnavailable("PyBullet side camera is unavailable")
    rgba = result[2]
    return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()


def main():
    env = make_env(EXPERIMENT_ENV_ID, render_mode="human")
    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)

    try:
        env.reset()
        fig, ax = plt.subplots(num="Panda side camera")
        camera_image = ax.imshow(side_camera(env))
        ax.set_title(f"Side camera, distance {CAMERA_DISTANCE}")
        ax.axis("off")
        plt.show(block=False)

        while plt.fignum_exists(fig.number):
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
            camera_image.set_data(side_camera(env))
            plt.pause(0.001)  # keep the camera window responsive
            time.sleep(1 / env.metadata["render_fps"])
    except KeyboardInterrupt:
        pass
    finally:
        plt.close("all")
        env.close()


if __name__ == "__main__":
    main()
