"""Run the Panda simulator and expose live camera, state, and action topics."""

import argparse
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

from shared.cameras import CameraUnavailable, gripper_camera, side_camera  # registers panda_gym
from shared.live_stream import LiveStream

TARGET_OPACITY = 0.25
SUCCESS_STEPS = 5
SUCCESS_PAUSE_SECONDS = 1.0
IDLE_GRIP_COMMAND = -0.01


class GripperHold:
    """Maintain a small closing command between actions after finger contact."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.active = False

    def reset(self):
        self.active = False

    def apply(self, requested):
        action = np.array(requested, copy=True)
        if action[-1] > 0:
            self.active = False
        elif self.enabled and self.active and action[-1] == 0:
            action[-1] = IDLE_GRIP_COMMAND
        return action

    def update(self, requested, observation):
        if self.enabled and requested[-1] < 0 and observation["observation"][6] <= 0.055:
            self.active = True


class WindowControls:
    """Apply manual gripper and arm commands from the simulator windows."""

    def __init__(self):
        self.gripper: str | None = None
        self.held_arrows: set[str] = set()

    def reset(self):
        self.gripper = None
        self.held_arrows.clear()

    def press(self, key: str):
        if key == "space":
            self.gripper = "close" if self.gripper != "close" else "open"
            print(f"Window gripper: {self.gripper}", flush=True)
        elif key == "m":
            self.gripper = None
            self.held_arrows.clear()
            print("Window arm and gripper: model control", flush=True)
        elif key in ("up", "down", "left", "right", "a", "d"):
            self.held_arrows.add(key)

    def release(self, key: str):
        self.held_arrows.discard(key)

    def poll_pybullet(self, client):
        for key, flags in client.getKeyboardEvents().items():
            name = ("space" if key == ord(" ") else "m" if key in (ord("m"), ord("M"))
                    else "a" if key in (ord("a"), ord("A"))
                    else "d" if key in (ord("d"), ord("D"))
                    else {p.B3G_UP_ARROW: "up", p.B3G_DOWN_ARROW: "down",
                          p.B3G_LEFT_ARROW: "left", p.B3G_RIGHT_ARROW: "right"}.get(key))
            if name is None:
                continue
            if flags & p.KEY_WAS_TRIGGERED:
                self.press(name)
            if flags & p.KEY_WAS_RELEASED:
                self.release(name)

    def apply(self, requested):
        action = np.array(requested, copy=True)
        if self.gripper is not None:
            action[3] = -0.1 if self.gripper == "close" else 1.0
        if self.held_arrows:
            action[:3] = 0.0
            action[0] = 0.5 * (int("right" in self.held_arrows) - int("left" in self.held_arrows))
            action[1] = 0.5 * (int("d" in self.held_arrows) - int("a" in self.held_arrows))
            action[2] = 0.5 * (int("up" in self.held_arrows) - int("down" in self.held_arrows))
        return action


def reset_scene(env, seed=None):
    observation, _ = env.reset(seed=seed)
    goal = observation["desired_goal"].copy()
    goal[2] = env.task.object_size / 2
    env.task.goal = goal
    env.sim.set_base_pose("target", goal, np.array([0.0, 0.0, 0.0, 1.0]))
    env.sim.physics_client.changeVisualShape(
        env.sim._bodies_idx["target"], -1, rgbaColor=[0.1, 0.2, 1.0, 0.1]
    )
    observation["desired_goal"] = goal.copy()
    return observation


def placement_is_stable(observation, goal_reached):
    cube = observation["achieved_goal"]
    return (
        goal_reached
        and cube[2] <= 0.05
        and observation["observation"][6] >= 0.06
    )


def state_packet(
    observation, action, reward, success, episode, completed_action_id,
    placement_confirmed=False, last_successful_episode=None, gripper_hold_active=False,
):
    return {
        "episode": episode,
        "action": action.tolist(),
        "reward": float(reward),
        "success": bool(success),
        "placement_confirmed": bool(placement_confirmed),
        "last_successful_episode": last_successful_episode,
        "last_completed_action_id": completed_action_id,
        "end_effector_position": observation["observation"][:3].tolist(),
        "gripper_width": float(observation["observation"][6]),
        "gripper_hold_active": bool(gripper_hold_active),
        "cube_position": observation["achieved_goal"].tolist(),
        "goal_position": observation["desired_goal"].tolist(),
        "observation": observation["observation"].tolist(),
    }


def publish_frame(
    stream, env, observation, action, reward, success, episode, completed_id,
    image=None, placement_confirmed=False, last_successful_episode=None,
    gripper_hold_active=False,
):
    wrist = gripper_camera(env, target_opacity=TARGET_OPACITY)
    if image is not None:
        image.set_data(wrist)
    stream.publish(
        state_packet(
            observation, action, reward, success, episode, completed_id,
            placement_confirmed, last_successful_episode, gripper_hold_active,
        ),
        side_camera(env),
        wrist,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--headless", action="store_true", help="run without native simulator windows")
    parser.add_argument(
        "--no-auto-reset", action="store_true",
        help="keep a completed scene until a client requests reset (for evaluation)",
    )
    parser.add_argument(
        "--no-gripper-hold", action="store_true",
        help="disable the small closing correction and use raw Panda Gym gripper actions",
    )
    parser.add_argument(
        "--pause-between-actions", action="store_true",
        help="freeze physics between robot commands, matching step-by-step demonstration collection",
    )
    parser.add_argument(
        "--manual-controls", action="store_true",
        help="Space toggles gripper; Up/Down: height, Left/Right: x, A/D: y; M returns control to ACT",
    )
    args = parser.parse_args()

    env = gym.make(
        "PandaPickAndPlace-v3",
        render_mode="rgb_array" if args.headless else "human",
        render_target_position=np.array([-0.25, 0.0, 0.26]),
        render_distance=0.65,
        render_yaw=0,
        render_pitch=0,
    ).unwrapped
    stream = None
    figure = None
    try:
        stream = LiveStream(args.port)
        stream.set_mode("manual")
        stream.start()
        observation = reset_scene(env)
        episode = 0
        completed_id = 0
        last_successful_episode = None
        success_streak = 0
        reset_at = None
        zero = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        gripper_hold = GripperHold(enabled=not args.no_gripper_hold)
        controls = WindowControls() if args.manual_controls else None
        if not args.headless:
            figure, ax = plt.subplots(num="Panda gripper camera")
            image = ax.imshow(gripper_camera(env, target_opacity=TARGET_OPACITY))
            ax.set_title("Green: cube     Pale blue: target" +
                         ("\nSpace: grip | Up/Down: height | Left/Right: x | A/D: y | M: model" if controls else ""))
            ax.axis("off")
            if controls is not None:
                figure.canvas.mpl_connect(
                    "key_press_event",
                    lambda event: controls.press(
                        "space" if event.key in (" ", "space") else event.key.lower()
                    ) if event.key else None,
                )
                figure.canvas.mpl_connect(
                    "key_release_event",
                    lambda event: controls.release(event.key.lower()) if event.key else None,
                )
            plt.show(block=False)
        else:
            image = None
        stream.begin_episode()
        publish_frame(stream, env, observation, zero, -1.0, False, episode, completed_id, image)
        print(f"Panda simulator ready: http://127.0.0.1:{stream.port}", flush=True)
        print(f"Gripper hold: {'enabled' if gripper_hold.enabled else 'disabled'}", flush=True)
        if controls is not None:
            print("Click the PyBullet or gripper-camera window: Space toggles close/open, "
                  "hold Up/Down to raise/lower, Left/Right along world X, A/D along world Y; "
                  "release arrows to resume ACT movement; M returns arm/gripper to ACT.", flush=True)

        while args.headless or plt.fignum_exists(figure.number):
            if not env.sim.physics_client.isConnected():
                print("PyBullet window closed; stopping server", flush=True)
                break
            if controls is not None:
                controls.poll_pybullet(env.sim.physics_client)
            requested_reset, reset_seed = stream.consume_reset_request()
            automatic_reset = (
                not args.no_auto_reset
                and reset_at is not None
                and time.monotonic() >= reset_at
            )
            if requested_reset or automatic_reset:
                if automatic_reset:
                    last_successful_episode = episode
                observation = reset_scene(env, seed=reset_seed if requested_reset else None)
                episode += 1
                success_streak = 0
                reset_at = None
                gripper_hold.reset()
                if controls is not None:
                    controls.reset()
                stream.begin_episode()
                publish_frame(
                    stream, env, observation, zero, -1.0, False, episode, completed_id,
                    image, last_successful_episode=last_successful_episode,
                )
            requested_action, finished_id = stream.next_command()
            if requested_action is None:
                if args.pause_between_actions:
                    if figure is not None:
                        plt.pause(0.001)
                    time.sleep(0.01)
                    continue
                requested_action = zero
            controlled_action = controls.apply(requested_action) if controls is not None else requested_action
            action = gripper_hold.apply(controlled_action)
            observation, reward, success, _, _ = env.step(action)
            gripper_hold.update(controlled_action, observation)
            if finished_id is not None:
                completed_id = finished_id
            success_streak = success_streak + 1 if placement_is_stable(observation, success) else 0
            confirmed = success_streak >= SUCCESS_STEPS
            if confirmed and reset_at is None:
                reset_at = time.monotonic() + SUCCESS_PAUSE_SECONDS
                next_step = "waiting for reset" if args.no_auto_reset else "loading next scene"
                print(f"Episode {episode}: placement complete; {next_step}", flush=True)
            elif not confirmed:
                reset_at = None
            publish_frame(
                stream, env, observation, action, reward, success, episode, completed_id,
                image, confirmed, last_successful_episode, gripper_hold.active,
            )
            if figure is not None:
                plt.pause(0.001)
            time.sleep(1 / env.metadata["render_fps"])
    except KeyboardInterrupt:
        pass
    except CameraUnavailable as error:
        print(f"Camera stopped: {error}", flush=True)
    except Exception:
        if env.sim.physics_client.isConnected():
            raise
        print("PyBullet window closed; stopping server", flush=True)
    finally:
        if stream is not None:
            stream.stop()
        plt.close("all")
        env.close()


if __name__ == "__main__":
    main()
