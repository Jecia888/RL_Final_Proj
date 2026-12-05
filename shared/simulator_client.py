"""Complete Panda pick and place through the standalone simulator server."""

import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np


class EpisodeSucceeded(Exception):
    """The server completed the placement and moved to the next scene."""


class SimulatorClient:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def get(self, path):
        with urlopen(self.base_url + path, timeout=5) as response:
            return json.load(response)

    def post(self, path, payload):
        request = Request(
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def state(self):
        return self.get("/topics/state")

    def reset(self):
        previous = self.wait_for(lambda state: True)["episode"]
        self.post("/reset", {})
        return self.wait_for(lambda state: state["episode"] > previous)

    def wait_for(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                state = self.state()
            except HTTPError as error:
                if error.code != 503:
                    raise
                time.sleep(0.02)
                continue
            if predicate(state):
                return state
            time.sleep(0.02)
        raise TimeoutError("Simulator did not publish the expected state")

    def step(self, action, episode):
        result = self.post("/topics/robot_action", {"action": action.tolist(), "steps": 1})
        action_id = result["action_id"]
        return self.wait_for(
            lambda state: state["episode"] != episode or state["last_completed_action_id"] >= action_id
        )


def run_phase(client, state, name, target, gripper, max_steps):
    print(name, flush=True)
    episode = state["episode"]
    for step in range(max_steps):
        position = np.asarray(state["end_effector_position"])
        error = np.zeros(3) if target is None else target - position
        action = np.append(np.clip(8.0 * error, -1.0, 1.0), gripper).astype(float)
        state = client.step(action, episode)
        if state["episode"] != episode:
            if state.get("last_successful_episode") == episode:
                raise EpisodeSucceeded
            raise RuntimeError("The simulator reset before the placement completed")
        if target is not None and step >= 3 and np.linalg.norm(error) < 0.008:
            break
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8766")
    parser.add_argument("--no-reset", action="store_true", help="use the current scene")
    args = parser.parse_args()
    client = SimulatorClient(args.server)
    state = client.wait_for(lambda current: True) if args.no_reset else client.reset()
    episode = state["episode"]
    cube = np.asarray(state["cube_position"])
    goal = np.asarray(state["goal_position"])
    phases = [
        ("open", None, 1.0, 4),
        ("above_cube", np.array([cube[0], cube[1], 0.16]), 1.0, 20),
        ("lower_to_cube", np.array([cube[0], cube[1], 0.0]), 1.0, 20),
        ("grasp", None, -0.1, 8),
        ("lift", np.array([cube[0], cube[1], 0.20]), -0.05, 20),
        ("carry", np.array([goal[0], goal[1], 0.20]), -0.05, 30),
        ("lower_to_goal", np.array([goal[0], goal[1], 0.0]), -0.05, 25),
        ("release", None, 1.0, 8),
        ("retreat", np.array([goal[0], goal[1], 0.18]), 1.0, 20),
    ]
    try:
        for name, target, gripper, steps in phases:
            state = run_phase(client, state, name, target, gripper, steps)
            if name == "lift" and state["cube_position"][2] < 0.08:
                raise RuntimeError("The grasp failed; run the driver again for a new trial")
    except EpisodeSucceeded:
        print("Pick and place complete; server loaded the next scene")
        return
    error = np.linalg.norm(np.asarray(state["cube_position"]) - goal)
    print(f"Cube-to-goal distance: {error:.3f} m")
    if error >= 0.05:
        raise SystemExit("Placement missed the goal")
    next_state = client.wait_for(lambda current: current["episode"] != episode, timeout=15)
    if next_state.get("last_successful_episode") != episode:
        raise RuntimeError("The server reset without confirming the placement")
    print("Pick and place complete; server loaded the next scene")


if __name__ == "__main__":
    main()
