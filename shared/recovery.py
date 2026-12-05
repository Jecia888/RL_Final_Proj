"""Deterministic recovery planned from live robot and object state."""

import numpy as np


class RecoveryController:
    """Plan pick/place waypoints using live cube coordinates and finger contacts."""

    def __init__(self):
        self.phase = "open"
        self.steps = 0
        self.offset = np.zeros(3)

    def grasped(self, env, obs):
        contacts = env.sim.physics_client.getContactPoints(
            bodyA=env.sim._bodies_idx[env.robot.body_name],
            bodyB=env.sim._bodies_idx["object"])
        fingers = {contact[3] for contact in contacts if contact[9] > 0}
        return all(int(index) in fingers for index in env.robot.fingers_indices)

    def enter(self, phase):
        self.phase = phase
        self.steps = 0

    def plan(self, env, obs):
        eef = np.asarray(obs["observation"][:3])
        cube = np.asarray(obs["achieved_goal"])
        goal = np.asarray(obs["desired_goal"])
        grasp_height = max(0.0, float(cube[2]) - 0.02)
        aligned = np.linalg.norm(eef[:2] - cube[:2]) < 0.012
        at_grasp_height = abs(float(eef[2]) - grasp_height) < 0.012
        width = float(obs["observation"][6])
        self.offset = eef - cube
        if self.grasped(env, obs):
            self.enter("lift")
        elif np.linalg.norm(cube - goal) < 0.025:
            self.enter("release")
        elif aligned and at_grasp_height and width >= 0.035:
            self.enter("grasp")
        elif aligned and eef[2] >= grasp_height - 0.008:
            self.enter("descend")
        else:
            self.enter("open")
        print(f"Recovery planned from current state: {self.phase}", flush=True)

    def action(self, env, obs):
        eef = np.asarray(obs["observation"][:3])
        cube = np.asarray(obs["achieved_goal"])
        goal = np.asarray(obs["desired_goal"])
        width = float(obs["observation"][6])
        # Replan from the observed drop location when a carried cube slips.
        if self.phase in ("carry", "lower") and not self.grasped(env, obs):
            self.plan(env, obs)
        if self.steps >= 80:
            self.plan(env, obs)
        target = eef.copy()
        grip = 0.0
        next_phase = None
        if self.phase == "open":
            grip = 1.0
            if width >= 0.07:
                next_phase = "raise"
        elif self.phase == "raise":
            target[2] = max(0.18, float(cube[2]) + 0.14)
            grip = 1.0
            if abs(target[2] - eef[2]) < 0.01:
                next_phase = "approach"
        elif self.phase == "approach":
            target = np.array([cube[0], cube[1], max(0.18, cube[2] + 0.14)])
            grip = 1.0
            if np.linalg.norm(target - eef) < 0.01:
                next_phase = "descend"
        elif self.phase == "descend":
            target = np.array([cube[0], cube[1], max(0.0, cube[2] - 0.02)])
            grip = 1.0
            if np.linalg.norm(target - eef) < 0.008:
                next_phase = "grasp"
        elif self.phase == "grasp":
            grip = -0.1
            if self.grasped(env, obs):
                self.offset = eef - cube
                next_phase = "lift"
            elif self.steps >= 15:
                next_phase = "open"
        elif self.phase == "lift":
            target = np.array([cube[0] + self.offset[0], cube[1] + self.offset[1], 0.20])
            grip = -0.05
            if eef[2] >= 0.18:
                next_phase = "carry" if self.grasped(env, obs) and cube[2] > 0.06 else "open"
        elif self.phase == "carry":
            target = np.array([goal[0] + self.offset[0], goal[1] + self.offset[1], 0.20])
            grip = -0.05
            if np.linalg.norm(target - eef) < 0.01:
                next_phase = "lower"
        elif self.phase == "lower":
            target = goal + self.offset
            target[2] = max(0.0, target[2])
            grip = -0.05
            if np.linalg.norm(cube - goal) < 0.015 or np.linalg.norm(target - eef) < 0.008:
                next_phase = "release"
        elif self.phase == "release":
            grip = 1.0
            if self.steps >= 8:
                next_phase = "retreat"
        elif self.phase == "retreat":
            target[2] = 0.18
            grip = 1.0
            if abs(eef[2] - target[2]) < 0.01:
                next_phase = "settle"
        elif self.phase == "settle" and self.steps >= 12:
            self.plan(env, obs)
        command = np.r_[np.clip(8.0 * (target - eef), -1.0, 1.0), grip]
        self.steps += 1
        if next_phase is not None:
            self.enter(next_phase)
        return command


