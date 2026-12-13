"""Frozen SAC policies used as the switch's base controller.

The state policy reads the cube, gripper, and goal. The camera policy is the
asymmetric actor-critic: its actor reads the side camera, a painted goal
marker, and gripper state. Both stay frozen while the switch trains.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th

import shared.cameras  # noqa: F401 - registers panda-gym and must precede asymmetric
import asymmetric  # noqa: F401 - unpickles AsymmetricSACPolicy
from shared.cameras import side_camera
from stable_baselines3 import SAC
from utils import make_env

# Same side-camera size the camera actor was trained on.
_POLICY_WIDTH = 96
_POLICY_HEIGHT = 64
_HIDDEN_MARKER = [0.0, 0.0, 0.0, 0.0]
_VISIBLE_MARKER = [0.1, 0.2, 1.0, 0.1]


def _box_downsample(image: np.ndarray, factor: int = 2) -> np.ndarray:
    height, width, channels = image.shape
    small_h, small_w = height // factor, width // factor
    trimmed = image[: small_h * factor, : small_w * factor]
    pooled = trimmed.reshape(small_h, factor, small_w, factor, channels).mean(axis=(1, 3))
    return np.ascontiguousarray(pooled, dtype=np.uint8)


class FrozenSAC:
    """Goal-conditioned SAC trained on the other branch. Its weights stay fixed."""

    embed_dim = 22

    def __init__(self, path: Path, device: str):
        self.path = str(Path(path).resolve())
        self.camera = "asymmetric" in Path(path).name
        if self.camera:
            probe = make_env(asymmetric=True)
        else:
            probe = gym.make("PandaPickAndPlace-v3")
        self.model = SAC.load(self.path, env=probe, device=device)
        probe.close()
        self.model.policy.set_training_mode(False)
        for parameter in self.model.policy.parameters():
            parameter.requires_grad_(False)
        # The image replay buffer is only needed to resume training.
        self.model.replay_buffer = None
        if type(self.model.policy).__name__ == "AsymmetricSACPolicy":
            self.camera = True
            self.embed_dim = int(self.model.policy.actor.features_dim)
        else:
            self.camera = False

    def proposal_and_embed(self, observation: dict, env) -> tuple[np.ndarray, np.ndarray]:
        """Return the frozen action and the features the switch conditions on."""
        if self.camera:
            policy_obs = self._camera_observation(observation, env)
            action, _ = self.model.predict(policy_obs, deterministic=True)
            obs_tensor, _ = self.model.policy.actor.obs_to_tensor(policy_obs)
            with th.no_grad():
                features = self.model.policy.actor.extract_features(
                    obs_tensor, self.model.policy.actor.features_extractor
                )
            embed = features.detach().float().cpu().numpy().reshape(-1)
        else:
            action, _ = self.model.predict(observation, deterministic=True)
            embed = np.concatenate([
                np.asarray(observation["observation"][:19], dtype=np.float32),
                np.asarray(observation["desired_goal"], dtype=np.float32),
            ])
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return action, np.asarray(embed, dtype=np.float32)

    def _camera_observation(self, observation: dict, env) -> dict:
        """Side image with the target hidden, matching the training wrapper."""
        client = env.sim.physics_client
        body = env.sim._bodies_idx["target"]
        client.changeVisualShape(body, -1, rgbaColor=_HIDDEN_MARKER)
        try:
            frame = side_camera(env, width=_POLICY_WIDTH * 2, height=_POLICY_HEIGHT * 2)
        finally:
            if client.isConnected():
                client.changeVisualShape(body, -1, rgbaColor=_VISIBLE_MARKER)
        state = np.asarray(observation["observation"], dtype=np.float32)
        return {
            "observation": _box_downsample(frame, 2),
            "proprio": state[:7].copy(),
            "privileged": state.copy(),
            "achieved_goal": np.asarray(observation["achieved_goal"], dtype=np.float32),
            "desired_goal": np.asarray(observation["desired_goal"], dtype=np.float32),
        }
