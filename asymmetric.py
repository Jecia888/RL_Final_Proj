"""Asymmetric actor-critic for the side camera.

Pinto et al., RSS 2018: the actor is trained on the camera, and the critic is
trained on the simulator state. Hindsight replay relabels the target
coordinates. The actor never reads those coordinates. It sees them as a marker
painted into the camera frame, so a relabeled target moves the marker.
"""

import numpy as np
import pybullet as p
import torch as th
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import SACPolicy

from utils import (
    CAMERA_DISTANCE,
    CAMERA_PITCH,
    CAMERA_ROLL,
    CAMERA_TARGET,
    CAMERA_YAW,
    SIDE_CAMERA_FOV,
)


def camera_matrices(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """View and projection matrices for the fixed side camera, column-major."""
    client = p.connect(p.DIRECT)
    try:
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAMERA_TARGET.tolist(),
            distance=CAMERA_DISTANCE,
            yaw=CAMERA_YAW,
            pitch=CAMERA_PITCH,
            roll=CAMERA_ROLL,
            upAxisIndex=2,
            physicsClientId=client,
        )
        projection = p.computeProjectionMatrixFOV(
            fov=SIDE_CAMERA_FOV,
            aspect=width / height,
            nearVal=0.1,
            farVal=100.0,
            physicsClientId=client,
        )
    finally:
        p.disconnect(client)
    return (
        np.array(view, dtype=np.float32).reshape(4, 4, order="F"),
        np.array(projection, dtype=np.float32).reshape(4, 4, order="F"),
    )


class ActorCameraExtractor(BaseFeaturesExtractor):
    """Side-camera image, a painted goal marker, and the gripper's own state."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        image_space = observation_space.spaces["observation"]
        channels, self.height, self.width = image_space.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(channels + 1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            blank = th.zeros(1, channels + 1, self.height, self.width)
            flat = self.cnn(blank).shape[1]
        proprio_dim = observation_space.spaces["proprio"].shape[0]
        self.head = nn.Sequential(nn.Linear(flat + proprio_dim, features_dim), nn.ReLU())
        view, projection = camera_matrices(self.width, self.height)
        self.register_buffer("view", th.as_tensor(view))
        self.register_buffer("proj", th.as_tensor(projection))

    def _goal_channel(self, goals: th.Tensor) -> th.Tensor:
        ones = th.ones(goals.shape[0], 1, device=goals.device, dtype=goals.dtype)
        hom = th.cat([goals, ones], dim=1)
        clip = hom @ self.view.T @ self.proj.T
        clip = clip / clip[:, 3:4].clamp(min=1e-6)
        px = (clip[:, 0] + 1.0) * 0.5 * self.width
        py = (1.0 - clip[:, 1]) * 0.5 * self.height
        ys = th.arange(self.height, device=goals.device, dtype=goals.dtype).view(1, self.height, 1)
        xs = th.arange(self.width, device=goals.device, dtype=goals.dtype).view(1, 1, self.width)
        dy = ys - py.view(-1, 1, 1)
        dx = xs - px.view(-1, 1, 1)
        sigma = 4.0
        blob = th.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        return blob.unsqueeze(1)

    def forward(self, observations: dict) -> th.Tensor:
        image = observations["observation"]
        goals = observations["desired_goal"]
        proprio = observations["proprio"]
        if goals.ndim == 1:
            goals = goals.unsqueeze(0)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        scene = th.cat([image, self._goal_channel(goals)], dim=1)
        return self.head(th.cat([self.cnn(scene), proprio], dim=1))


class CriticStateExtractor(BaseFeaturesExtractor):
    """Full simulator state and the target coordinates. No camera."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        width = observation_space.spaces["privileged"].shape[0] + observation_space.spaces["desired_goal"].shape[0]
        self.net = nn.Sequential(
            nn.Linear(width, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> th.Tensor:
        state = th.cat([observations["privileged"], observations["desired_goal"]], dim=-1)
        return self.net(state)


class AsymmetricSACPolicy(SACPolicy):
    """SAC policy whose actor reads the camera and whose critic reads the state."""

    def make_actor(self, features_extractor=None):
        if features_extractor is None:
            features_extractor = ActorCameraExtractor(self.observation_space)
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        from stable_baselines3.sac.policies import Actor

        return Actor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        if features_extractor is None:
            features_extractor = CriticStateExtractor(self.observation_space)
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        from stable_baselines3.common.policies import ContinuousCritic

        return ContinuousCritic(**critic_kwargs).to(self.device)
