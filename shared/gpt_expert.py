"""Five-action GPT recovery from the current in-process simulator state."""

import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in ("inspect-robots/src", "inspect_robots_panda/src",
                  "inspect-robots/plugins/inspect-robots-agent/src"):
    sys.path.insert(0, str(ROOT / "third_party" / directory))

from inspect_robots.policy_adapter import ToolAdapter
from inspect_robots.tools import Tool, ToolLibrary, ToolResult
from inspect_robots.types import Action, ActionChunk, Observation
from inspect_robots.scene import Scene
from inspect_robots.task import TaskEnvelope
from inspect_robots_agent import LLMAgentPolicy
from inspect_robots_panda import PandaServerEmbodiment

from shared.trajectory import frame_pair


class ChunkAdapter(ToolAdapter):
    def __init__(self, chunk_size, **kwargs):
        super().__init__(**kwargs)
        self.chunk_size = chunk_size

    def execute_sequence(self, arguments, observation):
        try:
            commands = np.asarray(arguments.get("actions"), dtype=float)
        except (TypeError, ValueError):
            return ToolResult(error="actions must be a numeric array")
        if (commands.shape != (self.chunk_size, 4)
                or not np.isfinite(commands).all()
                or (np.abs(commands) > 1).any()):
            return ToolResult(error=f"Supply exactly {self.chunk_size} actions, each with four finite values in [-1, 1].")
        if not isinstance(arguments.get("note"), str) or not arguments["note"].strip():
            return ToolResult(error="Include a note explaining the motion.")
        return ToolResult(
            chunk=ActionChunk(actions=[Action(data=row.copy()) for row in commands]),
            note=f"executing {self.chunk_size} Panda actions before observing again",
        )

    @property
    def tools(self):
        sequence = Tool(
            name="execute_sequence",
            schema={"type": "function", "function": {
                "name": "execute_sequence",
                "description": f"Execute exactly {self.chunk_size} sequential Panda commands. Each is [dx, dy, dz, gripper] in [-1, 1]. Each command lasts one simulator step. Observe again after the sequence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "actions": {"type": "array", "minItems": self.chunk_size,
                                    "maxItems": self.chunk_size,
                                    "items": {"type": "array", "minItems": 4, "maxItems": 4,
                                              "items": {"type": "number", "minimum": -1, "maximum": 1}}},
                        "note": {"type": "string"},
                    },
                    "required": ["actions", "note"], "additionalProperties": False,
                },
            }},
            run=self.execute_sequence,
        )
        auxiliary = [tool for tool in super().tools
                     if tool.kind == "termination" or tool.name == "take_pic"]
        return ToolLibrary([sequence, *auxiliary])


class RecoveryAgent(LLMAgentPolicy):
    def bind(self, embodiment_info):
        super().bind(embodiment_info)
        self._adapter = ChunkAdapter(5, images="always")
        self._adapter.bind(embodiment_info)


class GPTExpert:
    def __init__(self, model, max_calls=30, timeout=60.0):
        openrouter = bool(os.environ.get("OPENROUTER_API_KEY"))
        openai = bool(os.environ.get("OPENAI_API_KEY"))
        if not openrouter and not openai:
            raise ValueError(
                "Set OPENROUTER_API_KEY or OPENAI_API_KEY before deploying --expert gpt"
            )
        # OpenRouter speaks chat completions and keeps the provider/model id.
        # A direct OpenAI key uses the Responses API instead.
        route = (
            {"wire": "chat", "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"}
            if openrouter
            else {"wire": "responses"}
        )
        self.model = model
        self.max_calls = max_calls
        self.policy = RecoveryAgent(
            model=model, images="always", wire_capture=False,
            max_llm_calls=max_calls, max_retries=1, timeout_s=timeout,
            **route,
            eval_notes=(
                "You provide short recovery interventions for an ACT controller. "
                "ACT may move the robot between your interventions. Use the current "
                "images and state to continue from its actual progress. Preserve an "
                "existing grasp. If aligned at grasp height, close the gripper immediately. "
                "Use execute_sequence to plan exactly five [dx, dy, dz, gripper] actions. "
                "ACT takes over after your sequence. Each command acts for one simulator "
                "step, and the environment pauses while you reason. The motion report "
                "explains intervening ACT actions. Use done/give_up only if you cannot "
                "provide another recovery sequence; the simulator checks success."
            ),
        )
        # Reuse the embodiment description without connecting to its HTTP server.
        self.policy.bind(PandaServerEmbodiment(expose_task_state=False).info)
        self.disabled = False
        self.last_end_step = 0
        self.planning_seconds = 0.0
        self.last_plan = None

    def reset(self, seed, max_steps):
        self.policy.bind_task(TaskEnvelope(name="panda-recovery", max_steps=max_steps))
        self.policy.reset(Scene(id=f"seed-{seed}", instruction="Pick up the green cube and place it at the pale blue goal", init_seed=seed))
        self.disabled = False
        self.last_end_step = 0
        self.planning_seconds = 0.0
        self.last_plan = None

    def available(self):
        return not self.disabled and self.policy._calls_used < self.max_calls

    def stats(self):
        # These counters belong to the bundled Inspect Robots agent version.
        return {"model": self.model, "llm_calls": self.policy._calls_used,
                "usage": dict(self.policy._usage_totals),
                "planning_seconds": self.planning_seconds}

    def close(self):
        self.policy._client.close()

    def plan(self, environment):
        obs = environment.obs
        now = time.monotonic()
        frames = frame_pair(environment.env)
        observation = Observation(
            images=frames,
            state={"eef_pos": np.asarray(obs["observation"][:3], dtype=float),
                   "gripper_width": np.array([obs["observation"][6]], dtype=float),
                   "gripper_hold_active": np.array([float(environment.hold.active)])},
            instruction="Pick up the green cube and place it at the pale blue goal",
            state_time=now, image_times={name: now for name in frames},
            extra={"env_step": environment.step,
                   "motion_report": {"lines": [
                       f"ACT has executed {environment.step - self.last_end_step} actions since the previous expert chunk. "
                       "Recover from the current images and robot pose."]}},
        )
        before = self.policy._calls_used
        started = time.monotonic()
        try:
            chunk = self.policy.act(observation)
        finally:
            elapsed = time.monotonic() - started
            self.planning_seconds += elapsed
            self.last_plan = {"planning_seconds": elapsed,
                              "llm_calls": self.policy._calls_used - before}
        if chunk.terminal is not None:
            self.disabled = True
            self.last_plan["terminal"] = chunk.terminal.kind
            self.last_plan["reason"] = chunk.terminal.reason
            return None
        commands = np.asarray([action.data for action in chunk.actions], dtype=float)
        if commands.shape != (5, 4) or not np.isfinite(commands).all() or (np.abs(commands) > 1).any():
            raise ValueError("GPT returned an invalid five-action sequence")
        self.last_plan["commands"] = commands.tolist()
        return commands
