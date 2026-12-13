"""Deploy the trained switch with deterministic or GPT expert recovery."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pybullet as p
import torch

from shared.trajectory import frame_pair
from shared.switch_training import ROOT, EXPERT_STEPS, HISTORY, SwitchEnvironment, SwitchNet, load_base, choose_device


class DisplayClosed(Exception):
    pass


class Display:
    def __init__(self, manual=False):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.figure, axes = plt.subplots(1, 2, figsize=(12, 5), num="Learned ACT / expert switch")
        self.images = [ax.imshow(np.zeros((240, 320, 3), dtype=np.uint8)) for ax in axes]
        for ax, name in zip(axes, ("Side", "Gripper")):
            ax.set_title(name)
            ax.axis("off")
        self.closed = False
        self.manual = manual
        self.requests = 0
        self.space_pressed = False
        self.label = -1
        self.figure.canvas.mpl_connect("close_event", self.close_event)
        self.figure.canvas.mpl_connect("key_press_event", self.key)
        self.figure.canvas.mpl_connect("key_release_event", self.release)
        plt.show(block=False)

    def close_event(self, event):
        self.closed = True

    def key(self, event):
        if event.key in ("q", "escape"):
            self.closed = True
        elif self.manual and event.key in (" ", "space") and not self.space_pressed:
            self.requests += 1
            self.space_pressed = True

    def release(self, event):
        if event.key in (" ", "space"):
            self.space_pressed = False

    def request_expert(self, allowed):
        if not self.requests:
            return 0
        self.requests -= 1
        if not allowed:
            print("Expert unavailable or budget exhausted; continuing ACT.", flush=True)
        return int(allowed)

    def update(self, environment, choice, q, seed, delay):
        client = environment.env.sim.physics_client
        if self.closed or not client.isConnected():
            raise DisplayClosed()
        for key, flags in client.getKeyboardEvents().items():
            if key in (ord("q"), 27) and flags & p.KEY_WAS_TRIGGERED:
                raise DisplayClosed()
            if self.manual and key == ord(" ") and flags & p.KEY_WAS_TRIGGERED:
                self.requests += 1
        frames = frame_pair(environment.env)
        for image, name in zip(self.images, ("side", "gripper")):
            image.set_data(frames[name])
        active = "EXPERT" if choice else "ACT"
        label = f"{active} | Step {environment.step}/{environment.settings['max_steps']} | Expert chunks {environment.expert_chunks}"
        controls = (f"Space: 5 expert actions | Queued: {self.requests} | Q: quit" if self.manual
                    else f"Decision Q(ACT)={q[0]:.3f}  Q(expert)={q[1]:.3f} | Q: quit")
        self.figure.suptitle(f"Seed {seed} | {label}\n{controls}")
        self.label = client.addUserDebugText(
            label, [-0.35, -0.25, 0.43], textSize=1.1,
            textColorRGB=[0.9, 0.45, 0.0] if choice else [0.1, 0.35, 0.9],
            replaceItemUniqueId=self.label)
        self.figure.canvas.draw_idle()
        self.plt.pause(max(0.001, delay))
        if self.closed:
            raise DisplayClosed()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="defaults to most recently modified switch_rl_runs/*/best.pt")
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expert", choices=("deterministic", "gpt"), default="deterministic")
    parser.add_argument("--manual-switch", action="store_true",
                        help="Space requests five expert actions; otherwise ACT controls")
    parser.add_argument("--gpt-model", default="openai/gpt-6.2-astra",
                        help="OpenRouter model id when OPENROUTER_API_KEY is set")
    parser.add_argument("--gpt-max-calls", type=int, default=30,
                        help="maximum agent calls per episode, including correction turns")
    parser.add_argument("--gpt-timeout", type=float, default=60.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--step-delay", type=float, default=None, help="GUI default 0.1 seconds per action")
    parser.add_argument("--pause-after", type=float, default=1.0)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "switch_rl_deployments")
    args = parser.parse_args()
    if args.manual_switch and args.headless:
        parser.error("--manual-switch requires a simulator or camera window")
    delay = args.step_delay if args.step_delay is not None else (0.0 if args.headless else 0.1)
    if args.seed < 0 or args.trials < 1 or not np.isfinite([delay, args.pause_after]).all() or min(delay, args.pause_after) < 0:
        parser.error("Invalid seed, trial count, or delay")
    if args.gpt_max_calls < 1 or not np.isfinite(args.gpt_timeout) or args.gpt_timeout <= 0:
        parser.error("GPT call budget and timeout must be positive")
    gpt = None
    if args.expert == "gpt":
        if "/" not in args.gpt_model:
            parser.error("--gpt-model must be a provider/model id, such as openai/gpt-6.2-astra")
        try:
            from shared.gpt_expert import GPTExpert
            gpt = GPTExpert(args.gpt_model, args.gpt_max_calls, args.gpt_timeout)
        except ImportError as error:
            parser.error(f"Install requirements-gpt.txt to enable GPT: {error}")
        except ValueError as error:
            parser.error(str(error))
        if not args.manual_switch:
            print("GPT expert enabled. This switch was trained with deterministic recovery; evaluate its performance with GPT separately.", flush=True)
    paths = list((ROOT / "switch_rl_runs").glob("*/best.pt"))
    path = args.policy or (max(paths, key=lambda item: item.stat().st_mtime) if paths else None)
    if path is None or not path.is_file():
        parser.error("Provide an existing --policy checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("kind") != "manual_recovery_double_dqn" or saved["expert_steps"] != EXPERT_STEPS or saved["history"] != HISTORY:
        parser.error("Incompatible switch checkpoint")
    device = choose_device(args.device)
    torch.set_num_threads(2)
    model, config, sac = load_base(saved["act"], device)
    network = None
    if not args.manual_switch:
        network = SwitchNet(saved["input_size"]).to(device)
        network.load_state_dict(saved["network"])
        network.eval()
    settings = saved["settings"]
    run_dir = args.log_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Policy: {path}\nTraining episode: {saved['episode']} | Horizon: {settings['max_steps']} | Expert chunk: {EXPERT_STEPS}\nLogs: {run_dir}", flush=True)
    if args.manual_switch:
        print("Manual control: ACT runs until Space requests five expert actions. Additional presses queue chunks.", flush=True)
    environment = SwitchEnvironment(model, config, device, settings, render=not args.headless, sac=sac)
    display = None
    results = []
    interrupted = False
    failure = None
    try:
        if environment.input_size != saved["input_size"]:
            raise ValueError("Checkpoint feature size differs from the deployment environment")
        if not args.headless:
            display = Display(manual=args.manual_switch)
        for trial in range(args.trials):
            seed = args.seed + trial
            state = environment.reset(seed)
            if gpt:
                gpt.reset(seed, settings["max_steps"])
            if display:
                display.label = -1
                display.requests = 0
                display.space_pressed = False
            done = False
            total_return = 0.0
            started = time.monotonic()
            with (run_dir / f"seed_{seed}.jsonl").open("w") as log:
                while not done:
                    q = None
                    if network is not None:
                        with torch.inference_mode():
                            q = network(torch.as_tensor(state, device=device)[None])[0].cpu().numpy()
                        if not np.isfinite(q).all():
                            raise ValueError("Switch produced nonfinite Q-values")
                    allowed = environment.expert_allowed() and (gpt is None or gpt.available())
                    choice = int(q.argmax()) if allowed and q is not None else 0
                    start_step = environment.step
                    expert_commands = None
                    gpt_plan = None

                    def refresh(current):
                        if display:
                            display.update(current, choice, q, seed, delay)
                        elif delay:
                            time.sleep(delay)

                    if display:
                        display.update(environment, choice, q, seed, 0)
                    if args.manual_switch:
                        choice = display.request_expert(allowed)
                        if choice:
                            display.update(environment, choice, q, seed, 0)
                    if choice and gpt:
                        print(f"Seed {seed} step {start_step}: waiting for GPT recovery plan", flush=True)
                        try:
                            expert_commands = gpt.plan(environment)
                        except Exception as error:
                            log.write(json.dumps({"step": start_step, "gpt_error": type(error).__name__,
                                                  "gpt_plan": gpt.last_plan}) + "\n")
                            log.flush()
                            raise
                        gpt_plan = gpt.last_plan
                        if expert_commands is None:
                            choice = 0
                            print("GPT ended its recovery session; continuing with ACT.", flush=True)
                    state, _, reward, done, duration = environment.advance(
                        choice, on_step=refresh, expert_commands=expert_commands)
                    if choice and gpt:
                        gpt.last_end_step = environment.step
                    total_return += reward
                    log.write(json.dumps({"step": start_step, "controller": "expert" if choice else "act",
                                          "q_act": float(q[0]) if q is not None else None,
                                          "q_expert": float(q[1]) if q is not None else None,
                                          "switch_mode": "manual" if args.manual_switch else "learned",
                                          "duration": duration, "reward": reward, "done": done,
                                          "expert_chunks": environment.expert_chunks,
                                          "gpt_plan": gpt_plan}) + "\n")
                    log.flush()
                    print(f"Seed {seed} step {start_step}: {'EXPERT' if choice else 'ACT'} for {duration} actions", flush=True)
            result = {"seed": seed, "success": environment.streak >= 5, "steps": environment.step,
                      "expert_chunks": environment.expert_chunks, "expert_actions": environment.expert_actions,
                      "return": total_return, "wall_seconds": time.monotonic() - started}
            if gpt:
                result["gpt"] = gpt.stats()
            results.append(result)
            print(f"Seed {seed}: success={result['success']} expert chunks={result['expert_chunks']} return={total_return:.3f}", flush=True)
            if display and args.pause_after:
                display.update(environment, choice, q, seed, args.pause_after)
    except (KeyboardInterrupt, DisplayClosed):
        interrupted = True
        print("Deployment stopped.", flush=True)
    except Exception as error:
        failure = type(error).__name__
        raise
    finally:
        if display:
            display.plt.close(display.figure)
        environment.env.close()
        if gpt:
            gpt.close()
        summary = {"policy": str(path.resolve()), "settings": settings,
                   "switch_mode": "manual" if args.manual_switch else "learned",
                   "expert": "gpt" if gpt else "deterministic_recovery", "requested_trials": args.trials,
                   "gpt_model": args.gpt_model if gpt else None,
                   "gpt_max_calls": args.gpt_max_calls if gpt else None,
                   "last_episode_gpt": gpt.stats() if gpt else None, "error": failure,
                   "completed_trials": len(results), "interrupted": interrupted, "results": results,
                   "success_rate": float(np.mean([row['success'] for row in results])) if results else None,
                   "mean_expert_chunks": float(np.mean([row['expert_chunks'] for row in results])) if results else None}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed {len(results)} trials | Success rate: {summary['success_rate']} | Mean expert chunks: {summary['mean_expert_chunks']}", flush=True)


if __name__ == "__main__":
    main()
