"""Launch the native Panda simulator and run a trained ACT policy in one command."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def latest_checkpoint(run_dir: Path = ROOT / "act_runs") -> Path | None:
    checkpoints = sorted(path for path in run_dir.glob("*/best.pt") if path.is_file())
    return checkpoints[-1] if checkpoints else None


def policy_python(explicit: Path | None) -> Path:
    """Find a Python with the inference dependencies before starting the simulator."""
    candidates = [explicit] if explicit is not None else [Path(sys.executable)]
    if explicit is None:
        conda_exe = os.environ.get("CONDA_EXE")
        if conda_exe:
            candidates.append(Path(conda_exe).parent / "python")
        current = Path(sys.executable)
        if current.parent.parent.parent.name == "envs":
            candidates.append(current.parent.parent.parent.parent / "bin" / "python")
    seen = set()
    for candidate in candidates:
        if candidate is None or candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            probe = subprocess.run(
                [str(candidate), "-c", "import torch, numpy, PIL"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return candidate
    if explicit is not None:
        raise RuntimeError(f"Policy Python {explicit} cannot import torch, numpy, and Pillow")
    raise RuntimeError(
        "No Python with torch, numpy, and Pillow was found. "
        "Pass --policy-python /path/to/python or install PyTorch in the active environment."
    )


def server_ready(url: str) -> bool:
    try:
        with urlopen(f"{url}/topics/state", timeout=1) as response:
            return response.status == 200
    except (HTTPError, URLError, TimeoutError, OSError):
        return False


def wait_for_server(process: subprocess.Popen, url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Panda simulator exited during startup (exit code {process.returncode})")
        if server_ready(url):
            return
        time.sleep(0.2)
    raise TimeoutError(f"Panda simulator did not become ready at {url} within {timeout_s:g} seconds")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="use a specific checkpoint instead of automatic selection")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "act_runs",
                        help="search for the latest run with a best.pt here (default: act_runs)")
    parser.add_argument("--seed", type=int, default=101, help="first evaluation seed")
    parser.add_argument("--trials", type=int, default=None,
                        help="default: 100 with manual controls, otherwise 1")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--policy-python", type=Path, default=None, help="Python with PyTorch; auto-detects Conda base")
    parser.add_argument("--headless", action="store_true", help="run without native simulator windows")
    parser.add_argument("--startup-timeout", type=float, default=60)
    parser.add_argument("--pause-after", type=float, default=3,
                        help="seconds to show failed final scenes; success advances immediately")
    parser.add_argument("--manual-gripper", action="store_true",
                        help="Space toggles grip; Up/Down: height, Left/Right: x, A/D: y in simulator windows")
    parser.add_argument("--record-dir", type=Path, help="save per-step rollout images and actions under this directory")
    args = parser.parse_args()
    if args.trials is None:
        args.trials = 100 if args.manual_gripper else 1
    checkpoint = args.checkpoint or latest_checkpoint(args.checkpoint_dir)
    if checkpoint is None:
        parser.error(f"No best.pt found under {args.checkpoint_dir}. Train a model or pass --checkpoint PATH")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint file not found: {checkpoint}")
    if args.trials < 1 or args.max_steps < 1 or not 0 < args.port < 65536 or args.seed < 0:
        parser.error("trials and max-steps must be positive; port must be valid; seed nonnegative")
    if args.startup_timeout <= 0 or args.pause_after < 0:
        parser.error("startup-timeout must be positive and pause-after nonnegative")
    if args.manual_gripper and args.headless and not sys.stdin.isatty():
        parser.error("headless --manual-gripper requires an interactive terminal")
    try:
        inference_python = policy_python(args.policy_python)
    except RuntimeError as error:
        parser.error(str(error))

    url = f"http://127.0.0.1:{args.port}"
    if server_ready(url):
        parser.error(f"A simulator is already responding at {url}; choose another --port")
    record_run = None
    if args.record_dir is not None:
        record_run = args.record_dir.expanduser().resolve() / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        record_run.mkdir(parents=True, exist_ok=False)
        print(f"Recording rollouts in {record_run}", flush=True)
    server_command = [
        sys.executable, str(ROOT / "simulator.py"),
        "--no-auto-reset", "--pause-between-actions", "--port", str(args.port),
    ]
    if args.headless:
        server_command.append("--headless")
    elif args.manual_gripper:
        server_command.append("--manual-controls")
    print(f"Starting Panda simulator at {url}", flush=True)
    process = subprocess.Popen(server_command, cwd=ROOT)
    try:
        wait_for_server(process, url, args.startup_timeout)
        print(f"Simulator ready. ACT checkpoint: {checkpoint}", flush=True)
        print(f"Policy Python: {inference_python}", flush=True)
        successes = 0
        for trial in range(args.trials):
            seed = args.seed + trial
            print(f"Running trial {trial + 1}/{args.trials} (seed {seed})", flush=True)
            policy_command = [
                str(inference_python), "-m", "shared.act_runner",
                "--checkpoint", str(checkpoint.resolve()),
                "--server", url,
                "--seed", str(seed),
                "--max-steps", str(args.max_steps),
                "--device", args.device,
            ]
            if args.manual_gripper:
                policy_command.append("--manual-gripper")
            if record_run is not None:
                policy_command.extend(["--record-dir", str(record_run / f"trial_{trial + 1:03d}_seed_{seed}")])
            result = subprocess.run(policy_command, cwd=ROOT, check=False)
            if args.pause_after and result.returncode == 3:
                time.sleep(args.pause_after)
            if result.returncode == 0:
                successes += 1
                if trial + 1 < args.trials:
                    print("Placement complete; advancing to the next seed.", flush=True)
            elif result.returncode != 3:
                raise RuntimeError(f"ACT rollout exited with code {result.returncode} on seed {seed}")
        print(f"Confirmed placements: {successes}/{args.trials}", flush=True)
    except KeyboardInterrupt:
        print("Stopped by user", flush=True)
    finally:
        stop_server(process)
        if record_run is not None:
            summaries = [json.loads(path.read_text()) for path in record_run.glob("trial_*/summary.json")]
            (record_run / "manifest.json").write_text(json.dumps({
                "checkpoint": str(checkpoint.resolve()),
                "first_seed": args.seed,
                "requested_trials": args.trials,
                "completed_trials": len(summaries),
                "successful_trials": sum(bool(row["success"]) for row in summaries),
                "recorded_actions": sum(row["actions"] for row in summaries),
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
