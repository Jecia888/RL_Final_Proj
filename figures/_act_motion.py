"""Measure how far ACT gets on seeds where the Astra switch succeeded."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from shared.switch_training import HISTORY, EXPERT_STEPS, SwitchEnvironment, SwitchNet, load_base

ROOT = Path(__file__).resolve().parents[1]
ACT_LOG = ROOT / "logs/eval/act_only_seeds5000_100.json"
SWITCH_LOG = ROOT / "switch_rl_deployments/act_gpt100_combined/summary.json"
SWITCH_PATH = ROOT / (
    "RL_Final_Proj_Weights-20261207T051909Z-1-001/RL_Final_Proj_Weights/"
    "switch_rl_runs/20261202_200438_024181/best.pt"
)


def only_switch_seeds():
    act = json.loads(ACT_LOG.read_text())
    switch = json.loads(SWITCH_LOG.read_text())
    act_ok = {row["seed"]: row["success"] for row in act["results"]}
    switch_ok = {row["seed"]: row["success"] for row in switch["results"]}
    return sorted(seed for seed, ok in act_ok.items() if not ok and switch_ok[seed])


def trace(environment, seed, network, device, use_switch, step_bar=None):
    state = environment.reset(seed)
    if step_bar is not None:
        step_bar.reset()
    commands = []
    eefs = [environment.obs["observation"][:3].copy()]
    cubes = [environment.obs["achieved_goal"].copy()]
    widths = [float(environment.obs["observation"][6])]
    done = False
    while not done:
        if use_switch:
            with torch.inference_mode():
                q = network(torch.as_tensor(state, device=device)[None])[0]
            choice = int(q.argmax().item()) if environment.expert_allowed() else 0
        else:
            choice = 0
        commands.append(np.asarray(environment.proposal if choice == 0 else np.zeros(4), dtype=float))
        state, _, _, done, _ = environment.advance(choice)
        if step_bar is not None:
            step_bar.update(1)
        eefs.append(environment.obs["observation"][:3].copy())
        cubes.append(environment.obs["achieved_goal"].copy())
        widths.append(float(environment.obs["observation"][6]))
    eefs = np.asarray(eefs)
    cubes = np.asarray(cubes)
    commands = np.asarray(commands) if commands else np.zeros((0, 4))
    travel = np.linalg.norm(np.diff(eefs, axis=0), axis=1)
    goal = environment.obs["desired_goal"]
    dist = np.linalg.norm(cubes - goal, axis=1)
    # First step after which the arm moves less than 1 mm for the rest of the episode.
    frozen_at = None
    for index in range(len(travel)):
        if np.all(travel[index:] < 0.001):
            frozen_at = index
            break
    late = travel[20:] if len(travel) > 20 else travel
    return {
        "success": environment.streak >= 5,
        "steps": environment.step,
        "chunks": environment.expert_chunks,
        "min_dist": float(dist.min()),
        "final_dist": float(dist[-1]),
        "max_cube_z": float(cubes[:, 2].max()),
        "eef_travel": float(travel.sum()),
        "late_travel": float(late.sum()) if len(late) else 0.0,
        "mean_abs_xyz": float(np.abs(commands[:, :3]).mean()) if len(commands) else 0.0,
        "late_abs_xyz": float(np.abs(commands[20:, :3]).mean()) if len(commands) > 20 else 0.0,
        "frozen_at": frozen_at,
        "min_width": float(np.min(widths)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(SWITCH_PATH, map_location=device, weights_only=False)
    model, config, sac = load_base(saved["act"], device)
    network = SwitchNet(saved["input_size"]).to(device)
    network.load_state_dict(saved["network"])
    network.eval()
    environment = SwitchEnvironment(model, config, device, saved["settings"], render=False, sac=sac)
    try:
        print(
            "seed act_min_dist act_final act_z act_travel late_travel late_xyz frozen "
            "sw_ok sw_steps sw_chunks",
            flush=True,
        )
        seeds = only_switch_seeds()
        done_seeds = {5001, 5006, 5012}
        outer = tqdm(seeds, desc="seeds", file=sys.stdout, ascii=True, dynamic_ncols=True)
        step_bar = tqdm(total=100, desc="steps", file=sys.stdout, ascii=True, leave=False, dynamic_ncols=True)
        for seed in outer:
            if seed in done_seeds:
                outer.set_postfix_str(f"{seed} already measured")
                continue
            outer.set_postfix_str(f"{seed} ACT")
            act = trace(environment, seed, network, device, use_switch=False, step_bar=step_bar)
            outer.set_postfix_str(f"{seed} switch")
            switch = trace(environment, seed, network, device, use_switch=True, step_bar=step_bar)
            print(
                f"{seed} {act['min_dist']:.3f} {act['final_dist']:.3f} {act['max_cube_z']:.3f} "
                f"{act['eef_travel']:.3f} {act['late_travel']:.3f} {act['late_abs_xyz']:.3f} "
                f"{act['frozen_at']} {switch['success']} {switch['steps']} {switch['chunks']}",
                flush=True,
            )
        step_bar.close()
    finally:
        environment.env.close()


if __name__ == "__main__":
    main()
