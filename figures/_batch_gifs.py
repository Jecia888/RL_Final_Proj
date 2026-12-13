"""Write one ACT-versus-switch GIF for every seed where ACT failed and the logged switch succeeded."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

from shared.cameras import side_camera
from shared.switch_training import SwitchEnvironment, SwitchNet, load_base

ROOT = Path(__file__).resolve().parents[1]
ACT_LOG = ROOT / "logs/eval/act_only_seeds5000_100.json"
SWITCH_LOG = ROOT / "switch_rl_deployments/act_gpt100_combined/summary.json"
SWITCH_PATH = ROOT / (
    "RL_Final_Proj_Weights-20261207T051909Z-1-001/RL_Final_Proj_Weights/"
    "switch_rl_runs/20261202_200438_024181/best.pt"
)
OUT_DIR = ROOT / "figures/seed_gifs"


def only_switch_seeds():
    act = json.loads(ACT_LOG.read_text())
    switch = json.loads(SWITCH_LOG.read_text())
    act_ok = {row["seed"]: row["success"] for row in act["results"]}
    switch_ok = {row["seed"]: row["success"] for row in switch["results"]}
    return sorted(seed for seed, ok in act_ok.items() if not ok and switch_ok[seed])


def grab(env):
    return side_camera(env, width=360, height=240)


def rollout(environment, network, device, seed, force_base, step_bar):
    state = environment.reset(seed)
    frames = [grab(environment.env)]
    kinds = ["act"]
    step_bar.reset()
    done = False
    while not done:
        if force_base:
            choice = 0
        else:
            with torch.inference_mode():
                q = network(torch.as_tensor(state, device=device)[None])[0]
            choice = int(q.argmax().item()) if environment.expert_allowed() else 0

        def on_step(current, choice=choice):
            frames.append(grab(current.env))
            kinds.append("expert" if choice else "act")
            step_bar.update(1)

        state, _, _, done, _ = environment.advance(choice, on_step=on_step)
    return {
        "success": environment.streak >= 5,
        "steps": environment.step,
        "chunks": environment.expert_chunks,
        "frames": frames,
        "kinds": kinds,
    }


def compose(base, switch):
    font = ImageFont.truetype("arial.ttf", 16)
    width = base["frames"][0].shape[1]
    height = base["frames"][0].shape[0]
    end = max(base["steps"], switch["steps"])
    panels = []
    for index in range(end + 1):
        left = Image.fromarray(base["frames"][min(index, len(base["frames"]) - 1)])
        right_index = min(index, len(switch["frames"]) - 1)
        right = Image.fromarray(switch["frames"][right_index])
        canvas = Image.new("RGB", (width * 2 + 8, height + 28), (255, 255, 255))
        canvas.paste(left, (0, 28))
        canvas.paste(right, (width + 8, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), f"ACT   step {min(index, base['steps'])}", fill=(20, 50, 90), font=font)
        kind = switch["kinds"][right_index]
        name = "recovery" if kind == "expert" else "ACT"
        draw.text((width + 16, 4), f"Switch ({name})   step {min(index, switch['steps'])}", fill=(20, 50, 90), font=font)
        if kind == "expert" and index <= switch["steps"]:
            draw.rectangle((width + 8, 28, canvas.width - 1, canvas.height - 1), outline=(196, 90, 20), width=4)
        panels.append(canvas)
    panels.extend([panels[-1]] * 6)
    return panels


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(SWITCH_PATH, map_location=device, weights_only=False)
    model, config, sac = load_base(saved["act"], device)
    network = SwitchNet(saved["input_size"]).to(device)
    network.load_state_dict(saved["network"])
    network.eval()
    environment = SwitchEnvironment(model, config, device, saved["settings"], render=False, sac=sac)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = only_switch_seeds()
    lines = ["seed\tact_success\tact_steps\tswitch_success\tswitch_steps\tswitch_chunks\tfile"]
    outer = tqdm(seeds, desc="gifs", file=sys.stdout, ascii=True, dynamic_ncols=True)
    step_bar = tqdm(total=100, desc="steps", file=sys.stdout, ascii=True, leave=False, dynamic_ncols=True)
    try:
        for seed in outer:
            outer.set_postfix_str(f"{seed} ACT")
            base = rollout(environment, network, device, seed, True, step_bar)
            outer.set_postfix_str(f"{seed} switch")
            switch = rollout(environment, network, device, seed, False, step_bar)
            name = (
                f"seed_{seed}_act_{'ok' if base['success'] else 'fail'}"
                f"_switch_{'ok' if switch['success'] else 'fail'}.gif"
            )
            path = OUT_DIR / name
            outer.set_postfix_str(f"{seed} writing")
            panels = compose(base, switch)
            panels[0].save(path, save_all=True, append_images=panels[1:], duration=120, loop=0)
            lines.append(
                f"{seed}\t{base['success']}\t{base['steps']}\t{switch['success']}\t{switch['steps']}\t{switch['chunks']}\t{name}"
            )
            (OUT_DIR / "index.tsv").write_text("\n".join(lines) + "\n")
            tqdm.write(
                f"seed {seed}: ACT {'ok' if base['success'] else 'fail'} {base['steps']} | "
                f"switch {'ok' if switch['success'] else 'fail'} {switch['steps']} chunks {switch['chunks']}"
            )
    finally:
        step_bar.close()
        environment.env.close()


if __name__ == "__main__":
    main()
