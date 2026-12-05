"""Train a compact vision ACT policy on collect_imitation_data.py trajectories."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVE_VERSION = 3


def policy_state(record: dict, step: int = 0, state_features: int = 5) -> np.ndarray:
    """Only read the state available to the deployed image policy."""
    state = record["policy_state"]
    values = [*state["eef_pos"], state["gripper_width"], float(state["gripper_hold_active"])]
    if state_features == 6:
        values.append(min(step, 250) / 100.0)
    elif state_features != 5:
        raise ValueError(f"Unsupported policy state size: {state_features}")
    return np.asarray(values, dtype=np.float32)


def load_views(paths: dict[str, str], root: Path, size: int,
               cameras=("side", "gripper")) -> torch.Tensor:
    views = []
    for name in cameras:
        with Image.open(root / paths[name]) as image:
            pixels = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.uint8).copy()
        views.append(torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0))
    return torch.stack(views)


class TrajectoryDataset(Dataset):
    def __init__(self, trials: list[Path], chunk_size: int, image_size: int, state_features: int = 5,
                 cameras=("side", "gripper")):
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.state_features = state_features
        self.cameras = tuple(cameras)
        self.episodes: list[tuple[Path, list[dict]]] = []
        self.indices: list[tuple[int, int]] = []
        for trial in tqdm(trials, desc="Loading rollout data", unit="trial"):
            with (trial / "steps.jsonl").open() as file:
                steps = [json.loads(line) for line in file if line.strip()]
            if not steps:
                continue
            episode_index = len(self.episodes)
            self.episodes.append((trial, steps))
            self.indices.extend((episode_index, step) for step in range(len(steps)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_index, step = self.indices[index]
        root, rows = self.episodes[episode_index]
        row = rows[step]
        remaining = min(self.chunk_size, len(rows) - step)
        actions = np.zeros((self.chunk_size, 4), dtype=np.float32)
        actions[:remaining] = np.asarray(
            [rows[j]["action"] for j in range(step, step + remaining)], dtype=np.float32
        )
        valid = np.zeros(self.chunk_size, dtype=np.bool_)
        valid[:remaining] = True
        return {
            "images": load_views(row["before_images"], root, self.image_size, self.cameras),
            "state": torch.from_numpy(policy_state(row["before_state"], step, self.state_features)),
            "actions": torch.from_numpy(actions),
            "valid": torch.from_numpy(valid),
            "release": torch.tensor(
                step > 0 and row["action"][3] > 0.9 and rows[step - 1]["action"][3] < 0,
                dtype=torch.bool,
            ),
        }


class CameraEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, hidden, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, cameras = images.shape[:2]
        features = self.network(images.reshape(batch * cameras, *images.shape[2:]))
        return features.flatten(2).transpose(1, 2).reshape(batch, cameras * 9, -1)


class ACTPolicy(nn.Module):
    """CVAE action encoder plus transformer action-chunk decoder."""

    def __init__(self, chunk_size: int = 10, hidden: int = 128, latent: int = 32,
                 layers: int = 2, state_features: int = 5):
        super().__init__()
        self.chunk_size = chunk_size
        self.hidden = hidden
        self.latent = latent
        self.cameras = CameraEncoder(hidden)
        self.state_projection = nn.Linear(state_features, hidden)
        self.action_projection = nn.Linear(4, hidden)
        self.action_positions = nn.Parameter(torch.randn(1, chunk_size + 1, hidden) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.action_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden, 4, hidden * 4, dropout=0.1, batch_first=True),
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.posterior = nn.Linear(hidden, latent * 2)
        self.latent_projection = nn.Linear(latent, hidden)
        self.camera_positions = nn.Parameter(torch.randn(1, 18, hidden) * 0.02)
        self.query_positions = nn.Parameter(torch.randn(1, chunk_size, hidden) * 0.02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(hidden, 4, hidden * 4, dropout=0.1, batch_first=True),
            num_layers=layers,
        )
        self.action_head = nn.Linear(hidden, 4)

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = images.shape[0]
        if images.shape[1] not in (1, 2):
            raise ValueError("ACT expects one or two camera views")
        state_token = self.state_projection(state)
        kl = state_token.new_zeros(())
        if actions is not None:
            if valid is None:
                raise ValueError("valid mask required with training actions")
            tokens = torch.cat(
                [self.cls.expand(batch, -1, -1) + state_token[:, None, :],
                 self.action_projection(actions)], dim=1
            ) + self.action_positions
            padding = torch.cat(
                [torch.zeros(batch, 1, dtype=torch.bool, device=valid.device), ~valid], dim=1
            )
            encoded = self.action_encoder(tokens, src_key_padding_mask=padding)
            mean, log_variance = self.posterior(encoded[:, 0]).chunk(2, dim=-1)
            log_variance = log_variance.clamp(-10, 10)
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
            kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(dim=-1).mean()
        else:
            latent = state_token.new_zeros(batch, self.latent)
        memory = torch.cat(
            [self.cameras(images) + self.camera_positions[:, :images.shape[1] * 9],
             state_token[:, None, :],
             self.latent_projection(latent)[:, None, :]], dim=1
        )
        queries = self.query_positions.expand(batch, -1, -1)
        predicted = self.action_head(self.decoder(queries, memory)).tanh()
        return predicted, kl


def read_trials(data_dirs: list[Path], include_initial_goal: bool) -> list[Path]:
    trials = []
    seeds = set()
    duplicate_count = 0
    for data_dir in tqdm(data_dirs, desc="Scanning data runs", unit="run"):
        summaries = sorted(data_dir.glob("trial_*/summary.json"))
        if not summaries:
            raise ValueError(f"No trial summaries found in {data_dir}")
        for path in tqdm(summaries, desc=f"Reading {data_dir.name}", unit="trial", leave=False):
            summary = json.loads(path.read_text())
            seed = summary["seed"]
            if seed in seeds:
                duplicate_count += 1
                continue
            seeds.add(seed)
            if summary.get("success") and (include_initial_goal or not summary.get("initial_goal_reached")):
                trials.append(path.parent)
    if duplicate_count:
        print(f"Skipped {duplicate_count} duplicate-seed trial(s) across data runs", flush=True)
    if len(trials) < 2:
        raise ValueError(f"Need at least two successful trials in {data_dirs}")
    return trials


def saved_validation_trials(config: dict) -> set[Path]:
    """Resolve both older trial names and newer full paths from a checkpoint."""
    data_dirs = config["data_dir"]
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    saved = set()
    for name in config["val_trials"]:
        path = Path(name)
        if path.is_absolute() or path.parent != Path("."):
            if not path.is_dir() and "imitation_data" in path.parts:
                data_index = path.parts.index("imitation_data")
                path = ROOT.joinpath(*path.parts[data_index:])
            saved.add(path.resolve())
            continue
        matches = [(Path(data_dir) / path).resolve() for data_dir in data_dirs]
        existing = [candidate for candidate in matches if candidate.is_dir()]
        if len(existing) != 1:
            raise ValueError(f"Could not identify saved validation trial {name!r}")
        saved.add(existing[0])
    return saved


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def loss_for_batch(model: ACTPolicy, batch: dict, device: torch.device, kl_weight: float) -> tuple[torch.Tensor, float, float]:
    images = batch["images"].to(device)
    state = batch["state"].to(device)
    actions = batch["actions"].to(device)
    valid = batch["valid"].to(device)
    # Deployment has no demonstrated future actions, so optimize that exact path.
    prior_prediction, _ = model(images, state)
    channel_weights = actions.new_tensor([1.0, 1.0, 1.0, 2.0])
    prior_l1 = (((prior_prediction - actions).abs() * channel_weights).mean(dim=-1) * valid).sum() / valid.sum()
    if not model.training:
        return prior_l1, float(prior_l1.detach()), 0.0
    posterior_prediction, kl = model(images, state, actions, valid)
    posterior_l1 = (((posterior_prediction - actions).abs() * channel_weights).mean(dim=-1) * valid).sum() / valid.sum()
    release = batch["release"].to(device)
    release_loss = (prior_prediction[release, 0, 3] - 1.0).abs().mean() if release.any() else prior_l1.new_zeros(())
    return prior_l1 + 0.25 * posterior_l1 + 0.5 * release_loss + kl_weight * kl, float(prior_l1.detach()), float(kl.detach())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", help="repeat to combine runs; defaults to all imitation_data runs")
    parser.add_argument("--resume", type=Path, help="existing run directory or its last.pt checkpoint")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "act_runs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--cameras", nargs="+", choices=("side", "gripper"), default=None,
                        help="camera inputs, e.g. --cameras side excludes the wrist camera")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--latent", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--state-features", type=int, choices=(5, 6), default=6,
                        help="6 includes elapsed action step; 5 loads older checkpoints")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-initial-goal", action="store_true")
    parser.add_argument("--max-updates", type=int, default=None, help="small smoke run; limits train batches per epoch")
    args = parser.parse_args()
    resume_checkpoint = None
    run_dir = None
    if args.resume is not None:
        resume_path = args.resume / "last.pt" if args.resume.is_dir() else args.resume
        if resume_path.name != "last.pt" or not resume_path.is_file():
            parser.error("--resume must point to a run directory or its last.pt")
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        run_dir = resume_path.parent
        saved_config = resume_checkpoint["config"]
        saved_cameras = saved_config.get("cameras", ["side", "gripper"])
        if args.cameras is not None and args.cameras != saved_cameras:
            parser.error("Resume must use the checkpoint's cameras; start a new run to change them")
        args.cameras = saved_cameras
        for key in ("chunk_size", "image_size", "hidden", "latent", "layers", "batch_size",
                    "learning_rate", "kl_weight", "val_fraction", "seed", "include_initial_goal"):
            setattr(args, key, saved_config[key])
        args.state_features = saved_config.get("state_features", 5)
    if args.cameras is None:
        args.cameras = ["side", "gripper"]
    if len(set(args.cameras)) != len(args.cameras):
        parser.error("camera names must be unique")
    if args.data_dir is None:
        candidates = sorted((ROOT / "imitation_data").glob("*/manifest.json"))
        if not candidates:
            parser.error("No imitation_data run found; pass --data-dir")
        args.data_dir = [path.parent for path in candidates]
    if min(args.epochs, args.batch_size, args.chunk_size, args.image_size, args.hidden, args.latent, args.layers) < 1:
        parser.error("epochs, sizes, hidden, latent, and layers must be positive")
    if not 0 < args.val_fraction < 1 or args.learning_rate <= 0 or args.kl_weight < 0:
        parser.error("val-fraction must be between 0 and 1; learning rate positive; KL weight nonnegative")
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("max-updates must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    trials = read_trials(args.data_dir, args.include_initial_goal)
    if resume_checkpoint is None:
        random.Random(args.seed).shuffle(trials)
        val_count = max(1, round(len(trials) * args.val_fraction))
        train_trials, val_trials = trials[val_count:], trials[:val_count]
    else:
        val_paths = saved_validation_trials(saved_config)
        available = {path.resolve() for path in trials}
        if not val_paths <= available:
            missing = sorted(str(path) for path in val_paths - available)
            raise ValueError(f"Saved validation trials are missing from --data-dir: {missing[:3]}")
        train_trials = [path for path in trials if path.resolve() not in val_paths]
        val_trials = [path for path in trials if path.resolve() in val_paths]
        if not train_trials:
            raise ValueError("No training trials remain after preserving the validation split")
    train_set = TrajectoryDataset(train_trials, args.chunk_size, args.image_size, args.state_features, args.cameras)
    val_set = TrajectoryDataset(val_trials, args.chunk_size, args.image_size, args.state_features, args.cameras)
    print(f"Loaded rollout indexes: {len(train_set)} training frames and {len(val_set)} validation frames. "
          "Camera images load in the batch progress bars.", flush=True)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = choose_device(args.device)
    model = ACTPolicy(args.chunk_size, args.hidden, args.latent, args.layers, args.state_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    if run_dir is None:
        run_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=False)
    start_epoch = 1 if resume_checkpoint is None else int(resume_checkpoint["epoch"]) + 1
    final_epoch = start_epoch + args.epochs - 1
    config = {**vars(args), "data_dir": [str(p) for p in args.data_dir],
              "resume": None if args.resume is None else str(args.resume),
              "output_dir": str(args.output_dir), "device": str(device),
              "objective_version": OBJECTIVE_VERSION,
              "total_epochs": final_epoch,
              "train_trials": [str(p.resolve()) for p in train_trials],
              "val_trials": [str(p.resolve()) for p in val_trials]}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"train={len(train_trials)} trials/{len(train_set)} steps, val={len(val_trials)} trials/{len(val_set)} steps, device={device}, cameras={args.cameras}", flush=True)
    best = float("inf")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model"])
        same_objective = resume_checkpoint.get("config", {}).get("objective_version") == OBJECTIVE_VERSION
        if same_objective and "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        else:
            print("Previous checkpoint used a different training objective or lacks optimizer state; starting a fresh AdamW optimizer.", flush=True)
        best_path = run_dir / "best.pt"
        if not same_objective:
            if best_path.is_file():
                legacy_best = run_dir / "best_legacy.pt"
                if not legacy_best.exists():
                    import shutil

                    shutil.copy2(best_path, legacy_best)
                print(f"Archived previous best checkpoint at {legacy_best}; its validation loss used the old objective.", flush=True)
        elif best_path.is_file():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            best = float(best_checkpoint.get("selection_score", best_checkpoint["val_loss"]))
        else:
            best = float(resume_checkpoint["val_loss"])
        if "python_rng_state" in resume_checkpoint:
            random.setstate(resume_checkpoint["python_rng_state"])
            np.random.set_state(resume_checkpoint["numpy_rng_state"])
            torch.set_rng_state(resume_checkpoint["torch_rng_state"])
        print(f"Resuming {run_dir} at epoch {start_epoch}; best validation loss={best:.4f}", flush=True)
    epoch_bar = tqdm(range(start_epoch, final_epoch + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        train_losses = []
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch} train", unit="batch", leave=False)
        for update, batch in enumerate(train_bar, 1):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = loss_for_batch(model, batch, device, args.kl_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
            train_bar.set_postfix(loss=f"{train_losses[-1]:.4f}")
            if args.max_updates is not None and update >= args.max_updates:
                break
        model.eval()
        val_losses = []
        release_total = 0
        release_open = 0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch} val", unit="batch", leave=False)
            for update, batch in enumerate(val_bar, 1):
                loss, _, _ = loss_for_batch(model, batch, device, args.kl_weight)
                val_losses.append(float(loss))
                release = batch["release"].to(device)
                if release.any():
                    predicted, _ = model(batch["images"].to(device), batch["state"].to(device))
                    release_total += int(release.sum())
                    release_open += int((predicted[release, 0, 3] > 0.5).sum())
                if args.max_updates is not None and update >= args.max_updates:
                    break
        train_loss, val_loss = float(np.mean(train_losses)), float(np.mean(val_losses))
        release_rate = None if release_total == 0 else release_open / release_total
        selection_score = val_loss + (0.1 * (1.0 - release_rate) if release_rate is not None else 0.0)
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": config, "epoch": epoch, "val_loss": val_loss,
            "release_open_rate": release_rate, "selection_score": selection_score,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        save_checkpoint(run_dir / "last.pt", checkpoint)
        if selection_score < best:
            best = selection_score
            save_checkpoint(run_dir / "best.pt", checkpoint)
        if epoch % 10 == 0:
            milestone = run_dir / f"epoch_{epoch:04d}.pt"
            save_checkpoint(milestone, checkpoint)
            print(f"saved periodic checkpoint: {milestone}", flush=True)
        with (run_dir / "history.jsonl").open("a") as file:
            file.write(json.dumps({"epoch": epoch, "train_loss": train_loss,
                                   "val_loss": val_loss, "release_open_rate": release_rate,
                                   "selection_score": selection_score,
                                   "objective_version": OBJECTIVE_VERSION}) + "\n")
        rate = "n/a" if release_total == 0 else f"{release_open}/{release_total}"
        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}", release_open=rate)
        print(f"epoch {epoch:03d}: train={train_loss:.4f} val={val_loss:.4f} release_open={rate} best_score={best:.4f}", flush=True)
    print(f"checkpoint: {run_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
