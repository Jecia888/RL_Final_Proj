# Local Panda Gym adapter for Inspect Robots

This package connects the native Panda simulator in `panda_sim_server.py` to the
`inspect-robots` evaluation loop. The simulator remains a separate process.

## Run the scripted baseline

From the `Reinforcement_learning` directory, start the simulator in one terminal:

```bash
conda activate robot_learning
python panda_sim_server.py --no-auto-reset
```

In another terminal, run three seeded evaluations:

```bash
conda activate robot_learning
python inspect_robots_panda/examples/eval_pick_place.py --trials 3
```

`--no-auto-reset` lets Inspect Robots control exactly when the next trial begins.
The simulator's usual automatic reset remains the default when this flag is absent.
Each trial requests a seeded reset, reads an atomic state-and-camera snapshot,
sends one action at a time, and ends when the server confirms placement.

The adapter exposes `eef_pos`, `cube_pos`, `goal_pos`, `gripper_width`, and
`gripper_hold_active`, plus
the side and gripper cameras. The action is the Panda Gym four-value command:
`[dx, dy, dz, gripper]`, with each value in `[-1, 1]`. Position commands are
world-frame directions scaled by roughly 0.05 m per simulator step; `-1` closes
the gripper and `+1` opens it.

By default, the simulator applies a small closing correction while a grasp is
active, including during idle steps between model calls. Sending a positive
gripper action releases that hold. Use `--no-gripper-hold` on the server to
compare against raw Panda Gym gripper behavior.

The example imports both local source trees directly, so it does not need a
package install. To register `panda_local` and `panda_scripted` as CLI plugins,
install `inspect-robots` and this package in editable mode in an environment
with the build dependencies available.

## Collect imitation demonstrations

For 100 seeded trials with paired side and gripper frames, run from the project
root:

```bash
python collect_imitation_data.py --trials 100
```

The collector uses the same `PandaScriptedPolicy`, camera functions, gripper
hold, and stable-placement check as the live simulator. It runs Panda Gym
directly without a GUI or HTTP server so collection is faster. Every trial,
including failures, is saved under `imitation_data/<run_id>/trial_001/` and so
on. `steps.jsonl` pairs each commanded action with before/after camera PNGs,
policy-visible robot state, reward, and success. Cube and goal coordinates are
stored separately as `teacher_only_state`; a vision policy must not read them.
`manifest.json` reports the number of completed and successful trials.

Train a compact Action Chunking Transformer (ACT) on the camera demonstrations:

```bash
python train_act.py --data-dir imitation_data/<run_id> --epochs 50
```

Resume the same run for 50 more epochs (51–100 after an epoch-50 checkpoint):

```bash
python train_act.py --resume act_runs/<run_id> --epochs 50
```

`--resume` reads `last.pt`, preserves the previous validation trials, appends to
`history.jsonl`, and updates the same checkpoint files. New checkpoints also
save optimizer and random states. Checkpoints made before resume support was
added contain model weights only, so the first continuation starts a fresh
optimizer. By default, training includes all runs under `imitation_data/`;
repeat `--data-dir` to select particular runs. Use distinct collection seeds
across runs: after seeds 0–99, run
`python collect_imitation_data.py --trials 100 --start-seed 100`.

Checkpoints trained before the deployment-path loss update reported validation
loss using demonstrated future actions in the CVAE encoder. Resume such a run
to train and validate with the zero-latent inference path. The old best
checkpoint is kept as `best_legacy.pt`; the updated `best.pt` uses the new
validation measure. The launcher freezes physics between policy commands to
match the demonstration collector's step-by-step timing.

The script excludes trials whose cube starts inside the goal by default,
splits by trial seed into train and validation sets, and saves `best.pt`,
`last.pt`, `config.json`, and `history.jsonl` under `act_runs/<run_id>/`.
It also saves `epoch_0010.pt`, `epoch_0020.pt`, and so on every 10 total
epochs, including across resumed training runs.
The actor reads only the two images, end-effector position, gripper width,
gripper-hold flag, and elapsed action step. It predicts a 10-step action chunk
from each observation. The step input helps it distinguish carry from release
when a single image looks similar in both phases. Training logs
`release_open`: the number of held-out release states where the policy predicts
an open-gripper command. The best checkpoint balances action loss with this
release measure. Older checkpoints without the step input can still be deployed,
but a new run is needed to learn this revised policy.
The `teacher_only_state` coordinates are never passed to this model.

To launch the native simulator and deploy the newest trained checkpoint with
one command, run:

```bash
python deploy_act.py --seed 101
```

For manual grasp and lift during an ACT rollout, run
`python deploy_act.py --seed 1000 --manual-gripper`. Click the PyBullet simulator
or gripper-camera window, then press Space to toggle close/open, hold Up to raise
the arm, or press M to return gripper control to ACT. The terminal prints the
model's gripper and vertical commands beside the actions actually applied.

Use `--checkpoint act_runs/<run_id>/best.pt` to select a specific run, or
`--trials 10` to evaluate consecutive seeds. The launcher closes the simulator
after the rollout. `--headless` skips the native windows. If the active Conda
environment lacks PyTorch, the launcher automatically uses Conda base for the
policy process while keeping the simulator in the active environment. Override
that choice with `--policy-python /path/to/python` if needed.

To run a trained checkpoint against a simulator you started separately, start
`python panda_sim_server.py --no-auto-reset`, then in another terminal run:

```bash
python run_act.py --checkpoint act_runs/<run_id>/best.pt --seed 101
```

The rollout script replans every step and averages overlapping chunks. Checkpoint
validation loss measures imitation, so also check live placement success on
held-out seeds before treating the policy as reliable.

To train a new ACT model without the wrist/gripper camera, run
`./train_act_side_only.sh --device cpu`. This starts a fresh 60-epoch run under
`act_runs_side_only/`, using existing demonstrations and only their side images.
The four action targets, including the gripper command, are still trained.
Override the epoch count with `--epochs N`. Checkpoints save `cameras: ["side"]`;
both `run_act.py` and the local ACT controller follow that setting automatically.
For manual deployment, pass `--checkpoint act_runs_side_only/RUN/best.pt` to
`deploy_act.py`. Existing checkpoints without a camera setting use both views.

To collect full frame sequences for intervention learning from the current
`best.pt` checkpoint, run `./collect_best_interventions.sh`. It evaluates 100
held-out seeds with a 100-action limit. Each trial stores `prefix/steps.jsonl`
and its side/gripper frames; trials with an intervention candidate also store
`act_continue/` and `expert_intervene/` trajectories from the same saved
simulator state. In the intervention branch, the scripted expert takes 10 actions
(the checkpoint's chunk size), then ACT resumes for the remaining steps. Use
`--expert-steps N` to change this budget. The summary records `expert_actions`,
`act_actions_after_handoff`, and `handoff_step`. Every ACT step includes an action band computed from overlapping
chunks predicted on recent camera frames. This band measures prediction
disagreement and is not yet a calibrated confidence interval. The expert branch
uses the scripted Panda teacher; it does not call an LLM. The Bash script only
collects data and prints the new dataset path. Training an intervention model
is a separate, optional step after reviewing the collected trajectories.

For repeatable confidence-triggered interventions, use `./run_switch_controller.sh`.
The saved confidence model estimates ACT's eventual placement success at each
ACT frame. Below `--threshold` (default `0.2`), the controller gives the expert
up to one 10-action chunk, then ACT replans from the next camera frame. The
expert can take over again after at least one ACT action, up to
`--max-interventions` (default `8`). Switching starts at step 20 by default;
use `--min-switch-step 0` to allow it from the first frame. The scripted expert retains its phase
between takeovers. An Inspect Robots LLM agent is available with `--expert
agent --agent-model MODEL`; it receives only side and gripper images and robot
state, with no simulator cube or goal coordinates.

```bash
./run_switch_controller.sh --expert scripted --trials 10
./run_switch_controller.sh --expert scripted --train-threshold --trials 100
./run_switch_controller.sh --expert agent --agent-model gpt-6.2-sol --trials 10
```

Each trial saves full frames, actions, frame-level switch decisions, and a
reward: `+1` for success or `-1` for failure, minus `0.005` per expert action
and `0.02` per intervention by default. `--train-threshold` uses episode reward
to update the threshold with policy gradient and saves `threshold_policy.json`.
Evaluate it on held-out seeds with `--threshold-policy PATH`. The saved
confidence model was fitted on pure ACT trajectories, and its old threshold
was selected against full scripted takeovers; `0.2` is an initial setting for
the repeatable controller, not a validated optimum. The LLM option requires
the local Inspect Robots agent package and a configured model API key.

### Paired option RL dataset and training

The new option RL collector uses the scripted Panda expert for pretraining.
It first records a pure ACT rollout on each seed, labeling every ACT frame
with its eventual success. It then explores the same seed. At sampled decision
frames it saves the simulator state, runs both options from that exact state
(five ACT actions or five expert actions), and continues from one
selected branch. Two sampled forks per trial also roll both branches forward
with the same future exploration choices, providing paired full-return labels
for a contrastive ranking loss. `--fork-every` specifies simulator step spacing
for forks; the default `5` pairs every five-action decision. The expert pays `0.2` reward
per chunk by default; success pays `+1` and failure at the action limit pays `-2`.

```bash
./collect_option_rl_data.sh --start-seed 1600 --trials 100 --max-steps 100 --act-steps 5 --expert-steps 5
./train_option_rl.sh option_rl_data/option_epoch_0057_TIMESTAMP --act-steps 5 --expert-steps 5
```

Training accepts `--intervention-cost 0.2` (the default) to change the chunk
penalty using existing data. It recomputes transition rewards and paired probe
returns from saved outcomes and intervention counts. Retrain the policy to
apply the new penalty; existing policy files retain their original objective.
The trainer also accepts `--failure-reward -2` (the default). It recomputes
terminal failures and paired probe returns from saved outcomes, so changing
this reward requires retraining but no recollection. Deployment reads the
failure reward from the saved checkpoint; older checkpoints retain `-1`.
Collection and training now both default to five-action turns. The trainer
checks the recorded durations and saves them in the checkpoint. The earlier
dataset with one-action ACT turns and ten-action expert turns needs recollection
to train for five-action turns; changing its duration labels would use incorrect
transition endpoints. Pure ACT confidence labels are still recorded every frame.

The collector prints its actual `DATASET_DIR`; pass that path as the trainer's
argument. It stores `act_confidence.jsonl`, `paired_options.jsonl`, branch
frames/actions, and `manifest.json`. The trainer saves `option_policy.pt` and
`option_policy.json` in that directory. Its shared network predicts ACT
success probability and Q values for ACT and expert. Fitted Q targets include
the intervention cost; paired continuation returns supply the contrastive
ranking loss. Train/validation seeds are separate. The saved policy still
needs fresh simulator evaluation before its success rate is known. The
scripted expert uses simulator cube/goal coordinates; those coordinates are
excluded from the model input. LLM agent interventions should be collected
and evaluated separately before using this policy with that agent. The earlier
`run_switch_controller.sh` is a confidence-threshold baseline; it does not load
`option_policy.pt`.

Deploy the trained Q policy in the native simulator with:

```bash
./deploy_option_rl.sh --policy option_rl_data/option_epoch_0057_20261129_234857/option_policy.pt --seed 1500
```

The runner chooses the expert when its learned Q-value exceeds ACT's by
default (`--switch-rule q`). To switch when ACT success confidence is below
10%, use `--switch-rule confidence --confidence-threshold 0.1`. It executes up to
5 ACT actions (`--act-steps 5`) or 5 expert actions (`--expert-steps 5`), then
reassesses. Confidence updates on the display during both kinds of chunk.
The earlier Q policy was trained with 1 ACT action and 10 expert actions per
decision; recollect and retrain using the commands above to match five-action
deployment. The confidence rule uses the
confidence head directly; the intervention penalty affects decisions made
with the Q rule. Both rules respect the intervention limit.
Deployment also applies confidence overrides: below 5% forces an expert chunk,
above 50% forces ACT, and Q values decide in between. Change these with
`--force-expert-below 0.05 --force-act-above 0.50`; values are probabilities.
At exactly either threshold, the normal switching rule applies. An unavailable
expert or exhausted intervention budget takes precedence. Chunk defaults are
currently 1 ACT action and 10 expert actions; pass `--act-steps 5 --expert-steps 5`
to deploy a newly trained 5/5 model.
Every requested expert chunk counts separately, including consecutive chunks.
It uses the same scripted expert as this dataset, preserves expert phase across
chunks, and ends each trial after stable placement or the 100-action horizon.
The live camera window shows side and gripper views, each labeled with the
active controller and ACT success confidence. Confidence refreshes during
expert chunks, and the native simulator also shows a status label. By default,
100 consecutive seeds run with immediate advance on success. Close the camera
window or press Ctrl+C to stop; use `--trials 1` for one trial. The terminal
shows confidence, Q values, and intervention count. Add `--headless --trials 10`
for sequential trials without a window. Decisions and results are saved under
`option_rl_deployments/`; deployment does not train the model.

Resume an interrupted collection with `./collect_option_rl_data.sh --resume-dir
DATASET_DIR`. It restores the original collection settings, skips completed
trials, and archives incomplete trial files under `interrupted/` before retrying
them. The training script can recalculate failure rewards for the combined data.

To watch the scripted baseline operate in the native simulator instead, run
`panda_sim_server.py --no-auto-reset` and then
`inspect_robots_panda/examples/eval_pick_place.py --trials 100` in another
terminal. This path uses the shared `panda_live.py` transport (also exposed by
`pick_and_place_live.py`) and exports successful trials to
`successful_trajectories/`.

Both evaluation examples now store every side and gripper frame through Inspect
Robots. After a successful trial, they export a self-contained directory under
`successful_trajectories/<run_id>/trial_001/`, `trial_002/`, and so on. Trial
numbers follow evaluation order, including failed trials; only successful
trials get an export directory. Each `steps.jsonl` links an executed action to the
side and gripper PNGs before and after the action, along with the corresponding
server states. `summary.json` records the result and wall-clock duration from
the first to final observation, including time spent waiting for the agent.
Agent runs also copy the
model transcript. Unsuccessful trials remain in the normal `inspect_logs/`
archive but do not get a success export.
The state fields in the export include cube and goal coordinates for analysis;
the vision-only agent did not receive those coordinates. In `on_demand` mode,
the exported PNGs cover every simulator step, while `agent_transcript.jsonl`
shows which images the model actually requested.

To reproduce the stock Inspect Robots LLM policy with the OpenAI API, install
the three local packages in editable mode and set `OPENAI_API_KEY` in your shell.
Then run:

```bash
python -m pip install -e ./inspect-robots -e ./inspect-robots/plugins/inspect-robots-agent -e ./inspect_robots_panda
export OPENAI_API_KEY="YOUR_API_KEY"
python inspect_robots_panda/examples/eval_agent.py --model openai/YOUR_MODEL_ID --wire responses
```

The example selects the Responses wire automatically for an `openai/...` model
when `--wire` is omitted.

This baseline uses the stock agent policy with its default `images="always"`:
both camera views are sent with each observation. Its default `max_llm_calls`
is 100. This example sets a 250-step task horizon and uses a vision-only Panda
observation: the agent receives robot pose and gripper width but must locate the
cube and goal from camera views. Inspect Robots does not impose a 20-image
trial limit. Both examples enable the CLI's default bounds clamp and per-step
delta-limit guardrails explicitly because they call the programmatic `eval()`
API, where guards otherwise default to pass-through.

For the stock policy's optional `take_pic` mode without a trial image cap, add
`--images on_demand`. To run your separate 20-frame condition, add both
`--images on_demand --image-limit 20`; requesting both cameras uses two frames.
The scripted baseline uses task state directly.

The adapter reads unmetered `/snapshot` frames for evaluation logs. The optional
20-frame condition meters frames passed to the model. The server's separate
20-image limit still applies to direct `POST /observe` calls.
