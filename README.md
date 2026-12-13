# ACT and learned expert intervention

The project has five command-line components. Shared implementations live in `shared/`, and local dependency source and licenses live in `third_party/`.

```text
assignment_submission/
  collect_act.py       Collect ACT demonstrations
  train_act.py         Train ACT
  train_switch.py      Train or evaluate the RL switch
  deploy.py            Deploy ACT alone or expert + ACT
  simulator.py        Run the simulator server
  shared/              Models, controllers, cameras, recording, and transport
  third_party/         Panda Gym and Inspect Robots dependencies
  requirements.txt
```

## Setup

Run commands from `assignment_submission/` in a Python 3.11 environment.

```bash
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INSPECT_ROBOTS=1.0.1.dev5+g772019598 \
  python -m pip install -r requirements.txt
```

The version variable supplies the local Inspect Robots version when Git metadata is absent. GUI deployment requires a working desktop/OpenGL environment. Each component supports `--help`.

## 1. Collect ACT demonstrations

```bash
python collect_act.py --trials 100 --start-seed 0
```

The scripted demonstrator writes paired side/gripper images and robot actions under `imitation_data/`. Use `--output-dir PATH` to choose another destination. Camera settings match ACT deployment.

## 2. Train ACT

```bash
python train_act.py --cameras side gripper --epochs 50
```

Training discovers demonstrations under `imitation_data/` and saves checkpoints under `act_runs/`. Use repeated `--data-dir PATH` arguments to select existing datasets, and `--output-dir PATH` to choose the checkpoint destination.

## Hyperparameters

ACT, the camera SAC policy, and the switch are trained separately. The figure lines up the settings they share. A dash marks a setting used only by the reinforcement-learning models.

![Training hyperparameters for ACT, SAC, and the switch](figures/hyperparameters.png)

## 3. Train the switch

The following example uses the ACT checkpoint in the parent workspace.

```bash
python train_switch.py \
  --checkpoint ../act_runs/20261128_002238/last.pt \
  --episodes 300 --max-steps 100 --expert-cost 0.05
```

ACT and its vision encoder remain frozen. Double DQN learns to choose one ACT action or a five-action deterministic expert intervention. Rewards are +1 for confirmed placement, -1 for failure at the 100-action horizon, -0.05 per expert chunk, and -0.001 per simulator action. Add `--max-expert-chunks 8` to impose a hard episode budget. The figure above lists the settings used for the reported switches.

Switch checkpoints are saved under `switch_rl_runs/` and embed their frozen ACT weights. To evaluate on fresh seeds, use the following command with your actual run path.

```bash
python train_switch.py --evaluate switch_rl_runs/RUN/best.pt \
  --eval-seed 200000 --eval-trials 100
```

## 4. Deploy trained policies

For ACT alone, run the following command.

```bash
python deploy.py --mode act \
  --checkpoint ../act_runs/20261128_002238/last.pt --trials 10
```

For the learned expert + ACT switch, use the corrected-camera checkpoint.

```bash
python deploy.py --mode expert-act \
  --policy ../switch_rl_runs/20261202_183343_112808/best.pt \
  --seed 5000 --trials 10
```

`--mode switch` is an alias for `--mode expert-act`. Use `--mode act --help` or `--mode expert-act --help` to see mode-specific flags. Both modes accept `--headless`. Both launch their required simulator. ACT-only deployment starts an HTTP simulator server and inference process. Expert + ACT runs the simulator in-process and displays the controller and decision Q-values. Press Q to stop the expert + ACT display.

The expert plans recovery from the current robot/cube state and uses exact cube/goal coordinates and finger contacts. It executes five actions per intervention, ending early if the task succeeds or reaches the horizon. The learned switch may request consecutive expert chunks.

Seed 5012 is one recorded case. ACT alone reaches the 100-step horizon without placing the cube. The switch calls recovery twice, outlined in orange, and places the cube at step 72.

![Seed 5012. Left: ACT fails. Right: the switch places the cube after two recovery chunks.](figures/seed_gifs/seed_5012_act_fail_switch_ok.gif)

### GPT expert

Install the optional agent dependencies into the environment used for deployment, and set `OPENAI_API_KEY` in that shell.

```bash
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INSPECT_ROBOTS=1.0.1.dev5+g772019598 \
  python -m pip install -r requirements-gpt.txt

python deploy.py --mode expert-act --expert gpt \
  --policy ../switch_rl_runs/20261202_183343_112808/best.pt \
  --gpt-model openai/gpt-6.2-sol --gpt-max-calls 30 \
  --seed 5000 --trials 3
```

`--expert deterministic` is the default. With `--expert gpt`, the learned switch selects interventions and GPT supplies five explicit commands from the current side/gripper images and robot state. The environment stays in the same episode and pauses during inference. GPT receives robot pose and gripper state; exact cube/goal coordinates are reserved for the deterministic expert. Conversation history persists across interventions within an episode and resets for each new seed.

The selected switch checkpoint was trained with deterministic recovery. Its GPT performance needs separate evaluation. API usage occurs only when the switch requests GPT. `--gpt-max-calls` limits agent calls per episode, including corrections of invalid plans. `--gpt-timeout` defaults to 60 seconds per request. When the budget is exhausted or GPT returns a terminal response, ACT controls the remainder of the episode. Simulator placement checks determine success. API errors stop deployment and are recorded in the logs.

### Manual Space-triggered GPT recovery

Add `--manual-switch` to choose intervention times yourself.

```bash
python deploy.py --mode expert-act --manual-switch --expert gpt \
  --policy ../switch_rl_runs/20261202_183343_112808/best.pt \
  --gpt-model openai/gpt-6.2-sol --gpt-max-calls 30 \
  --seed 5000 --trials 3
```

ACT runs until you press Space in the simulator or camera window. GPT receives the current state, produces five actions, and ACT resumes after their execution. Additional Space presses queue chunks. The policy checkpoint supplies the frozen ACT weights and environment settings. Intervention decisions come from your key presses. GPT budgets and task termination can prevent or shorten an intervention. The simulator pauses while GPT plans. This mode requires GUI windows, and decision logs mark the switch mode as `manual`. Use `--expert deterministic` to compare manual recovery with the local controller.

Decision logs include GPT commands, planning latency, and call counts. Episode summaries include returned token usage and total GPT planning time. The expert-chunk reward penalty stays at the checkpoint's training value. It does not represent measured API cost. The bundled agent uses the OpenAI Responses API; select a model available to your account.

The older checkpoint `../switch_rl_runs/20261202_175019_362548/best.pt` also loads, but produces a warning because its training used a mismatched camera. Deployment now uses the corrected ACT collection camera.

## 5. Simulator

For standalone simulator use, run the following command.

```bash
python simulator.py --no-auto-reset
```

The server defaults to port 8766. Add `--headless` for offscreen rendering or `--port 8767` for another port. ACT-only deployment manages its own server, so use a free port for that command.

## Shared utilities and submission scope

`shared/act_training.py` defines the ACT architecture. `shared/act_runtime.py` handles camera preprocessing and temporal action averaging. `shared/recovery.py` provides the deterministic expert. `shared/switch_training.py` contains the switch network and environment. Camera, simulator, recording, and HTTP utilities are kept alongside these implementations.

This directory contains source and dependency packages. Data, trained weights, and logs are supplied separately. The `../` paths above refer to the existing parent workspace. Substitute your own paths when distributing this directory independently. Switch training uses the deterministic expert; deployment supports both deterministic and GPT recovery.

`SUBMISSION_FILES.txt` lists source files included in the submission bundle.
