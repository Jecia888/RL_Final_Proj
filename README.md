# Panda object manipulation

Train a Franka Panda arm to pick up a cube and set it down on a table-level target. Training, evaluation, and `scripts/panda_sim_server.py` share that task: the goal is flattened onto the table, the target marker is pale blue, and a light closing command holds the gripper after contact. An episode succeeds after the cube stays on the goal, low, with the gripper open for 5 steps. The 50-step limit still ends a missed attempt.

The agent reads the state dict (`observation`, `achieved_goal`, `desired_goal`). The only camera is the fixed side view: target `[-0.25, 0, 0.26]`, distance `0.65`, yaw `0`, pitch `0`, 480×320, 60° field of view. Training uses SAC with hindsight experience replay.

The virtual environment in `.venv` uses Python 3.12. PyBullet has no Windows wheel on PyPI, so the install compiles it with the local Visual Studio 2022 toolchain.

## Train

```powershell
.\.venv\Scripts\python.exe train.py
```

That runs SAC + HER on `PandaPickAndPlace-v3` for 1,000,000 steps. On CPU that is a few hours. Logs go to `logs/`, and the saved policy goes to `models/sac_her_PandaPickAndPlace-v3_sparse.zip`.

```powershell
.\.venv\Scripts\python.exe -m tensorboard --logdir logs/tb
```

`rollout/success_rate` is the fraction of recent episodes with a confirmed placement. It stays near zero for a long time, then rises.

## Evaluate

```powershell
.\.venv\Scripts\python.exe evaluate.py --episodes 20
.\.venv\Scripts\python.exe evaluate.py --render
```

`--render` opens the PyBullet window on the same side-camera pose. Training itself stays headless.

## Simulator

```powershell
.\.venv\Scripts\python.exe scripts\panda_sim_server.py --headless
```

The server publishes that same side camera and applies the same task wrapper.
