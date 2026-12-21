# Dobot CRtrainer

[中文](README.zh.md) | [English](README.md)

![OS Ubuntu](https://img.shields.io/badge/OS-Ubuntu-E95420?logo=ubuntu&logoColor=white)
![Python 3.11 / 3.12](https://img.shields.io/badge/Python-3.11%20%2F%203.12-3776AB?logo=python&logoColor=white)
![RealSense D405](https://img.shields.io/badge/RealSense-D405-0068B5?logo=intel&logoColor=white)
![VR Quest 3](https://img.shields.io/badge/VR-Quest%203-1666C5?logo=meta&logoColor=white)
![Policy Pi0.5](https://img.shields.io/badge/Policy-Pi0.5-6953B8)

Dobot CRtrainer supports hardware initialization, dual-camera vision, leader-arm or Quest 3 teleoperation, data collection, LeRobot conversion, Pi0.5 training and deployment on a real Dobot CR5A.

The standard setup uses one Dynamixel leader, a CR5A, a PGE-50-26 gripper and two Intel RealSense D405 cameras. Training and inference target one NVIDIA RTX 4090. The policy produces seven absolute action values.

```text
[TCP x, TCP y, TCP z, TCP Rx, TCP Ry, TCP Rz, gripper]
```

TCP positions are in millimeters and angles in degrees. The gripper range is `[0, 1]`, with `0` closed and `1` open.

> [!WARNING]
> This project can send continuous motion commands to a physical CR5A. **Run read-only checks and a dry run first** on first use and after calibration, model or camera changes. Keep the emergency stop within reach. Never run teleoperation, recording and inference processes concurrently.

## 1. Project layout

```text
Dobot_CRtrainer/
├── config/                         # Arm, camera, gripper, network and safety settings
├── datasets/                       # Raw and converted datasets excluded from Git by default
├── Data_Collections/
│   ├── master_teleop/              # Single-leader recording workflow
│   └── vr_teleop/                  # Quest 3 VR and shared collection modules
├── Dobot_Init/                     # Arm state and initial pose recovery
├── Dobot_Train/                    # Diagnostics and common training entry point
├── lerobot-main/                   # Bundled LeRobot
├── outputs/                        # Checkpoints, metrics and inference videos
├── quest_unity_app/                # Quest 3 Unity project and APK
├── scripts/                        # Conversion, Dobot API and inference
├── tests/                          # Unit tests and manual dual D405 preview
├── install_dobot_vr_teleop.sh      # Recording environment installer
├── install_dobot_lerobot.sh        # Training and inference installer
└── requirements.txt                # RTX 4090 training and inference dependencies
```

Run all commands from the project root.

```bash
cd /path/to/Dobot_CRtrainer
```

## 2. Hardware and system requirements

### 2.1 Hardware

| Device | Integration |
| --- | --- |
| Dobot CR5A | Controller TCP interface at `192.168.5.1` by default |
| Leader | Dynamixel/X-trainer serial protocol at 2 Mbps by default |
| Gripper | DH-Robotics PGE-50-26 via Dobot tool RS485 |
| Overhead | Intel RealSense D405 bound by serial as `top` |
| Wrist | Intel RealSense D405 bound by serial as `wrist` |
| VR | Optional Meta Quest 3 |
| GPU | One NVIDIA RTX 4090, CUDA device 0 by default |

Both cameras capture `640 x 480 @ 30 FPS` RGB by default. Use reliable USB 3.x ports. For dropped frames or startup timeouts check bandwidth, power and cables.

### 2.2 Software

- Ubuntu Linux control host.
- Miniforge or Conda.
- NVIDIA driver recognizing the RTX 4090.
- Host and CR5A controller on the same subnet.
- Quest 3 and host mutually reachable on the LAN when using VR.

Use two isolated environments.

| Environment | Python | Purpose |
| --- | --- | --- |
| `dobot-vr-teleop` | 3.11.15 | Initialization, leader or VR control and dual-camera recording |
| `dobot-lerobot` | 3.12.13 | LeRobot conversion, diagnostics, GPU training and inference |

## 3. Installation

```bash
# Recording and teleoperation
bash install_dobot_vr_teleop.sh

# LeRobot, CUDA training and inference
bash install_dobot_lerobot.sh
```

Scripts create or repair environments without deleting existing ones. Training uses `requirements.txt` to install CUDA PyTorch and installs bundled `lerobot-main` in editable mode.

Verify the GPU.

```bash
conda activate dobot-lerobot
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 4. Hardware setup

### 4.1 CR5A network

Edit `config/network.yaml`.

```yaml
robot_network:
  ip: "192.168.5.1"
  dashboard_port: 29999
  move_port: 29999
  feedback_port: 30004
```

The direct host interface assumes `192.168.5.1/24`. Update this configuration or override temporarily with `--robot-ip`.

### 4.2 Dual D405 cameras

List cameras.

```bash
conda activate dobot-vr-teleop
python tests/test_dual_d405_preview.py --list
```

Enter serials in `config/camera.yaml`.

```yaml
camera:
  name: "top"
  driver: "realsense"
  serial: "<TOP_D405_SERIAL>"
  width: 640
  height: 480
  fps: 30

cameras:
  wrist:
    name: "wrist"
    driver: "realsense"
    serial: "<WRIST_D405_SERIAL>"
    width: 640
    height: 480
    fps: 30
```

Open separate previews.

```bash
python tests/test_dual_d405_preview.py
```

With more than two D405s, specify the devices.

```bash
python tests/test_dual_d405_preview.py \
  --serial <TOP_D405_SERIAL> <WRIST_D405_SERIAL>
```

Exit with `q`, `Esc` or `Ctrl+C`.

### 4.3 Gripper

Configure RS485 registers, speed, force and positions in `config/gripper.yaml`. Default Dobot tool port is `60000`. Position range follows.

```text
0      Fully closed
1000   Fully open
```

Verify tool power, baud rate, slave ID and registers against the hardware before first use.

### 4.4 Leader

Base settings are in `Data_Collections/master_teleop/config/master_hand.yaml`. Discovery saves port, handedness and calibration to the following location.

```text
Data_Collections/master_teleop/config/master_runtime.yaml
```

Linux users need serial access.

```bash
sudo usermod -aG dialout "$USER"
```

Log out of the desktop or SSH and back in. Run `groups` and check for `dialout`.

### 4.5 Optional Quest 3

Install `quest_unity_app/Builds/DobotVrTeleop.apk` on Quest 3. Host settings are in `config/host_network.yaml`.

```yaml
host_network:
  listen_ip: "0.0.0.0"
  listen_port: 5005
  discovery_enabled: true
  discovery_port: 5006
```

`local_ip` is a fallback for failed discovery. Update it to the new host's Quest LAN address after migration.

## 5. Task names

Collection, conversion, training and inference keep independent task names to simplify separation. All default to `cosmetics_quality`. Keep these settings synchronized manually.

| Module | File | Setting |
| --- | --- | --- |
| Leader recording | `Data_Collections/master_teleop/collection/launch_nodes.py` | `DATASET_TASK_NAME = "cosmetics_quality"` |
| Conversion | `scripts/convert_to_lerobot.py` | `TASK_NAME = "cosmetics_quality"` |
| Training | `Dobot_Train/train.py` | `TRAIN_TASK_NAME = "cosmetics_quality"` |
| Inference | `scripts/Dobot_inference.py` | `INFERENCE_TASK_NAME = "cosmetics_quality"` |

Prefer lowercase letters, digits and underscores. Task names determine these paths.

| Stage | Generated or read path |
| --- | --- |
| Raw data | `datasets/<task>/episodes/` |
| LeRobot dataset | `datasets/<task>/<task>_lerobot/` |
| LeRobot repo ID | `local/dobot_cr5a_<task>` |
| Training output | `outputs/train/<task>/` |
| Step 30000 model | `outputs/train/<task>/checkpoints/030000/pretrained_model/` |
| Pi0.5 inference | Automatically reads the step 30000 model above |

Task names and prompts have different roles.

- Names select folders, repository IDs and checkpoints.
- `TASK_PROMPT` is the English description stored in training samples and passed to language-conditioned policies.
- Pi0 and Pi0.5 training and inference prompts must agree in meaning.

## 6. Initialize the arm

```bash
conda activate dobot-vr-teleop

# Inspect state
python Dobot_Init/robot_state_control.py status

# Resolve physical causes before clearing alarms and enabling
python Dobot_Init/robot_state_control.py clear-error --confirm
python Dobot_Init/robot_state_control.py enable --confirm

# Read-only initial pose check
python Dobot_Init/restore_initial_pose.py --dry-run

# Restore the absolute initial joint pose using MovJ
python Dobot_Init/restore_initial_pose.py
```

Default initial joints

```text
[90, 0, 90, 0, -90, -90] deg
```

Recovery also initializes the gripper by default. Append `--no-gripper` for arm-only testing.

## 7. Leader-arm recording

The standard workflow controls the CR5A through joint-space `ServoJ` and uses task names through training and inference.

### 7.1 Discover the leader port

```bash
conda activate dobot-vr-teleop
python Data_Collections/master_teleop/collection/1_find_port.py
```

### 7.2 Set and lock the initial pose

```bash
python Data_Collections/master_teleop/collection/3_just_buttonA.py
```

1. The leader starts locked.
2. Tap A to unlock.
3. Move to the configured pose and open the leader gripper fully.
4. Tap A again to lock.
5. Exit with `Ctrl+C`. Torque remains active so the next step reads the same pose.

### 7.3 Check or recalibrate offsets

Read-only check

```bash
python Data_Collections/master_teleop/collection/2_get_offset.py
```

Recalibrate only after leader replacement, motor repair or confirmed offset loss.

```bash
python Data_Collections/master_teleop/collection/2_get_offset.py \
  --calibrate --confirm
```

### 7.4 CR5A, gripper and camera preflight

Hardware initialization

```bash
python Data_Collections/master_teleop/collection/launch_nodes.py 
```

The procedure checks leader and CR5A, enables the arm, returns via a raised waypoint with speed-limited joint motion and tests gripper opening and closing. Append `--no-gripper` to skip the gripper test.

### 7.5 Hardware recording

```bash
python Data_Collections/master_teleop/collection/run_control.py
```

The bare command connects and enables the physical CR5A, sets speed to 100%, enables the gripper, starts `top` and `wrist` D405 cameras with previews and enables episode recording.

Common overrides

```bash
# Capture without preview
python Data_Collections/master_teleop/collection/run_control.py --no-camera-preview

# Temporarily disable cameras
python Data_Collections/master_teleop/collection/run_control.py --no-camera

# Temporarily disable recording
python Data_Collections/master_teleop/collection/run_control.py --no-record-data
```

| Control | Action |
| --- | --- |
| Tap A | Lock or unlock the leader |
| Hold and release A | Start or stop Servo. Dynamic alignment runs before first activation |
| Tap B | Start or stop an episode |
| `Ctrl+C` | Stop recording and disconnect |

When starting Servo, all six leader joint targets freeze while the CR5A aligns at about `11.5 deg/s`. Motion requires an enabled arm, no alarms or collisions and safe current pose, target and joints.

### 7.6 Raw data layout

```text
datasets/<task>/episodes/episode_<timestamp>/
├── metadata.json
├── frames.jsonl
├── data.npz
└── images/
    ├── top/rgb/*.jpg
    └── wrist/rgb/*.jpg
```

In `metadata.json` only completed episodes with `valid=true` convert by default.

## 8. Optional Quest 3 recording

Never run VR and physical leader control together.

```bash
conda activate dobot-vr-teleop

# Use a simulated robot for communication, button and camera checks without connecting the CR5A
python Data_Collections/vr_teleop/collection/start_vr_teleop.py \
  --robot-mode mock --dry-run --no-enable-robot

# Hardware VR control and recording
python Data_Collections/vr_teleop/collection/start_vr_teleop.py
```

| Quest input | Action |
| --- | --- |
| A | Calibrate controller-to-arm mapping |
| Grip | Allow following while held |
| B | Start or stop recording |

VR defaults come from `Data_Collections/vr_teleop/collection/vr_teleop.py` under `DEFAULT_TASK`. Override with `--task`. For standard training, ensure VR writes to the same task directory as `DATASET_TASK_NAME`.

## 9. Check raw data

```bash
conda activate dobot-lerobot
python Dobot_Train/inspect_dataset.py
```

The script reads the collection task name and checks episode count, `metadata.json`, `frames.jsonl` and `data.npz`. Resolve invalid episodes, missing frames and corruption before training.

## 10. Convert to LeRobot

Edit the top of `scripts/convert_to_lerobot.py`. Task, output and repository ID are derived automatically. Usually only the prompt needs checking.

```python
DATASET_DIR = "datasets"
TASK_NAME = "cosmetics_quality"
OUTPUT_DIR = f"datasets/{TASK_NAME}/{TASK_NAME}_lerobot"
REPO_ID = f"local/dobot_cr5a_{TASK_NAME}"
ENABLE_COSMETICS_STAGE_LABELS = True
OVERWRITE_EXISTING = True
```

Validate the plan first, then convert.

```bash
conda activate dobot-lerobot
python scripts/convert_to_lerobot.py
```

Default conversion rules

- 30 FPS at `640 x 480`.
- Output `observation.images.top` and `observation.images.wrist`.
- Exclude VR controller inputs unavailable in autonomous operation.
- Use only episodes with `valid=true`.
- Check camera skew, image age, duplicate frames, action feedback and robot safety.
- Stop if quality checks fail. Use `--no-quality-gate` for diagnosis only.

Core features

```text
observation.state        = 6-D actual TCP + 1-D actual gripper
action                   = 6-D target TCP + 1-D target gripper
observation.images.top   = overhead D405 RGB
observation.images.wrist = wrist D405 RGB
task                     = natural language prompt
```

Output layout

```text
datasets/<task>/<task>_lerobot/
├── data/
├── images/ or videos/
├── meta/
└── conversion_report.json
```

Images are the default. Use `--use-videos` for video. `OVERWRITE_EXISTING=True` deletes and rebuilds existing output. Use `--no-overwrite` to protect results for one run.

### 10.1 Stage prompts

`cosmetics_quality` defaults to `ENABLE_COSMETICS_STAGE_LABELS=True`. Debounced gripper events segment five prompts covering right tray to scale, pickup from scale on green or yellow, green to lower-left tray and yellow to upper-left tray. Final placement clusters distinguish green and yellow trajectories. The five English prompts at the top must match inference exactly.

After conversion check `conversion_report.json`, `meta/segment_label_stats.json`, `meta/train_eval_split.json` and `meta/segment_label_audits/`. For one prompt set `False` or use `--no-cosmetics-stage-labels`.

## 11. Pretraining diagnostics

```bash
conda activate dobot-lerobot
python Dobot_Train/diagnose_training_data.py
```

Check TCP Euler angle branches, gripper observations and actions, camera sync, duplicates, sampling error, feedback coverage, execution rate and safety. Train only after this result.

```text
Result: PASS
```

Use `--no-strict` only for analysis. Resolve quality issues before training.

## 12. Local RTX 4090 training

Run `Dobot_Train/train.py` directly with settings in `USER SETTINGS` near the top. No `accelerate launch` is required.

Current Pi0.5 settings

| Parameter | Default | Purpose |
| --- | --- | --- |
| `TRAIN_TASK_NAME` | `cosmetics_quality` | Independent training data and output task name |
| `SELECTED_POLICY` | `pi05` | Pi0.5 policy |
| `DEVICE` | `cuda` | CUDA training |
| `CUDA_VISIBLE_DEVICES` | `0` | Single GPU 0 |
| `STEPS` | `30000` | Optimizer steps |
| `BATCH_SIZE` | `1` | Conservative batch for a 24 GB RTX 4090 |
| `NUM_WORKERS` | `4` | DataLoader workers |
| `PREFETCH_FACTOR` | `2` | Prefetched batches per worker |
| `LOG_FREQUENCY` | `200` | Log every 200 steps |
| `SAVE_FREQUENCY` | `5000` | Save every 5000 steps |
| `DATASET_USE_IMAGENET_STATS` | `False` | Use dataset statistics |
| `PI05_DTYPE` | `bfloat16` | Reduced precision for 4090 |
| `PI05_CHUNK_SIZE` | `50` | Predict 50 actions at once |
| `PI05_N_ACTION_STEPS` | `50` | Maximum consecutive actions without RTC |
| `PI05_USE_RELATIVE_ACTIONS` | `False` | Absolute TCP actions |
| `PI05_GRADIENT_CHECKPOINTING` | `True` | Reduce VRAM usage |
| `PI05_TRAIN_EXPERT_ONLY` | `True` | Freeze VLM and fine-tune action expert and projection layers |
| `PI05_COMPILE_MODEL` | `False` | Simplify first startup and troubleshooting |

Base model and connectivity

```python
PI05_PRETRAINED_PATH = "lerobot/pi05_base"
HUGGINGFACE_OFFLINE = False
```

The first run downloads the base model and tokenizer. Afterwards set `HUGGINGFACE_OFFLINE` to `True` or point `PI05_PRETRAINED_PATH` to a complete local model.

```bash
conda activate dobot-lerobot

# List available policies
python Dobot_Train/train.py --list-policies

# Verify dataset, policy settings and generated command
python Dobot_Train/train.py --dry-run

# Start training
python Dobot_Train/train.py
```

Training requires both camera features, prompts, passing conversion checks and working CUDA. Before reusing a task name, back up or clear old `outputs/train/<task>`.

checkpoint：

```text
outputs/train/<task>/checkpoints/005000/pretrained_model/
outputs/train/<task>/checkpoints/010000/pretrained_model/
...
outputs/train/<task>/checkpoints/030000/pretrained_model/
```

Metrics

```text
outputs/Loss/<task>/
├── training.log
├── run_config.json
├── metrics.csv
├── metrics.json
└── *.png
```

## 13. Inference

Use `scripts/Dobot_inference.py`. Pi0.5 automatically reads the following checkpoint.

```text
outputs/train/<INFERENCE_TASK_NAME>/checkpoints/030000/pretrained_model
```

Standard tasks require no copying or renaming.

### 13.1 Task mode

Single-prompt task

```python
SELECTED_MODEL = "PI0.5"
INFERENCE_TASK_NAME = "cosmetics_quality"
TASK_MODE = "fixed"
TASK_PROMPT = "English prompt matching the training data"
```

For cosmetic weighing and sorting use the following settings.

```python
TASK_MODE = "segmented_cosmetics"
```

This mode combines five stage prompts, dual-camera indicator detection and a state machine. Enable only with identical training prompts and retain `RTC_ENABLED=True`.

### 13.2 Disable hardware motion for the first run

Hardware execution is enabled by default. Before loading a new checkpoint set the following.

```python
EXECUTE = False
ENABLE_ROBOT = False
EXECUTE_GRIPPER = False
SHOW_CAMERA = True
RECORD_VIDEO = True
```

```bash
conda activate dobot-lerobot
python scripts/Dobot_inference.py
```

Simulated state prevents motion commands while loading the model and both cameras. Check the checkpoint, seven action values, camera mapping, prompts, RTC queue, previews and recordings. Videos default to `outputs/inference_videos/`.

### 13.3 Hardware inference

Only after offline checks and confirmation of workspace and initial pose, set the following.

```python
EXECUTE = True
ENABLE_ROBOT = True
EXECUTE_GRIPPER = True
```

```bash
python scripts/Dobot_inference.py
```

The program loads the model, starts cameras, connects the CR5A, initializes the gripper and, if enabled, uses `MovJ` to reach `INFERENCE_START_JOINTS_DEG`. A background RTC thread predicts chunks while the main thread runs ServoP at `config/robot.yaml`.

| Setting | Current | Purpose |
| --- | --- | --- |
| `STEPS` | `15000` | Step limit outside continuous mode |
| `CONTINUOUS_TASKS` | `True` | Reset after each container and continue |
| `CUDA_VISIBLE_DEVICES` | `0` | Single GPU 0 |
| `INFERENCE_DEVICE` | `cuda` | Load and run the model on CUDA |
| `SPEED_FACTOR_PERCENT` | `80` | Global hardware speed percentage |
| `MOVE_TO_INFERENCE_START` | `True` | Move to the representative training start pose |
| `RTC_ENABLED` | `True` | Real-time action chunk queue |
| `SHOW_CAMERA` | `True` | Combined camera preview |
| `RECORD_VIDEO` | `True` | Record inference video |

`config/safety.yaml` constrains workspace, displacement per step and speed. Checks also cover orientation, alarms, collisions, feedback timeout, enable state, gripper hysteresis and RTC queue timeout.

## 14. Safe stop

For abnormal motion use the physical emergency stop first. For normal shutdown press `Ctrl+C`. If needed, send the following from another terminal.

```bash
conda activate dobot-vr-teleop
python Dobot_Init/robot_state_control.py stop --confirm
```

Resolve physical causes before clearing alarms and restoring the initial pose. Never run `clear-error` while a collision, emergency stop or alarm remains unexplained.

## 15. Troubleshooting

### Two D405s not found

Run `python tests/test_dual_d405_preview.py --list` and match both serials against `config/camera.yaml`. Check USB 3.x ports, cables and power. With extra cameras select using `--serial`.

### No preview over SSH

In `config/host_network.yaml` check `preview_target`, `host_desktop_display` and `host_xauthority`. Use `--no-camera-preview` for headless collection. For inference set `PREVIEW_MODE` to `off` and keep video recording if desired.

### Leader serial permission denied

```bash
groups
ls -l /dev/serial/by-id/
```

Check membership in `dialout` and reconnect USB.

### Conversion blocked

Do not train directly with `--no-quality-gate`. Read the violation and run `python Dobot_Train/diagnose_training_data.py`. Check camera sync, duplicate frames, missing feedback, collisions, alarms and excessive action-to-state TCP differences.

### Pi0.5 download fails

Online, retain `HUGGINGFACE_OFFLINE=False` and `PI05_PRETRAINED_PATH="lerobot/pi05_base"`. Offline, first download all model and tokenizer files, then set the local path and `HUGGINGFACE_OFFLINE=True`.

### CUDA unavailable or out of memory

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Default `BATCH_SIZE=1` targets a 24 GB RTX 4090 conservatively. Keep `PI05_GRADIENT_CHECKPOINTING=True` and `PI05_TRAIN_EXPERT_ONLY=True`, close competing GPU applications and run training and inference separately.

## 16. Data and Git

Root `.gitignore` excludes datasets, checkpoints, metrics, logs, inference videos, Hugging Face/W&B/Python caches, weights and generated Unity directories. Share data, models and videos via dedicated storage, model repositories or GitHub Releases.

Consider replacing camera serials, leader USB IDs and LAN addresses with examples before public commits.

## 17. License

See `LICENSE` in the root. Bundled LeRobot retains its own `lerobot-main/LICENSE`.
