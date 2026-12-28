# wawtech_workshop

Workshop materials for **From Teleop to Policy**: record teleoperation demos on a Seeed reBot B601 arm (DM motors) with a reBot Arm 102 leader and a wrist UVC camera (an Orbbec Gemini 305 front camera is optional), curate episodes in a Foxglove dataset, convert them to a LeRobot v3 dataset, and train ACT.

**What has run on hardware:** the 67 butter episodes were recorded on the reBot B601 with the reBot Arm 102 leader and the wrist camera, and the ACT policy trained on them picks up the butter with plain `lerobot-rollout` (see [Run a policy on the arm](#run-a-policy-on-the-arm)). **Not verified on hardware:** recording with the protobuf camera video, which came after those episodes, and the optional Orbbec front camera. The tests run offline, with a fake follower, leader, Orbbec backend and Foxglove client, and with recorded and synthetic MCAP files.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
```

Shell shortcuts, each with `DRY_RUN=1` to print the command without running it. Read the script header before the first run:

| Script | What it does |
|---|---|
| `scripts/record.sh` | Records teleop episodes into `data/episodes` (the training data) |
| `scripts/rollout.sh` | Runs a trained policy on the arm with plain `lerobot-rollout` (the command that works) |
| `scripts/train_act.sh` | Builds the LeRobot dataset from a Foxglove dataset version and trains ACT, on the training PC |

**Secrets.** Two files hold tokens, and both are gitignored: `.env` (`FOXGLOVE_API_TOKEN`, a Foxglove API key) and `foxlet.env` (the Foxlet device token). Copy `.env.example` or `foxlet.env.example` and fill in the value. Do not type a token into a command line or paste it into a doc, a PR or a chat, where it ends up in shell history or logs. Load `.env` into the current shell with `set -a; . ./.env; set +a`. If a token leaks, revoke it in Foxglove (Settings, API keys or device tokens) and make a new one.

`uv sync` installs this package and the `lerobot_camera_orbbec` workspace member. `pyorbbecsdk2==2.1.3` pins an older PyAV; this project overrides that pin to `av>=15,<16`, which LeRobot 0.7's dataset writer requires. The Orbbec SDK itself does not import PyAV.

## Record episodes

`record-episode` drives the follower from the leader and writes one MCAP per episode with the Foxglove SDK. It takes the same `--robot.*` and `--teleop.*` flags as `lerobot-record`:

```bash
uv run record-episode \
  --robot.type=rebot_b601_follower --robot.port=/dev/ttyACM0 --robot.id=follower \
  --teleop.type=rebot_102_leader --teleop.port=/dev/ttyUSB0 --teleop.id=leader \
  --task="Pick up the butter and put it on the plate" \
  --num_episodes=10 --episode_time_s=45 --reset_time_s=10 \
  --output_dir=data/episodes
```

The ports above are Linux examples. On the Mac the follower is `/dev/tty.usbmodem…` and the leader `/dev/tty.usbserial…` (find them with `uv run lerobot-find-port`). `bash scripts/record.sh` runs the exact recording command used for the butter episodes, with this machine's ports as defaults.

The leader, `rebot_102_leader`, is the reBot Arm 102 (Seeed's StarArm102): seven FashionStar UART servos read through `motorbridge-smart-servo`, which `lerobot[rebot]` installs. Its joint names and ranges match the B601 follower key for key. On its first connect it asks you to put the arm in its zero pose with the gripper closed, then saves that calibration under `--teleop.id`.

Cameras come from `--cameras` unless `--robot.cameras` is given:

- `wrist` (default): a UVC camera through OpenCV. Pick it with `--wrist_camera=0` (an index) or `--wrist_camera=/dev/video0`.
- `front`: the Orbbec, through the `orbbec` plugin in `packages/`. Record both with `--cameras=wrist,front`; `--front_camera=<serial>` picks one Orbbec if several are attached.

Both run at `--fps` and `--camera_width` x `--camera_height` (default 640x480). The camera names become the image topics and dataset features (`observation.images.wrist`), so switching to `wrist,front` later starts a dataset with a different shape: record the episodes for one training run with the same set. `--robot.cameras` overrides the presets entirely, as in `lerobot-record`.

While it runs: `n` (or Right) ends the episode as a success, `f` as a failure, `r` (or Left) throws it away and records it again, `q` (or Esc) stops. An episode that runs out of time is saved with `--timeout_outcome` (default `success`). Between episodes the arm stays in teleop for `--reset_time_s` without recording; `n` skips the rest of the reset.

While recording, the same data streams live to Foxglove: open `ws://127.0.0.1:8765` in the app to watch the arm and cameras, including between episodes, which is the teleop view. Use `--stream_port` if 8765 is taken (the recorder stops before connecting the arms if it is), `--stream_host=0.0.0.0` to watch from another machine on the network (not with `--control=foxglove` or `both`), and `--stream=false` to record files only.

### Start and finish from Foxglove

With `--control=foxglove` (or `both`, which keeps the keys too) the recorder waits in teleop, not recording, before every episode, and the Foxglove app starts and ends it:

```bash
uv run record-episode ... --control=foxglove --episode_time_s=0 --reset_time_s=0
```

Connect to `ws://127.0.0.1:8765`, then import `docs/foxglove-layout.json` (Layouts menu, Import from file). It has a state light (READY, RECORDING, RESET), the `/recorder/status` message, camera images, state-vs-action plots and buttons that call these services:

| Service | Request | Effect |
|---|---|---|
| `/recorder/start` | `{"task": "..."}` (task optional, and sticks for later episodes) | Begin the next episode. Only while ready. |
| `/recorder/finish` | `{"outcome": "success" \| "failure"}` | Save the episode. |
| `/recorder/discard` | `{}` | Throw it away and go back to ready. |
| `/recorder/quit` | `{}` | Stop the session. A running episode is saved as a success. |

A call that does not fit the state (finish while ready) is refused with `{"ok": false, "error": ...}` and changes nothing. The services only start and stop recording; they never move the arm. They have no authentication, so the recorder refuses them unless `--stream_host` is a loopback address. `--episode_time_s=0` makes an episode last until you press Success or Failure; otherwise it ends at the time limit with `--timeout_outcome`. `/recorder/status` is not written to the episode files. Regenerate the layout with `uv run python scripts/make_layout.py`.

### See the arm move in Foxglove

The recorder logs the follower's joint angles on `/joint_states` (`foxglove.JointStates`, radians, under the URDF's joint names `joint1` to `joint6`) and a fixed `world` to `base_link` frame on `/tf`, every tick. It also serves the arm model from `assets/urdf/` to the app, so there is nothing to download. The layout's **Arm** panel is a 3D panel whose URDF layer is in "Joint states" control mode, reading `/joint_states` from the recorder. The layer reads the URDF from disk (File path mode, desktop app only), so `docs/foxglove-layout.json` holds the absolute path of this checkout: regenerate it with `uv run python scripts/make_layout.py` after moving the repo or on another machine. `--urdf-source=url` makes it fetch the URDF from the running recorder instead (URL `package://rebot-devarm_description_fixend/urdf/reBot-DevArm_fixend.urdf`). To add the arm to your own layout: add a URDF layer in a 3D panel, set the source, Control mode to "Joint states" and the topic to `/joint_states`.

The leader's action goes on `/action/joint_states` the same way, and the layout draws it as a second, 35% opaque blue **ghost** arm over the follower: where the leader is, against where the follower has got to. Toggle or restyle it from the layer's settings in the 3D panel. The gripper has no joint in the model, so it is not drawn. The topics are also written into every episode file, so a replayed or uploaded episode shows the arm too. The model is Seeed Studio's [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) description (CERN-OHL-W 2.0), about 24 MB of meshes; see `assets/urdf/README.md`.

Each tick logs the follower's joint positions on `/observation/state`, the leader's action on `/action/state` (before the follower's `max_relative_target` clipping, as `lerobot-record` does), and every RGB camera on `/observation/images/<name>` as H.264. Files are named `episode_NNNN_<session>.mcap`; the index continues from the files already in `--output_dir`. Each file carries the `episode` metadata record the converter checks and a `recording` record with the outcome. Depth streams are not recorded.

`--fps` (default 30) must match `build-dataset --fps`. At 640x480, each camera adds about 1.5 MB/s.

## Run a policy on the arm

This command works on the arm with the `act_v2` policy at checkpoint `050000`. It is plain `lerobot-rollout`, so it records nothing: the run is only streamed live to Foxglove (`ws://127.0.0.1:8765`).

```bash
uv run lerobot-rollout --strategy.type=base \
    --robot.type=rebot_b601_follower --robot.port=/dev/tty.usbmodem00000000050C1 \
    --robot.id=follower --robot.can_adapter=damiao \
    --robot.cameras='{wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}' \
    --policy.path=outputs/train/act_v2/checkpoints/050000/pretrained_model \
    --task="pass the butter" --duration=60 \
    --display_data=true --display_mode=foxglove
```

It sets no `--robot.control_mode`, `--robot.pos_vel_velocity` or `--robot.max_relative_target`, so the robot runs in its default mode with no speed or per-command limit of its own. The arm has no hardware e-stop: keep a hand on the switched 24 V power strip. Find the port with `ls /dev/tty.usbmodem*`.

## Record a policy rollout

`lerobot-rollout` runs a trained policy on the arm but has no MCAP output. `rollout-episode` is `lerobot-rollout` with one more strategy, `--strategy.type=mcap`, that writes each run to an MCAP file and streams it live to Foxglove. All other flags are `lerobot-rollout`'s:

```bash
uv run rollout-episode --strategy.type=mcap \
  --robot.type=rebot_b601_follower --robot.port=/dev/tty.usbmodem00000000050C1 \
  --robot.id=follower --robot.can_adapter=damiao \
  --robot.cameras='{wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}' \
  --policy.path=outputs/train/act_v2/checkpoints/050000/pretrained_model \
  --task="pass the butter" --duration=60
```

These are the robot flags of the working command above, with `--strategy.type=mcap` in place of `base` and no `--display_data` or `--display_mode`.

**Known issue: not safe to rely on yet.** On the arm, `rollout-episode` recorded correctly (all topics, no dropped frames), but the policy hesitated and could not pick up the butter, which it does with the plain `lerobot-rollout` command above. The cause is not known. Untested suspects: the `pos_vel` control mode (the training data was recorded in the default mode), and extra CPU load from the video encoders and the Foxglove server. Use `bash scripts/rollout.sh` for any run that matters until this is found.

`--task` is required. `--strategy.type=mcap` supports `--interactive=true`; each `/start` segment then becomes its own file. `--display_data` is rejected (the strategy streams to Foxglove itself, see below), and so is any `--dataset.*` flag.

What a rollout file holds is what a teleop episode holds: `/observation/state`, `/action/state`, `/observation/images/<camera>` as H.264, `/joint_states`, `/action/joint_states` and `/tf`, in the same joint order as the policy's action. `/action/state` is the action the policy sent, before the robot's own `max_relative_target` clipping. With `--interpolation_multiplier` above 1 only the tick that carries the policy's own action is logged, so the file stays at `--fps`. The `episode` metadata record is the same, and the `recording` record has `source=policy`, `policy_path`, `policy_type`, `device` and `end_reason` (`completed` when `--duration` ran out, `stopped` when you stopped it with Ctrl-C, SIGTERM or `/stop`, `interrupted` for a raw `KeyboardInterrupt`, `error` when the run raised; a run that fails is still saved, which helps debugging). A run that logged no steps leaves no file.

Files go to `outputs/rollouts` as `rollout_NNNN_<session>.mcap`. The index continues from the `rollout_*` files already there. Change the folder with `--strategy.output_dir`, and the file suffix with `--strategy.session_id`. Rollouts have no `outcome`: they are unlabeled, and you label them in Foxglove. To put one in Foxglove, pass its path (`upload-episodes` only reads `episode_*.mcap` from a folder):

```bash
uv run upload-episodes outputs/rollouts/rollout_0000_<session>.mcap --dry-run
uv run upload-episodes outputs/rollouts/rollout_0000_<session>.mcap
```

Leave out `--dataset-id` unless you want the rollout staged in a training dataset.

The live stream is on by default at `ws://127.0.0.1:8765`: `--strategy.stream_port`, `--strategy.stream_host` and `--strategy.stream=false` work like `--stream_port`, `--stream_host` and `--stream=false` of `record-episode`. Unlike `--display_mode=foxglove`, it serves the arm model and the same topics as the recorder, so the camera, plot and Arm panels of `docs/foxglove-layout.json` work as they are (the recorder's start and finish buttons and its status do nothing here, as there is no `/recorder/*` service). A taken port fails at startup, before the arm connects.

**Keep rollouts out of the training data.** Foxlet uploads every `*.mcap` under the folder it is mounted on, so mount it only on `data/episodes`, and never put rollouts there. `build-dataset --mcap-dir` also reads every `*.mcap` in its folder and keeps files that have no outcome, so never point it at `outputs/rollouts`. The strategy refuses an `--strategy.output_dir` inside `data/` or in a folder that already holds `episode_*.mcap` files.

## Put episodes in a Foxglove dataset

```bash
set -a; . ./.env; set +a   # loads FOXGLOVE_API_TOKEN, see Secrets above
uv run upload-episodes data/episodes --dry-run
uv run upload-episodes data/episodes --dataset-id <dataset id>
```

This uploads each file (the file name is the recording key, so re-uploading is a no-op), waits for the imports, creates one Foxglove episode per recording with `task` and `outcome` episode properties, and stages them in the dataset's editable version. Review them in Foxglove and commit the version there, or pass `--commit`. Without `--dataset-id` it only uploads.

The properties are set only if the org defines them as episode custom properties. Before staging, the uploader lists them and leaves out any that are missing, with a warning, so an org that is not set up yet still works:

- Without `outcome`, only success episodes are uploaded (unless `--outcomes` says otherwise), and `build-dataset --dataset-id` needs `--keep-unlabeled` to read them.
- Without `task`, `build-dataset` needs `--task`.

To set the org up later, run once with `--create-properties`: it creates `task` (string) and `outcome` (enum: `success`, `failure`). `--no-properties` skips properties altogether.

Recording and `build-dataset --mcap-dir` never touch the Foxglove org, so the whole path from teleop to a LeRobot dataset works before the org exists.

### Older recordings: camera video logged as JSON

Foxglove semantic search only indexes `foxglove.CompressedVideo` when it is protobuf. Recordings made before the recorder used the typed `CompressedVideoChannel` hold the camera as JSON messages with base64 `data`, so Foxglove cannot index them. Convert them without re-recording:

```bash
uv run convert-video-protobuf data/episodes data/episodes_pb
```

Each `<name>.mcap` becomes `<name>_pb.mcap` in the new folder, and the originals are never modified. Everything is copied as it was (other channels, metadata, attachments); only the JSON `foxglove.CompressedVideo` channels are rewritten as protobuf, with the same topic, `frame_id`, `format`, frame bytes and timestamps. Each output is checked before it is kept (protobuf encoding, message counts, identical frame payloads, first frames decode) and the command prints one line per file and a total. It uploads nothing: delete the failed recordings in Foxglove, then run `upload-episodes data/episodes_pb`. The `_pb` files have new keys, so they do not clash with the old uploads.

## Auto-upload episodes with Foxlet (optional)

Foxlet (Foxglove's upload agent, formerly the Foxglove Agent) watches a folder and uploads each new recording to your org, so episodes show up in Foxglove without running `upload-episodes`. **Not run in this repo yet:** these steps follow Foxglove's Foxlet docs (Nov 2026), and the Docker daemon was off when this was written. The image tag in step 3 is the latest release number, not a tag the docs name: check it with `docker pull`.

What it does and does not do:

- It uploads files only. It does not set the `task` and `outcome` episode properties or stage dataset versions: `upload-episodes` does that. It uploads failed episodes as well. If you use both, expect each file to be uploaded twice unless you only let one of them touch it (whether the two dedupe is untested).
- It ignores an MCAP that has no end marker yet, so an episode that is still being written is not picked up.
- A recording is identified by its path under the watched folder. The docs do not say whether files already there when it first starts are uploaded.
- One Foxlet per device. Each Foxlet needs its own device and token.

Set it up:

1. **Create a device token** (needs an org admin) at <https://app.foxglove.dev/~/settings/device-tokens>: Create device token, leave Device blank, Create, and copy the token now. A blank Device means the device is created on first start, with the name you give in `DEVICE_NAME`. If your org does not preapprove devices, an admin must Enable it at <https://app.foxglove.dev/~/devices> after the first start.
2. **Make the config.** `cp foxlet.env.example foxlet.env` and paste the token. Do not use quotes in the file. It watches `.mcap` files and imports every match automatically (`WATCH_AUTO_IMPORT_PATTERN=**/*.mcap`).
3. **Start Docker Desktop, then run it**, mounting only the episodes folder:

   ```bash
   mkdir -p data/episodes
   docker run -d --name foxlet --restart unless-stopped \
     --mount type=volume,src=foxglove-agent-index-storage,dst=/index \
     --mount type=bind,src="$PWD/data/episodes",dst=/storage \
     --env-file foxlet.env \
     us-central1-docker.pkg.dev/foxglove-images/images/agent:1.9.0
   ```

   The volume keeps Foxlet's state between restarts. `-d`, `--name` and `--restart` are additions to the docs' command. Foxlet's docs mention no macOS support: the image is a Linux container run under Docker Desktop. If new episodes are not noticed, add `WATCH_USE_NOTIFY=false` to `foxlet.env` so it relies on its periodic scan (every 30 s) instead of file events. This is a suggestion, also untested.
4. **Check it works.** `docker logs -f foxlet` shows its log, and the uploads appear at <https://app.foxglove.dev/~/recordings>. Record an episode and confirm the file shows up there.

Keep rollouts out of Foxlet: mount only `data/episodes`, never a parent folder (see "Record a policy rollout").

Stop it with `docker stop foxlet` and remove it with `docker rm foxlet`. To make it forget what it has uploaded, stop it and delete the `foxglove-agent-index-storage` volume (`docker volume rm foxglove-agent-index-storage`): per the docs it then re-scans every local file and reports it again.

## Build the LeRobot dataset

Convert a directory of episode MCAP files without calling the Foxglove API:

```bash
uv run build-dataset --mcap-dir data/episodes --output outputs/dataset --repo-id local/rebot_b601
```

In this mode, files from `record-episode` whose outcome is not in `--keep-outcomes` (default `success`) are skipped. Files without a recorded outcome are kept.

To read a dataset version instead, set `FOXGLOVE_API_TOKEN` (optional override: `FOXGLOVE_API_URL`) and pass `--dataset-id` and `--version`. Episodes are read with the Foxglove SDK's dataset reader (`foxglove.datasets`, from `foxglove-sdk[torch]`): episodes whose `outcome` property is in `--keep-outcomes` (default `success`) are streamed to local MCAP files, then converted. Episodes with no `outcome` property are left out unless `--keep-unlabeled` is set. The SDK reads each episode at the version the dataset version pins, and refuses a dataset version with missing recordings. By default the state and action topics and `/observation/images/wrist` are read; use `--cameras` or `--topics` to change that. The token is never written to logs. `--dry-run` prints the episode selection without downloading anything.

Training options (ACT on one GPU, or a π₀.₅ fine-tune on Ray/Anyscale) are outlined in [docs/training.md](docs/training.md).

Each episode MCAP carries `/observation/state`, `/action/state`, and `/observation/images/<camera>` (`foxglove.CompressedVideo`, protobuf, `format` `h264`; recordings from before that change hold the same fields as JSON, and the converter reads both). The recorder also writes an `episode` metadata record. The SDK streams messages only, so episodes read from a dataset version do not carry that record, and the converter does not depend on it. When the record is present, its task and episode index are used and its labels and cameras are checked against the file. Otherwise the task comes from the episode `task` property, then from `--task`. Pass `--task` when neither source has one.
