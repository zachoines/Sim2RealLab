---
name: film-drives
description: Show how a ProcRoom policy drives as a film redrawn from a rollout's record — the room from above and behind the robot, a map with the planned path and the way driven, the depth picture the sensor model makes, and how each drive ended. Two commands, the second without the simulator.
when_to_use: When somebody wants to see drives of a policy — the most winding ones, the collisions, a given drive — or asks for a video of a ProcRoom rollout. Not for how the renderer lights a scene; play's --video shows that.
---
# Film drives

**Area:** `sim`. **Component:** training and policy export. **Relevance trigger:** condition: the work shows
drives of a policy in a film redrawn from their record.

A record keeps every robot's drives, and the film is made of the ones worth seeing. Its columns are documented in
`source/strafer_lab/strafer_lab/tools/drive_record.py`.

## 1. Record a rollout, on the sim host (skill `kit-launch`)

```bash
$ISAACLAB -p source/strafer_lab/scripts/play_strafer_navigation.py --env <env-id> \
  --checkpoint <model.pt> --headless --steps 2000 --record logs/drives.npz
```

- Any ProcRoom task, with or without a camera; an exported policy too (`--policy`, one robot).
- 2000 steps are 67 s of driving for each robot. The file is written when the rollout has run its `--steps`; a run
  that is interrupted leaves it empty.

## 2. List the drives, then film some, without Kit (skill `kit-free-suite`)

```bash
source env_setup.sh
$STRAFER_ISAACLAB_PYTHON source/strafer_lab/scripts/film_drives.py logs/drives.npz --count 20
$STRAFER_ISAACLAB_PYTHON source/strafer_lab/scripts/film_drives.py logs/drives.npz --out logs/drives.mp4
```

- The drives whose paths turn most come first. `--ended <term>` keeps those that one of the task's termination
  terms ended, `--drives 12 3` names them, `--title` says what policy it is. A drive that the end of the rollout cut
  short is neither listed nor chosen; its number alone shows it.
- A frame takes about 0.25 s on one processor thread: a minute of driving takes about 7 minutes.
  `CUDA_VISIBLE_DEVICES=` keeps it off a card that another run holds.

## 3. Look, then hand it over

Read a still of each drive's start, middle and end (`ffmpeg -ss <s> -i logs/drives.mp4 -frames:v 1 <still.png>`).
Give the maintainer the MP4 itself, with the session's file-sending tool or by its absolute path, and say the task,
the checkpoint and how the drives were chosen: the most winding or the collided ones are not the policy's average.

## What it does not show

- It is the simulator's truth, redrawn: nothing that the policy remembered or meant.
- The depth picture is made anew, with its own draw of the noise and without the delay, the repeated frames and the
  neighbours' rooms behind a doorway.
- The nearest piece at the end is worked out from the places; the contact sensor does not tell what it touched.
- The path is the one planned at the reset. Balls, cones and capsules over 1 m are not cut.
