#!/usr/bin/env python3
"""Training script for Strafer navigation task using RSL-RL PPO.

Environments (--env):
    Isaac-Strafer-Nav-RLDepth-Real-v0     Depth policy, ProcRoom, realistic (default)
    Isaac-Strafer-Nav-RLDepth-Robust-v0   Depth policy, ProcRoom, robust DR
    Isaac-Strafer-Nav-RLNoCam-v0          Proprioceptive only, ProcRoom, realistic

Video recording (overhead view):
    --video                Record periodic MP4 videos during training
    --video_length 200     Frames per clip (default: 200)
    --video_interval 2000  Steps between recordings (default: 2000)

Each run directory (``<log_dir>/run_<timestamp>``) gets ``train_manifest.json`` before the first iteration: the
task ID, the git SHA and a dirty flag, the seed, env count and iterations, the wheel frame the weights trained in,
the command line, the resume chain, and the depth encoder the actor and the critic each built (written again once the
runner has built them). A resume keeps the wheel frame only from a checkpoint in its own run directory, beside its
manifest: a copied checkpoint resumes with none.

Usage:
    $ISAACLAB -p source/strafer_lab/scripts/train_strafer_navigation.py --num_envs 512
    $ISAACLAB -p source/strafer_lab/scripts/train_strafer_navigation.py --headless --num_envs 1024
    $ISAACLAB -p source/strafer_lab/scripts/train_strafer_navigation.py --video --num_envs 64
"""

import argparse
import math
import os
import sys
import traceback
from datetime import datetime


def lr_at_progress(schedule, lr_init, lr_min, progress):
    """Rate at a point in ``[0, 1]`` along a decay from ``lr_init`` to ``lr_min``."""
    if schedule == "cosine":
        return lr_min + 0.5 * (lr_init - lr_min) * (1.0 + math.cos(math.pi * progress))
    if schedule == "linear":
        return lr_init + (lr_min - lr_init) * progress
    raise ValueError(f"unknown LR schedule {schedule!r}; expected 'cosine' or 'linear'")


def set_learning_rate(runner, lr):
    """Put ``lr`` on both the algorithm attribute and the optimizer, returning the rate replaced.

    RSL-RL copies ``alg.learning_rate`` into ``optimizer.param_groups`` only
    inside its KL-adaptive branch, and the runner logs the attribute rather than
    the optimizer. Writing one without the other produces a run whose reported
    rate is not the rate it stepped at.
    """
    previous = runner.alg.optimizer.param_groups[0]["lr"]
    runner.alg.learning_rate = lr
    for param_group in runner.alg.optimizer.param_groups:
        param_group["lr"] = lr
    return previous


def reset_lr_after_resume(runner, lr_cfg, schedule):
    """Put the config's rate back on a resumed optimizer, returning the rate replaced.

    ``PPO.load()`` restores the checkpoint's optimizer state, so a leg resumed
    from a scheduled run inherits that run's decayed rate. Under
    ``schedule="fixed"`` nothing rewrites it, and the runner logs
    ``alg.learning_rate`` rather than the optimizer, so the inherited rate can
    run a whole leg unreported. The config describes this leg.

    Returns ``None`` when there is nothing to report: a CLI schedule owns the
    rate from its own first update, the KL-adaptive controller owns it when it
    is enabled, and a checkpoint already at the config rate is not a reset.
    """
    if schedule is not None or getattr(runner.alg, "schedule", None) == "adaptive":
        return None
    previous = set_learning_rate(runner, lr_cfg)
    return None if previous == lr_cfg else previous


def attach_lr_schedule(runner, schedule, lr_init, lr_min, num_iterations):
    """Decay the optimizer learning rate over a training run.

    Wraps ``runner.alg.update`` so each update runs at its scheduled rate, set
    before the update it governs rather than after.

    Progress runs against ``start + num_iterations``, not the configured
    maximum, so a resumed run continues down the same curve instead of clamping
    to ``lr_min``. The loop is exclusive of that bound — the last iteration
    executed is ``start + num_iterations - 1`` — so the final rate lands one
    step short of ``lr_min``. The iteration index is tracked locally because
    ``runner.current_learning_iteration`` is assigned only after ``update()``
    returns, and so lags by one when read from inside the wrapper.

    Args:
        runner: The ``OnPolicyRunner`` whose algorithm is being scheduled.
        schedule: ``"cosine"`` or ``"linear"``.
        lr_init: Rate at progress 0.
        lr_min: Rate approached at progress 1.
        num_iterations: Iterations this invocation will run.
    """
    # Validate the name against the curve itself, so an unknown schedule fails
    # at attach rather than on the first update.
    lr_at_progress(schedule, lr_init, lr_min, 0.0)
    if getattr(runner.alg, "schedule", None) == "adaptive":
        raise ValueError(
            "LR schedule requires algorithm schedule 'fixed': the KL-adaptive controller "
            "rewrites param_groups from inside update() and would overwrite the decay"
        )

    original_update = runner.alg.update
    # Resolved on first use: a resume checkpoint loads after the schedule is
    # attached, and it moves current_learning_iteration.
    start = None
    step = 0

    def scheduled_update():
        nonlocal start, step
        if start is None:
            start = runner.current_learning_iteration
        progress = min((start + step) / max(start + num_iterations, 1), 1.0)
        set_learning_rate(runner, lr_at_progress(schedule, lr_init, lr_min, progress))
        step += 1
        return original_update()

    runner.alg.update = scheduled_update


def select_depth_encoder(agent_dict, encoder_type):
    """Set the depth encoder in the model configs the runner builds the actor and the critic from.

    RSL-RL passes every key of ``agent_dict["actor"]`` and ``agent_dict["critic"]`` to the model it builds for
    each, and reads no ``policy`` entry. Only the depth model takes ``depth_encoder_type``; the MLP and GRU models
    would refuse the keyword when built. A config that does not already carry the key on both is refused here,
    before anything is written, rather than given it.
    """
    missing = [name for name in ("actor", "critic") if "depth_encoder_type" not in (agent_dict.get(name) or {})]
    if missing:
        raise ValueError(
            f"--depth_encoder {encoder_type}: the {' and '.join(missing)} model config has no depth_encoder_type, "
            "so this runner builds no depth encoder to select. The flag applies to depth policy environments."
        )
    for name in ("actor", "critic"):
        agent_dict[name]["depth_encoder_type"] = encoder_type


def match_agent_to_env(agent_cfg, env_cfg):
    """Give the agent config the environment's device and seed.

    ``--device`` reaches only ``env_cfg.sim.device``, through ``parse_env_cfg``. The runner builds the networks and
    the rollout storage on ``agent_cfg.device``, which would otherwise keep its class default ``cuda:0``.

    The run's determinism comes from ``env_cfg.seed``: the environment seeds ``random``, ``numpy``, ``torch`` and
    ``warp`` from it in its constructor, before the scene is built and before the runner initializes the networks.
    RSL-RL itself reads no seed. ``agent_cfg.seed`` follows it so that the config a wandb or neptune logger uploads
    reports the run's seed rather than the class default.
    """
    agent_cfg.device = env_cfg.sim.device
    agent_cfg.seed = env_cfg.seed


def wrap_for_rsl_rl(env, agent_cfg):
    """Wrap the environment for RSL-RL, clipping actions to ``agent_cfg.clip_actions`` (``None`` clips none)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    return RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train Strafer navigation policy")
    parser.add_argument(
        "--num_envs", type=int, default=512, help="Number of parallel environments"
    )
    parser.add_argument(
        "--max_iterations", type=int, default=None, help="Maximum training iterations (default: from agent config)"
    )
    parser.add_argument(
        "--num_steps", type=int, default=None,
        help="Rollout steps per env per update (default: from agent config, e.g. 48). "
             "Lower values reduce VRAM, allowing more envs for sample diversity.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs/rsl_rl/strafer_navigation",
        help="Log directory",
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="Isaac-Strafer-Nav-RLDepth-Real-v0",
        help="Environment ID (default: Isaac-Strafer-Nav-RLDepth-Real-v0 = depth policy, ProcRoom, realistic)",
    )
    # Video recording
    parser.add_argument(
        "--video", action="store_true", default=False,
        help="Record periodic overhead-view videos during training",
    )
    parser.add_argument(
        "--video_length", type=int, default=200,
        help="Length of each recorded video clip in steps (default: 200)",
    )
    parser.add_argument(
        "--video_interval", type=int, default=2000,
        help="Steps between video recordings (default: 2000)",
    )
    # Network overrides
    parser.add_argument(
        "--depth_encoder", type=str, default=None, choices=["defm", "cnn"],
        help="Depth encoder type for the actor and the critic (default: from network config, typically 'defm'). "
             "'cnn' uses a lightweight trainable CNN instead of the frozen DeFM backbone. "
             "Depth policy environments only; any other environment refuses it.",
    )
    # Learning rate schedule
    parser.add_argument(
        "--lr_schedule", type=str, default=None, choices=["cosine", "linear"],
        help="LR decay schedule (default: use config's schedule). "
             "Overrides the config schedule with a smooth decay to --lr_min.",
    )
    parser.add_argument(
        "--lr_min", type=float, default=1e-5,
        help="Minimum learning rate for cosine/linear decay (default: 1e-5).",
    )

    # Import Isaac Lab app launcher and add its CLI args (--enable_cameras, etc.)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    # Auto-enable cameras for variants that use depth/RGB or video recording
    if "NoCam" not in args.env or args.video:
        args.enable_cameras = True

    # Launch the simulator
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # Now import other modules (requires simulator to be running)
    import gymnasium as gym

    from rsl_rl.runners import OnPolicyRunner
    import importlib.metadata as _metadata
    _rsl_rl_version = _metadata.version("rsl-rl-lib")
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab.envs.common import ViewerCfg

    # Import strafer_lab to register environments
    import strafer_lab  # noqa: F401
    from strafer_lab.isaacsim_compat import anchor_capture_camera
    from strafer_lab.tools.command_overlay import CommandOverlay

    env_name = args.env

    # Parse environment config from registry (Isaac Lab pattern)
    env_cfg = parse_env_cfg(
        env_name,
        device=args.device,
        num_envs=args.num_envs,
    )
    env_cfg.seed = args.seed

    # Set up overhead camera for video recording
    if args.video:
        env_cfg.viewer = ViewerCfg(
            eye=(0.0, 0.0, 12.0),
            lookat=(0.0, 0.0, 0.0),
            origin_type="env",
            env_index=0,
            resolution=(1280, 720),
        )

    # Load the agent config registered for this env variant
    agent_cfg = load_cfg_from_registry(env_name, "rsl_rl_cfg_entry_point")
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.num_steps is not None:
        agent_cfg.num_steps_per_env = args.num_steps
    match_agent_to_env(agent_cfg, env_cfg)

    # Built before the environment, so an override this config cannot take stops the run before the scene loads.
    # The runner is constructed from this dict.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _rsl_rl_version)
    agent_dict = agent_cfg.to_dict()
    if args.depth_encoder is not None:
        try:
            select_depth_encoder(agent_dict, args.depth_encoder)
        except ValueError as refusal:
            # Kit's fast shutdown ends the process with status 0 unless close() is handed another, and with one it
            # exits at once: the message goes out first, and the raise covers only a shutdown that returns.
            print(f"[ERROR] {refusal}", file=sys.stderr, flush=True)
            simulation_app.close(exit_code=2)
            raise

    print("\n" + "=" * 60)
    print("Strafer Navigation Training - RSL-RL PPO")
    print("=" * 60)
    print(f"Environment: {env_name}")
    print(f"Number of environments: {args.num_envs}")
    print(f"Steps per env per update: {agent_cfg.num_steps_per_env}")
    print(f"Max iterations: {agent_cfg.max_iterations}")
    print(f"Log directory: {args.log_dir}")
    print(f"Device: {agent_cfg.device}")
    if args.video:
        print(f"Video: every {args.video_interval} steps, {args.video_length} frames/clip")
    if args.depth_encoder is not None:
        print(
            f"[Override] depth encoder = {agent_dict['actor']['depth_encoder_type']} (actor), "
            f"{agent_dict['critic']['depth_encoder_type']} (critic)"
        )
    print("=" * 60 + "\n")

    # Create environment (with render_mode for video if needed)
    render_mode = "rgb_array" if args.video else None
    env = gym.make(env_name, cfg=env_cfg, render_mode=render_mode)

    # Anchor the recording camera over env_0. ManagerBasedRLEnv copies
    # cfg.viewer.eye/lookat raw into VideoRecorderCfg.camera_position/target
    # without translating ViewerCfg(origin_type="env") to world coords, so on
    # the first render_rgb_array() call IsaacsimKitPerspectiveVideo resets
    # /OmniverseKit_Persp to those env-relative values (interpreted as world).
    # Patch the capture cfg + GUI viewport with the env_0 world-frame pose.
    if args.video:
        unwrapped = env.unwrapped
        env_origin = unwrapped.scene.env_origins[0].detach().cpu().tolist()
        viewer = unwrapped.cfg.viewer
        world_eye = (
            env_origin[0] + viewer.eye[0],
            env_origin[1] + viewer.eye[1],
            env_origin[2] + viewer.eye[2],
        )
        world_target = (
            env_origin[0] + viewer.lookat[0],
            env_origin[1] + viewer.lookat[1],
            env_origin[2] + viewer.lookat[2],
        )
        recorder = getattr(unwrapped, "video_recorder", None)
        capture = getattr(recorder, "_capture", None) if recorder is not None else None
        if capture is not None:
            anchor_capture_camera(capture, world_eye, world_target)
        unwrapped.sim.set_camera_view(eye=world_eye, target=world_target)
        try:
            from isaaclab_physx.renderers.kit_viewport_utils import (
                set_kit_renderer_camera_view,
            )

            set_kit_renderer_camera_view(
                eye=world_eye,
                target=world_target,
                camera_prim_path=viewer.cam_prim_path,
            )
        except ImportError:
            pass
        print(
            f"[INFO] Recording camera anchored on env_0 at "
            f"world ({world_eye[0]:.1f}, {world_eye[1]:.1f}, {world_eye[2]:.1f}) "
            f"-> ({world_target[0]:.1f}, {world_target[1]:.1f}, {world_target[2]:.1f})"
        )

    # Wrap with video recorder before RSL-RL wrapper
    if args.video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_root = os.path.abspath(args.log_dir)
        log_dir = os.path.join(log_root, f"run_{timestamp}")
        os.makedirs(log_dir, exist_ok=True)

        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos"),
            "step_trigger": lambda step: step % args.video_interval == 0,
            "video_length": args.video_length,
            "disable_logger": True,
        }
        print(f"[INFO] Recording videos to: {video_kwargs['video_folder']}")
        env = gym.wrappers.RecordVideo(CommandOverlay(env), **video_kwargs)

    # RSL-RL wrapper must be last
    env = wrap_for_rsl_rl(env, agent_cfg)
    print("[OK] Environment created and wrapped for RSL-RL")

    # Setup logging (use same log_dir if video already created it)
    if not args.video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_root = os.path.abspath(args.log_dir)
        log_dir = os.path.join(log_root, f"run_{timestamp}")
        os.makedirs(log_dir, exist_ok=True)
    print(f"Logging to: {log_dir}")
    from strafer_lab.tasks.navigation.agents.depth_encoders import DepthEncoderUnavailableError
    from strafer_lab.tools.train_manifest import (
        build_train_manifest,
        built_depth_encoders,
        warn_if_wheel_frame_unknown,
        write_train_manifest,
    )

    manifest = build_train_manifest(
        task_id=env_name,
        seed=args.seed,
        num_envs=args.num_envs,
        max_iterations=agent_cfg.max_iterations,
        num_steps_per_env=agent_cfg.num_steps_per_env,
        resume=args.resume,
        argv=sys.argv,
    )
    print(f"Manifest: {write_train_manifest(log_dir, manifest)}")
    warn_if_wheel_frame_unknown(manifest)

    # Force schedule="fixed" when using CLI LR schedule to prevent
    # RSL-RL's KL-adaptive controller from fighting the decay.
    if args.lr_schedule is not None:
        agent_dict["algorithm"]["schedule"] = "fixed"
    # Read before construction: the runner mutates the dict it is handed, and
    # RSL-RL can overwrite alg.learning_rate from a loaded checkpoint.
    lr_cfg = agent_dict["algorithm"]["learning_rate"]
    try:
        runner = OnPolicyRunner(env, agent_dict, log_dir=log_dir, device=agent_cfg.device)
    except DepthEncoderUnavailableError as refusal:
        # As for a refused --depth_encoder above: the message goes out first, then a failing status. A non-zero
        # close exits inside close(), so the traceback, with the cause chained, is printed here or never.
        print("[ERROR] The runner could not build its depth encoder:", file=sys.stderr, flush=True)
        traceback.print_exception(refusal, file=sys.stderr)
        sys.stderr.flush()
        simulation_app.close(exit_code=2)
        raise
    # The networks exist only now: the manifest gets the depth encoder each one built.
    manifest["depth_encoders"] = built_depth_encoders(runner.alg.actor, runner.alg.critic)
    write_train_manifest(log_dir, manifest)
    print(f"Depth encoders built: {manifest['depth_encoders']}")

    if args.lr_schedule is not None:
        attach_lr_schedule(
            runner,
            args.lr_schedule,
            lr_init=lr_cfg,
            lr_min=args.lr_min,
            num_iterations=agent_cfg.max_iterations,
        )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from: {args.resume}")
        runner.load(args.resume)
        replaced = reset_lr_after_resume(runner, lr_cfg, args.lr_schedule)
        if replaced is not None:
            print(
                f"[Override] optimizer LR {replaced:.3e} from the checkpoint "
                f"reset to the config's {lr_cfg:.3e}"
            )

    # The schedule's span is only known once a resume has moved the counter.
    if args.lr_schedule is not None:
        start = runner.current_learning_iteration
        last = start + agent_cfg.max_iterations - 1
        first_lr = lr_at_progress(args.lr_schedule, lr_cfg, args.lr_min, start / max(last + 1, 1))
        last_lr = lr_at_progress(args.lr_schedule, lr_cfg, args.lr_min, last / max(last + 1, 1))
        print(
            f"[Override] LR schedule = {args.lr_schedule} "
            f"({first_lr:.1e} → {last_lr:.1e} over iterations {start}-{last})"
        )

    # Train
    print("\n--- Starting Training ---")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print("\n[OK] Training complete!")
    print(f"Checkpoints saved to: {log_dir}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
