# Ownership boundaries: work areas, components and the component map

The work splits into four **areas** by what the code does, and each area into **components**: sets of
repository paths, placed by the [component map](#the-component-map) below. A brief names the areas its work
edits. The map's rows are long lines: it is a table that `make test-claude` parses, and it lives in this
one place.

## The words

| word | names | never |
|------|-------|-------|
| **area** | the top split of the work: `sim`, `robot stack`, `planner and VLM`, and `cross-area` for what serves all three | a machine, a session or a compose file |
| **component** | a set of repository paths in the map, such as `bridge`, `driver` or `executor` | a test environment or a navigation backend |
| **host** | the machine a session works on, by role: the sim host, the services host, the robot host ([`repo-topology.md`](repo-topology.md#hosts)) | an area |
| **deploy configuration** | a compose configuration of the robot stack's containers, named by its compose files ([`deploy-env-config.md`](deploy-env-config.md)) | an area, or a compose profile |

- **`sim`**: Isaac Lab environments (randomization, sensor and actuator models, assets, the rules and core
  logic, procedural rooms, the scene corpus), the sim-in-the-loop bridge, the data-collect harness, training
  and policy export, and the Kit and test tooling.
- **`robot stack`**: the ROS 2 packages and their deploy: perception, driver, SLAM, inference, navigation,
  bringup, description and messages.
- **`planner and VLM`**: the executor, the inference servers (the VLM service, the planner's HTTP app and
  model runtime, the Databricks serving models and the clients that call them), the planner's own logic, the semantic map,
  and VLM fine-tuning.
- **`cross-area`**: shared constants, docs, repository tooling, the Claude Code package, and the task and
  evidence repositories.

## Scope of edits

- A session edits files of the areas its brief names. Work found mid-task that needs another area becomes a
  follow-up brief in the task repository, named in the session's summary; scope does not grow mid-session.
- A brief whose work crosses areas names them all, the primary one first.
- `cross-area` files change with whichever area's work makes them wrong: a module, a README or a guide in
  the same commit as the change that invalidates it.

## Who talks to whom

A worker session talks only to the coordinator, and to a session on the robot host only under a hold that
both sessions log. Sessions post nothing on GitHub: no comments, replies or reviews.

## Shared boundary

`source/strafer_shared/strafer_shared/constants.py` is **append-only across areas**: any area may add a
constant, and none removes or renames one except as cross-area work that updates every reader in the same
change. `strafer_shared` is the one source of truth for chassis specs, sensor specs and topic conventions;
an ad-hoc edit there is sim-to-real drift.

## Off-limits in every area

- `docs/archived/`: frozen documents under an INTERIM banner, kept for reference and never edited. Shipped
  briefs are not archived here; they move to `completed/` in the task repository.
- Raw Infinigen-generated USDC files under `Assets/generated/scenes/`: outputs of `prep_room_usds.py`, not
  source. Treat them as build artifacts.
- Anything under `logs/`: RL run output, git-ignored.

## The component map

One row per component. A test counts with the code it tests, wherever its folder is. In the globs, `**`
crosses folders, `*` does not, and `{a,b}` is either; these short forms stand for the paths beside them:

| short | path |
|-------|------|
| `lab/` | `source/strafer_lab/` |
| `nav/` | `source/strafer_lab/strafer_lab/tasks/navigation/` |
| `ros/` | `source/strafer_ros/` |
| `aut/` | `source/strafer_autonomy/` |
| `vlm/` | `source/strafer_vlm/` |

| area | component | paths |
|------|-----------|-------|
| `sim` | domain randomization | `nav/mdp/{events,subgoal_drift,hold_process}.py`, `nav/sim_real_cfg.py`, `lab/test_sim/events/**`, `lab/tests/navigation/test_*_dr.py`, `lab/tests/navigation/test_{d555_mount_camera_jitter,reset_rerender,sensor_dropout_repeat}.py` |
| `sim` | sensor and actuator modeling | `nav/mdp/{actions,noise_models,d555_noise,d555_sensor,sensor_outage,tf_age,observations}.py`, `nav/{d555_cfg,step_mean_imu,step_mean_imu_kernels}.py`, `lab/test_sim/{actions,noise_models,observations,sensors}/**`, `lab/tests/navigation/test_{actuation_*,chassis_*,command_envelope,d555_perception_*,depth_camera_*,depth_noise_*,encoder_*,imu_*,perception_*,policy_camera_*,render_exposure_*,sensor_outage,stream_timing,wheel_grip,wheel_motor_frame}.py`, `lab/tests/contracts/test_{action_clamp,d555_*,depth_*}.py`, `lab/scripts/{measure_depth_texture,measure_perception_exposure,roller_bounce_probe}.py` |
| `sim` | assets | `Assets/**`, `lab/strafer_lab/assets/**`, `lab/scripts/asset_authoring/**`, `lab/tests/navigation/test_{roller_count,wheel_axis_signs}_usd.py` |
| `sim` | rules and core logic | `lab/strafer_lab/tasks/__init__.py`, `nav/{__init__,strafer_env_cfg,composed_env_cfg}.py`, `nav/mdp/{__init__,commands,rewards,terminations,curriculums}.py`, `nav/path_planner/**`, `lab/test_sim/{commands,rewards,terminations,curriculums,env}/**`, `lab/tests/navigation/test_{subgoal_command,subgoal_path_time_out,path_*,depth_subgoal_rewards,slam_referent,training_realism_doc,policy_rate_shared_constants,turning_goal_draw}.py`, `lab/tests/contracts/test_{obs_contract_parity,policy_variant_*}.py`, `lab/scripts/test_strafer_env.py` |
| `sim` | procedural rooms | `nav/mdp/{proc_room,proc_room_pieces,surroundings}.py`, `nav/ceiling_surface.py`, `lab/strafer_lab/tools/path_statistics.py`, `lab/scripts/{measure_path_statistics,ceiling_sidedness_probe}.py`, `lab/tests/navigation/test_{proc_room,ceiling_surface}_*.py`, `lab/tests/harness/test_path_statistics.py` |
| `sim` | scene corpus | `lab/strafer_lab/tools/{scene_*,infinigen_label_parser}.py`, `lab/scripts/{prep_room_usds,postprocess_scene_usd,extract_scene_metadata,generate_scenes_metadata,validate_scene_connectivity}.py`, `lab/tests/harness/test_{scene_*,prep_room_usds,postprocess_*,generate_scenes_metadata,validate_scene_connectivity,lightest_scene}.py`, `aut/tests/test_{infinigen_label_parser,scene_labels,prep_room_usds}.py` |
| `sim` | bridge | `lab/strafer_lab/bridge/**`, `lab/strafer_lab/sim_in_the_loop/runtime_env.py`, `lab/scripts/run_sim_in_the_loop.py`, `lab/test_sim/bridge/**`, `lab/tests/contracts/test_{bridge_depth_z16,obs_dump,deploy_config_mirrors}.py`, `lab/tests/navigation/test_bridge_procroom_cfg.py`, `lab/tests/harness/test_{bridge_*,runtime_env_adapter,sim_in_the_loop_*}.py`, `aut/tests/test_bridge_*.py` |
| `sim` | harness | `lab/strafer_lab/sim_in_the_loop/{__init__,harness,lerobot_recorder,mission,runtime_mission}.py`, `nav/mdp/capture_commands.py`, `lab/strafer_lab/tools/{__init__,bbox_extractor,build_mission_queue,command_overlay,coverage_plan,detections_overlay,gamepad_reader,grounding_*,lerobot_*,mission_*,phase_profiler,spatial_description,teleop_*}.py`, `lab/strafer_lab/tools/retired/**`, `lab/scripts/retired/generate_descriptions.py`, `lab/scripts/{capture,collect_demos,coverage_capture,teleop_capture,bridge_harness_smoke,build_mission_corpus,render_grounded_mission_corpus,run_sim_in_the_loop}.py`, `lab/tests/harness/{__init__.py,fixtures/**,test_build_mission_queue.py,test_capture_cli.py,test_command_overlay.py,test_coverage_*.py,test_detections_overlay.py,test_gamepad_reader.py,test_geometric_grounding.py,test_grounding_injection.py,test_lerobot_*.py,test_mission_*.py,test_phase_profiler.py,test_teleop_*.py}`, `aut/tests/test_{sim_in_the_loop_*,bbox_extractor,spatial_description,dataset_export}.py` |
| `sim` | training and policy export | `nav/agents/**`, `lab/scripts/{train_strafer_navigation,play_strafer_navigation,film_drives,export_policy,benchmark_policy,eval_cadence_emulation}.py`, `lab/strafer_lab/tools/{train_manifest,drive_record}.py`, `lab/tests/policy_tooling/**`, `lab/tests/navigation/test_{defm_backbone_eval,depth_rnn_valid_steps,recurrent_runner_cfg}.py`, `lab/tests/contracts/test_recurrent_contract_e2e.py` |
| `sim` | Kit and test tooling | `lab/{run_tests.py,setup.py,pyproject.toml,constraints-isaac-lab.txt}`, `lab/config/**`, `lab/strafer_lab/{__init__,isaacsim_compat}.py`, `lab/test_sim/{__init__,conftest}.py`, `lab/test_sim/common/**`, `lab/scripts/type_stubs/**`, `lab/tests/{__init__,conftest}.py`, `lab/tests/{navigation,contracts}/__init__.py`, `lab/tests/contracts/test_{isaacsim_compat_guard,kit_boot_watchdog_sweep,kit_session_exit_status}.py`, `tools/kit_boot_watchdog.sh` |
| `robot stack` | perception | `ros/strafer_perception/**`, `ros/{ros_test_perception,test_d555_camera}.py`, `ros/recordings/**` |
| `robot stack` | driver | `ros/strafer_driver/**`, `ros/{diagnose_roboclaw,tune_pid}.py`, `ros/99-strafer.rules` |
| `robot stack` | SLAM | `ros/strafer_slam/**`, `ros/ros_test_slam.py` |
| `robot stack` | inference | `ros/strafer_inference/**`, `ros/deploy/tools/configure_inference.sh`, `ros/deploy/docker-compose.override.anchor.yml` |
| `robot stack` | navigation | `ros/strafer_navigation/**` |
| `robot stack` | bringup | `ros/strafer_bringup/**` |
| `robot stack` | description and messages | `ros/strafer_description/**`, `ros/strafer_msgs/**` |
| `robot stack` | deploy | `ros/deploy/**`, `source/.dockerignore`, `tools/run_ros_tests.sh` |
| `planner and VLM` | executor | `aut/strafer_autonomy/{executor/**,clients/ros_client.py,cli.py}`, `aut/tests/test_{command_server,executor_*,explore_until_visible,frontier,navigate_staging,new_skills,progress_aware_timeouts,ros_client*,scan_for_target,translate_rotate_then_drive,describe_scene}.py`, `aut/{pyproject.toml,strafer_autonomy/__init__.py,tests/conftest.py}` |
| `planner and VLM` | inference server | `vlm/strafer_vlm/{__init__.py,service/**,inference/**,example_images/**}`, `vlm/scripts/**`, `vlm/tests/{__init__,conftest,test_describe_endpoint,test_detect_objects,test_parsing,test_prompt,test_service_endpoints}.py`, `vlm/pyproject.toml`, `aut/strafer_autonomy/planner/{app,llm_runtime,payloads}.py`, `aut/strafer_autonomy/databricks/**`, `aut/strafer_autonomy/clients/{__init__,planner_client,vlm_client,databricks_*}.py`, `aut/tests/test_{databricks_*,planner_client,planner_endpoints}.py`, `source/*.postman_collection.json` |
| `planner and VLM` | planner | `aut/strafer_autonomy/planner/{__init__,intent_parser,plan_compiler,prompt_builder}.py`, `aut/strafer_autonomy/schemas/**`, `aut/tests/test_{intent_parser,plan_compiler,prompt_builder,planner_live_translate}.py` |
| `planner and VLM` | semantic map | `aut/strafer_autonomy/semantic_map/**`, `aut/tests/test_{semantic_map,room_state,transit_monitor}.py` |
| `planner and VLM` | VLM fine-tuning | `vlm/strafer_vlm/training/**`, `lab/scripts/retired/{finetune_clip,prepare_vlm_finetune_data}.py`, `vlm/tests/test_dataset_io.py`, `aut/tests/test_finetune_scripts.py` |
| `cross-area` | shared constants | `source/strafer_shared/**` |
| `cross-area` | docs | `docs/**`, `Readme.md`, `source/*/README.md` |
| `cross-area` | repository tooling | `Makefile`, `env_setup.sh`, `.env.example`, `.gitignore`, `.github/**`, `tools/check_transient_refs.py` |
| `cross-area` | the Claude package | `CLAUDE.md`, `.claude/**` |
| `cross-area` | the task repository | every path of that repository |
| `cross-area` | the evidence repository | every path of that repository |

### Shared by design

A path may sit in two components only when it is listed here:

- `source/strafer_lab/scripts/run_sim_in_the_loop.py`, which runs both the bridge and the harness;
- `source/strafer_ros/deploy/docker-compose.override.anchor.yml` and
  `source/strafer_ros/deploy/tools/configure_inference.sh`, the inference anchoring overlay and its script,
  in inference and deploy.

The autonomy package's own files (`source/strafer_autonomy/pyproject.toml`, its `__init__.py` and its tests'
`conftest.py`) serve every planner-and-VLM component; they have one home, the executor, whose code holds the
package's two entry points.

### A path in no component

`make test-claude` fails on a tracked path the map does not place, on a path in two components that the list
above does not name, and on a glob that matches no tracked path; each failure names the path or the glob. The
rows of the task and evidence repositories carry no globs and are not checked here.

## When the map or the boundary moves

The map is not eternal. A PR that adds a path outside it, or moves responsibility between components or
areas (a new package that straddles two, say), updates the map and this module in the same commit: the
maintenance contract for context modules in [`README.md`](README.md#maintenance-contract).
