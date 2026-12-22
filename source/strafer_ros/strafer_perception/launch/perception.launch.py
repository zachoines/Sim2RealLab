"""Launch file for the Strafer perception stack.

Launches:
  1. RealSense D555 camera node (depth + color + IMU if available); its united
     IMU is remapped to /d555/imu/unscaled
  2. Gyro scale relay — republishes that IMU on /d555/imu with the gyro at its
     true rate (strafer_perception.gyro_scale_relay)
  3. IMU orientation filter (Madgwick) — fuses accel+gyro → quaternion
  4. Timestamp fixer — relays colour, aligned depth and their camera_info as
     the *_sync topics, stamps unchanged
  5. Depth downsampler node (full-res → 80x45; diagnostic, not the policy input)

The base_link → d555_link static TF is published by strafer_description
from the URDF (with constants from strafer_shared).  Do not add a
duplicate static_transform_publisher here.

Published topics (matching the sim-to-real perception contract):
  /d555/color/image_raw       - sensor_msgs/Image   @ 30 Hz
  /d555/depth/image_rect_raw  - sensor_msgs/Image   @ 30 Hz
  /d555/imu/unscaled          - sensor_msgs/Imu     @ 200 Hz (the wrapper's, gyro as librealsense reads it)
  /d555/imu                   - sensor_msgs/Imu     @ 200 Hz (raw, no orientation; gyro at its true rate)
  /d555/imu/filtered          - sensor_msgs/Imu     @ 200 Hz (with orientation quaternion)
  /d555/depth/downsampled     - sensor_msgs/Image   @ 30 Hz (80x45 32FC1)

NOTE: the IMU, and the D555's per-frame metadata (advancing stamps, one message
per frame, aligned depth), need the host kernel modules in
docs/guides/D555_IMU_KERNEL_FIX.md; the compose service gives this container the IIO
device access the IMU needs.
"""

from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap
from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():
    realsense_dir = get_package_share_directory("realsense2_camera")

    return LaunchDescription([

        # ── RealSense D555 camera node ──────────────────────────────────
        # Its united IMU goes to the gyro scale relay, which owns /d555/imu.
        # rs_launch.py warns that 'ros_remaps' is not supported: that is
        # SetRemap's own key, and the remap still reaches the camera node.
        GroupAction([
            SetRemap(src="/d555/imu", dst="/d555/imu/unscaled"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(realsense_dir, "launch", "rs_launch.py")
                ),
                launch_arguments={
                    "camera_name": "d555",
                    "camera_namespace": "",

                    # Streams
                    "enable_depth": "true",
                    "enable_color": "true",
                    "enable_infra1": "false",
                    "enable_infra2": "false",
                    "enable_gyro": "true",
                    "enable_accel": "true",

                    # Stream profiles: WIDTHxHEIGHTxFPS
                    # D555 native resolutions: 640x360 (not 640x480)
                    "depth_module.depth_profile": "640x360x30",
                    "rgb_camera.color_profile": "640x360x30",

                    # Combine accel + gyro into one topic (remapped above)
                    "unite_imu_method": "2",

                    # Align depth frame to color frame
                    "align_depth.enable": "true",

                    # Pinned by contract, not left to wrapper defaults: no RealSense
                    # filter may touch depth before the policy. rs_launch.py warns
                    # about and drops any name it does not declare.
                    "decimation_filter.enable": "false",
                    "spatial_filter.enable": "false",
                    "temporal_filter.enable": "false",
                    "hole_filling_filter.enable": "false",
                    "depth_module.enable_auto_exposure": "true",

                    # Reset USB device on startup (helps with reconnections)
                    # NOTE: Disabled — causes tegra-xusb transfer errors on
                    # re-enumeration.  Camera state is clean at module load.
                    "initial_reset": "false",
                }.items(),
            ),
        ]),

        # ── Gyro scale relay (/d555/imu/unscaled → /d555/imu) ──────────
        Node(
            package="strafer_perception",
            executable="gyro_scale_relay",
            name="gyro_scale_relay",
            output="screen",
        ),

        # ── IMU orientation filter (Madgwick) ────────────────────────────
        # /d555/imu carries the D555's raw accel+gyro, from the relay above,
        # but no orientation quaternion.  Madgwick fuses these into a proper
        # orientation published on /d555/imu/filtered for RTAB-Map.
        Node(
            package="imu_filter_madgwick",
            executable="imu_filter_madgwick_node",
            name="imu_filter",
            output="screen",
            parameters=[{
                "use_mag": False,
                "publish_tf": False,
                "world_frame": "enu",
            }],
            remappings=[
                ("imu/data_raw", "/d555/imu"),
                ("imu/data", "/d555/imu/filtered"),
            ],
        ),

        # ── Timestamp fixer (relay, stamps passed through) ──────────────
        # A frame's image and camera_info share the camera's stamp, which
        # depth_to_pointcloud's exact sync needs.
        Node(
            package="strafer_perception",
            executable="timestamp_fixer",
            name="timestamp_fixer",
            output="screen",
        ),

        # ── Depth downsampler (full-res → 80x45; diagnostic) ───────────
        Node(
            package="strafer_perception",
            executable="depth_downsampler",
            name="depth_downsampler",
            output="screen",
        ),
    ])
