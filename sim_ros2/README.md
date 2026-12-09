# `sim_ros2/` — ROS 2 Lyrical & Gazebo Sim Simulation Workspace

This directory holds the migrated **UAV Gazebo simulation (`uav_telemetry`)** and drone CAD files (`cad/drone_n.STEP`, `cad/drone_n.STL`).

## Build & Run in WSL Ubuntu (`ROS 2 Lyrical` + `Gazebo Sim`)

1. **Build directly from the unified Windows repo into `~/uav_ws`:**
   ```bash
   source /opt/ros/lyrical/setup.bash
   mkdir -p ~/uav_ws/src
   ln -sfn "/mnt/c/D Folder/Projects/isdc/sim_ros2/uav_telemetry" ~/uav_ws/src/uav_telemetry
   cd ~/uav_ws
   colcon build --packages-select uav_telemetry
   source ~/uav_ws/install/setup.bash
   ```

2. **Launch Gazebo 3D Simulation + `ros_gz_bridge` + `telemetry_adapter`:**
   ```bash
   ros2 launch uav_telemetry sim.launch.py
   # Or without 3D GUI:
   ros2 launch uav_telemetry sim.launch.py headless:=true
   ```

3. **Fly Manually or Run Autonomous Missions (in a second sourced terminal):**
   ```bash
   source /opt/ros/lyrical/setup.bash
   source ~/uav_ws/install/setup.bash

   # Manual keyboard flight:
   ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/drone/cmd_vel

   # C++ Science Mission monitor (25 ft ceiling + 9-21 ft sampling):
   ros2 run uav_telemetry mission_1

   # Python autonomous gate + payload flight:
   ros2 run uav_telemetry auto_fly.py

   # Parameterized waypoint mission:
   ros2 launch uav_telemetry waypoint_mission.launch.py flight_alt:=3.0
   ```

See [docs/simulation_and_gazebo_guide.md](../docs/simulation_and_gazebo_guide.md) for a file-by-file explanation of every C++, Python, and Gazebo SDF component.
