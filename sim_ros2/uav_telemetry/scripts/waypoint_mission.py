#!/usr/bin/env python3
"""
Autonomous Multi-Waypoint Flight Mission Node for UAV Simulation.

Mission Workflow:
  1. Takeoff from Home (Pad A: [0.0, 0.0]) to cruise altitude (2.0 m).
  2. Fly to Point 1 ([5.0, 0.0], flying through Gate 1).
  3. Land safely at Point 1.
  4. Wait on the ground for 2.0 seconds.
  5. Takeoff back to cruise altitude.
  6. Fly to Point 2 ([8.0, -8.0], the Payload Drop / Target Zone).
  7. Land at Point 2 and wait for 2.0 seconds.
  8. Takeoff back to cruise altitude.
  9. Return Home to Pad A ([0.0, 0.0]).
 10. Final touchdown landing on Pad A and mission completion.
"""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

class WaypointMissionNode(Node):
    def __init__(self):
        super().__init__('waypoint_mission_node')

        # Declare configurable ROS 2 parameters
        self.declare_parameter('p1_x', 5.0)
        self.declare_parameter('p1_y', 0.0)
        self.declare_parameter('p2_x', 8.0)
        self.declare_parameter('p2_y', -8.0)
        self.declare_parameter('home_x', 0.0)
        self.declare_parameter('home_y', 0.0)
        self.declare_parameter('flight_alt', 5.0)
        self.declare_parameter('ground_z', 0.145)
        self.declare_parameter('wait_duration', 2.0)
        self.declare_parameter('max_horiz_speed', 1.2)
        self.declare_parameter('climb_speed', 0.8)
        self.declare_parameter('descent_speed', -0.4)

        # Retrieve parameter values
        self.p1_x = self.get_parameter('p1_x').value
        self.p1_y = self.get_parameter('p1_y').value
        self.p2_x = self.get_parameter('p2_x').value
        self.p2_y = self.get_parameter('p2_y').value
        self.home_x = self.get_parameter('home_x').value
        self.home_y = self.get_parameter('home_y').value
        self.flight_alt = self.get_parameter('flight_alt').value
        self.ground_z = self.get_parameter('ground_z').value
        self.wait_duration = self.get_parameter('wait_duration').value
        self.max_horiz_speed = self.get_parameter('max_horiz_speed').value
        self.climb_speed = self.get_parameter('climb_speed').value
        self.descent_speed = self.get_parameter('descent_speed').value

        # ROS 2 Publisher and Subscriber
        self.cmd_pub = self.create_publisher(Twist, '/drone/cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, '/drone/odometry', self.odom_callback, 10)

        # Internal state variables
        self.curr_x = 0.0
        self.curr_y = 0.0
        self.curr_z = 0.0
        self.curr_yaw = 0.0
        self.odom_received = False

        # State Machine:
        # INIT -> TAKEOFF_1 -> FLY_P1 -> LAND_P1 -> WAIT_P1 ->
        # TAKEOFF_2 -> FLY_P2 -> LAND_P2 -> WAIT_P2 ->
        # TAKEOFF_3 -> RETURN_HOME -> FINAL_LAND -> COMPLETE
        self.state = 'INIT'
        self.state_start_time = self.get_clock().now().nanoseconds / 1e9

        # 20 Hz control loop timer
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("=====================================================")
        self.get_logger().info(" Autonomous Waypoint Mission Node Initialized")
        self.get_logger().info(f" • Point 1: ({self.p1_x:.1f}, {self.p1_y:.1f})")
        self.get_logger().info(f" • Point 2: ({self.p2_x:.1f}, {self.p2_y:.1f})")
        self.get_logger().info(f" • Home:    ({self.home_x:.1f}, {self.home_y:.1f})")
        self.get_logger().info(f" • Cruise Altitude: {self.flight_alt:.1f} m")
        self.get_logger().info(f" • Pause Duration:  {self.wait_duration:.1f} s")
        self.get_logger().info("=====================================================")

    def odom_callback(self, msg: Odometry):
        self.curr_x = msg.pose.pose.position.x
        self.curr_y = msg.pose.pose.position.y
        self.curr_z = msg.pose.pose.position.z

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.curr_yaw = math.atan2(siny_cosp, cosy_cosp)

        self.odom_received = True

    def set_state(self, new_state: str):
        self.state = new_state
        self.state_start_time = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(
            f" [STATE] ==> {new_state:<14} | Pos: ({self.curr_x:5.2f}, {self.curr_y:5.2f}, {self.curr_z:4.2f}m) | Yaw: {math.degrees(self.curr_yaw):5.1f}°"
        )

    def time_in_state(self) -> float:
        return (self.get_clock().now().nanoseconds / 1e9) - self.state_start_time

    def compute_waypoint_velocity(self, target_x: float, target_y: float, target_z: float):
        """
        Computes body-frame velocities to navigate toward target world coordinate.
        """
        cmd = Twist()

        # World-frame errors
        dx_w = target_x - self.curr_x
        dy_w = target_y - self.curr_y
        dz_w = target_z - self.curr_z
        dist_horiz = math.hypot(dx_w, dy_w)

        # Altitude (Z) proportional control
        cmd.linear.z = max(min(1.2 * dz_w, 1.0), -0.6)

        # Desired heading pointing towards target waypoint
        desired_yaw = math.atan2(dy_w, dx_w)
        yaw_err = desired_yaw - self.curr_yaw
        # Normalize angle to [-pi, pi]
        while yaw_err > math.pi:
            yaw_err -= 2.0 * math.pi
        while yaw_err < -math.pi:
            yaw_err += 2.0 * math.pi

        # Angular yaw rate control
        cmd.angular.z = max(min(1.5 * yaw_err, 1.0), -1.0)

        # Transform world position errors into drone's body frame
        body_x = dx_w * math.cos(self.curr_yaw) + dy_w * math.sin(self.curr_yaw)
        body_y = -dx_w * math.sin(self.curr_yaw) + dy_w * math.cos(self.curr_yaw)

        # Proportional velocity with saturation
        cmd.linear.x = max(min(1.0 * body_x, self.max_horiz_speed), -self.max_horiz_speed)
        cmd.linear.y = max(min(1.0 * body_y, self.max_horiz_speed), -self.max_horiz_speed)

        return cmd, dist_horiz, abs(dz_w)

    def control_loop(self):
        if not self.odom_received:
            return

        cmd = Twist()
        t = self.time_in_state()

        # ---------------------------------------------------------
        # STATE 0: INITIALIZATION
        # ---------------------------------------------------------
        if self.state == 'INIT':
            if t > 1.0:
                self.set_state('TAKEOFF_1')

        # ---------------------------------------------------------
        # STATE 1: TAKEOFF TO CRUISE ALTITUDE (2.0 m)
        # ---------------------------------------------------------
        elif self.state == 'TAKEOFF_1':
            target_z = self.ground_z + self.flight_alt
            if self.curr_z < target_z - 0.15:
                cmd.linear.z = self.climb_speed
            else:
                self.set_state('FLY_P1')

        # ---------------------------------------------------------
        # STATE 2: FLY TO POINT 1 (e.g., Gate 1 exit [5.0, 0.0])
        # ---------------------------------------------------------
        elif self.state == 'FLY_P1':
            target_z = self.ground_z + self.flight_alt
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.p1_x, self.p1_y, target_z)
            if dist_h < 0.30:
                self.get_logger().info(f"Reached Point 1 ({self.p1_x:.1f}, {self.p1_y:.1f})! Beginning descent...")
                self.set_state('LAND_P1')

        # ---------------------------------------------------------
        # STATE 3: LAND AT POINT 1
        # ---------------------------------------------------------
        elif self.state == 'LAND_P1':
            # Hold horizontal position while descending
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.p1_x, self.p1_y, self.curr_z)
            cmd.linear.z = self.descent_speed

            # Detect ground contact (resting height ~ 0.15 - 0.20 m)
            if self.curr_z <= self.ground_z + 0.06 or t > 8.0:
                cmd = Twist() # Zero out velocities
                self.get_logger().info("Touchdown at Point 1. Waiting 2 seconds on the ground...")
                self.set_state('WAIT_P1')

        # ---------------------------------------------------------
        # STATE 4: WAIT 2 SECONDS ON GROUND AT POINT 1
        # ---------------------------------------------------------
        elif self.state == 'WAIT_P1':
            cmd = Twist() # Keep motors idle / zero command
            if t >= self.wait_duration:
                self.get_logger().info("Wait complete at Point 1! Taking off for Point 2...")
                self.set_state('TAKEOFF_2')

        # ---------------------------------------------------------
        # STATE 5: TAKEOFF AGAIN TO CRUISE ALTITUDE
        # ---------------------------------------------------------
        elif self.state == 'TAKEOFF_2':
            target_z = self.ground_z + self.flight_alt
            if self.curr_z < target_z - 0.15:
                cmd.linear.z = self.climb_speed
            else:
                self.set_state('FLY_P2')

        # ---------------------------------------------------------
        # STATE 6: FLY TO POINT 2 (e.g., Target Zone [8.0, -8.0])
        # ---------------------------------------------------------
        elif self.state == 'FLY_P2':
            target_z = self.ground_z + self.flight_alt
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.p2_x, self.p2_y, target_z)
            if dist_h < 0.35:
                self.get_logger().info(f"Reached Point 2 ({self.p2_x:.1f}, {self.p2_y:.1f})! Beginning descent...")
                self.set_state('LAND_P2')

        # ---------------------------------------------------------
        # STATE 7: LAND AT POINT 2
        # ---------------------------------------------------------
        elif self.state == 'LAND_P2':
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.p2_x, self.p2_y, self.curr_z)
            cmd.linear.z = self.descent_speed

            if self.curr_z <= self.ground_z + 0.06 or t > 8.0:
                cmd = Twist()
                self.get_logger().info("Touchdown at Point 2. Waiting 2 seconds on the ground...")
                self.set_state('WAIT_P2')

        # ---------------------------------------------------------
        # STATE 8: WAIT 2 SECONDS ON GROUND AT POINT 2
        # ---------------------------------------------------------
        elif self.state == 'WAIT_P2':
            cmd = Twist()
            if t >= self.wait_duration:
                self.get_logger().info("Wait complete at Point 2! Taking off to Return Home...")
                self.set_state('TAKEOFF_3')

        # ---------------------------------------------------------
        # STATE 9: TAKEOFF AGAIN TO CRUISE ALTITUDE
        # ---------------------------------------------------------
        elif self.state == 'TAKEOFF_3':
            target_z = self.ground_z + self.flight_alt
            if self.curr_z < target_z - 0.15:
                cmd.linear.z = self.climb_speed
            else:
                self.set_state('RETURN_HOME')

        # ---------------------------------------------------------
        # STATE 10: RETURN HOME (Pad A [0.0, 0.0])
        # ---------------------------------------------------------
        elif self.state == 'RETURN_HOME':
            target_z = self.ground_z + self.flight_alt
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.home_x, self.home_y, target_z)
            if dist_h < 0.25:
                self.get_logger().info("Aligned above Launch Pad A. Beginning final landing...")
                self.set_state('FINAL_LAND')

        # ---------------------------------------------------------
        # STATE 11: FINAL TOUCHDOWN LANDING ON PAD A
        # ---------------------------------------------------------
        elif self.state == 'FINAL_LAND':
            cmd, dist_h, dist_z = self.compute_waypoint_velocity(self.home_x, self.home_y, self.curr_z)
            cmd.linear.z = self.descent_speed

            if self.curr_z <= self.ground_z + 0.06 or t > 8.0:
                cmd = Twist()
                self.get_logger().info("=====================================================")
                self.get_logger().info(" 🎉 MISSION ACCOMPLISHED! Safely landed back on Pad A.")
                self.get_logger().info("=====================================================")
                self.set_state('COMPLETE')

        # ---------------------------------------------------------
        # STATE 12: COMPLETE
        # ---------------------------------------------------------
        elif self.state == 'COMPLETE':
            cmd = Twist() # Hold stationary

        # Publish velocity command
        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = WaypointMissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist()) # Zero velocity on exit
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

