#!/usr/bin/env python3
"""
Autonomous Flight Demonstration Script for UAV Telemetry Arena.
Flies through the arena, hovers, drops payload over the target zone, and lands on Pad B.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from mavros_msgs.srv import CommandLong
import time
import math

class AutoFlightNode(Node):
    def __init__(self):
        super().__init__('auto_flight_node')
        
        self.cmd_pub = self.create_publisher(Twist, '/drone/cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, '/drone/odometry', self.odom_callback, 10)
        self.payload_client = self.create_client(CommandLong, '/mavros/cmd/command')

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        self.odom_received = False
        
        self.timer = self.create_timer(0.05, self.control_loop) # 20 Hz control loop
        self.state = 'INIT'
        self.state_start_time = self.get_clock().now().nanoseconds / 1e9

        self.get_logger().info("Autonomous Flight Controller Initialized. Waiting for odometry...")

    def odom_callback(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        self.current_z = msg.pose.pose.position.z
        self.odom_received = True

    def set_state(self, new_state: str):
        self.state = new_state
        self.state_start_time = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(f"==> Transitioned to State: {new_state} (pos: x={self.current_x:.2f}, y={self.current_y:.2f}, z={self.current_z:.2f})")

    def time_in_state(self) -> float:
        return (self.get_clock().now().nanoseconds / 1e9) - self.state_start_time

    def deploy_payload(self):
        if self.payload_client.service_is_ready():
            req = CommandLong.Request()
            req.command = 183 # MAV_CMD_DO_SET_SERVO
            req.param1 = 9.0  # Pin
            req.param2 = 2000.0 # PWM
            self.get_logger().info("Deploying AA Battery / Sensor payload over Target Zone!")
            self.payload_client.call_async(req)
        else:
            self.get_logger().warn("Payload service not available!")

    def control_loop(self):
        if not self.odom_received:
            return

        cmd = Twist()
        t = self.time_in_state()

        if self.state == 'INIT':
            if t > 1.0:
                self.set_state('TAKEOFF')

        elif self.state == 'TAKEOFF':
            # Climb to 2.5 meters
            if self.current_z < 2.5:
                cmd.linear.z = 1.0
            else:
                self.set_state('HOVER_1')

        elif self.state == 'HOVER_1':
            cmd.linear.z = 0.0 # Hover in place
            if t > 2.0:
                self.set_state('FLY_GATE_1')

        elif self.state == 'FLY_GATE_1':
            # Fly forward through Gate 1 (located at x=5.0, y=0.0)
            if self.current_x < 4.8:
                cmd.linear.x = 1.2
                # maintain altitude at 2.5m
                cmd.linear.z = 0.5 * (2.5 - self.current_z)
            else:
                self.set_state('TURN_TO_TARGET')

        elif self.state == 'TURN_TO_TARGET':
            # Yaw right toward Payload Drop Zone at (8.0, -8.0)
            if t < 2.0:
                cmd.angular.z = -0.8
                cmd.linear.z = 0.5 * (2.5 - self.current_z)
            else:
                self.set_state('FLY_TO_TARGET')

        elif self.state == 'FLY_TO_TARGET':
            # Fly towards target zone (x ~ 8.0, y ~ -8.0)
            dx = 8.0 - self.current_x
            dy = -8.0 - self.current_y
            dist = math.hypot(dx, dy)
            if dist > 1.0 and t < 8.0:
                cmd.linear.x = 1.0
                cmd.linear.z = 0.5 * (2.5 - self.current_z)
            else:
                self.deploy_payload()
                self.set_state('HOVER_TARGET')

        elif self.state == 'HOVER_TARGET':
            cmd.linear.z = 0.0
            if t > 2.5:
                self.set_state('LAND')

        elif self.state == 'LAND':
            # Soft landing descent
            if self.current_z > 0.25:
                cmd.linear.z = -0.5
            else:
                self.get_logger().info("TOUCHDOWN! Flight mission complete.")
                self.set_state('DONE')

        elif self.state == 'DONE':
            cmd = Twist() # Zero command

        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = AutoFlightNode()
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

