from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='uav_telemetry',
            executable='altitude_pub',
            name='altitude_publisher',
            output='screen'
        ),
        Node(
            package='uav_telemetry',
            executable='altitude_sub',
            name='altitude_subscriber',
            output='screen'
        ),
    ])
