import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    p1_x_arg = DeclareLaunchArgument('p1_x', default_value='5.0', description='Point 1 X coordinate')
    p1_y_arg = DeclareLaunchArgument('p1_y', default_value='0.0', description='Point 1 Y coordinate')
    p2_x_arg = DeclareLaunchArgument('p2_x', default_value='8.0', description='Point 2 X coordinate')
    p2_y_arg = DeclareLaunchArgument('p2_y', default_value='-8.0', description='Point 2 Y coordinate')
    alt_arg = DeclareLaunchArgument('flight_alt', default_value='2.0', description='Cruise flight altitude (m)')
    wait_arg = DeclareLaunchArgument('wait_duration', default_value='2.0', description='Pause duration on ground (s)')

    mission_node = Node(
        package='uav_telemetry',
        executable='waypoint_mission.py',
        name='waypoint_mission',
        parameters=[{
            'p1_x': LaunchConfiguration('p1_x'),
            'p1_y': LaunchConfiguration('p1_y'),
            'p2_x': LaunchConfiguration('p2_x'),
            'p2_y': LaunchConfiguration('p2_y'),
            'flight_alt': LaunchConfiguration('flight_alt'),
            'wait_duration': LaunchConfiguration('wait_duration'),
        }],
        output='screen'
    )

    return LaunchDescription([
        p1_x_arg,
        p1_y_arg,
        p2_x_arg,
        p2_y_arg,
        alt_arg,
        wait_arg,
        mission_node
    ])

