import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def launch_setup(context, *args, **kwargs):
    pkg_uav_telemetry = get_package_share_directory('uav_telemetry')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    models_path = os.path.join(pkg_uav_telemetry, 'models')
    world_path = os.path.join(pkg_uav_telemetry, 'worlds', 'drone_world.sdf')
    bridge_config_path = os.path.join(pkg_uav_telemetry, 'config', 'bridge.yaml')

    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    gz_flag = '-s -r' if headless else '-r'

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'{gz_flag} {world_path}'}.items(),
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen'
    )

    telemetry_adapter = Node(
        package='uav_telemetry',
        executable='telemetry_adapter',
        output='screen'
    )

    return [gz_sim, bridge, telemetry_adapter]

def generate_launch_description():
    pkg_uav_telemetry = get_package_share_directory('uav_telemetry')
    models_path = os.path.join(pkg_uav_telemetry, 'models')

    gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=[models_path, ':' + os.environ.get('GZ_SIM_RESOURCE_PATH', '')]
    )
    sdf_path = SetEnvironmentVariable(
        name='SDF_PATH',
        value=[models_path, ':' + os.environ.get('SDF_PATH', '')]
    )

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo in headless mode without GUI (true/false)'
    )

    return LaunchDescription([
        gz_resource_path,
        sdf_path,
        headless_arg,
        OpaqueFunction(function=launch_setup),
    ])