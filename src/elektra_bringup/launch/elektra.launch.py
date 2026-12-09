from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition
import xacro
import os
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share_dir = get_package_share_directory('ebot_description')
    bringup_share = get_package_share_directory('elektra_bringup')
    slam_toolbox_share = get_package_share_directory('slam_toolbox')

    xacro_file = os.path.join(share_dir, 'urdf', 'ebot.xacro')
    robot_description_config = xacro.process_file(xacro_file)
    robot_urdf = robot_description_config.toxml()

    rviz_config_file = os.path.join(share_dir, 'config', 'display.rviz')
    elektra_slam_yaml = os.path.join(bringup_share, 'config', 'elektra_slam.yaml')

    gui_arg = DeclareLaunchArgument(
        name='gui',
        default_value='True'
    )

    show_gui = LaunchConfiguration('gui')

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[
            {'robot_description': robot_urdf}
        ]
    )

    joint_state_publisher_node = Node(
        condition=UnlessCondition(show_gui),
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen'
    )

    laptop_listener_node = Node(
        package='elektra_navigation',
        executable='laptop_listener',
        name='laptop_listener',
        output='screen'
    )

    loop_closure_node = Node(
        package='elektra_navigation',
        executable='loop_closure_watcher',
        name='loop_closure_watcher',
        output='screen',
        parameters=[{
            'loop_radius' : 1.0,
            'min_chain' : 3,
        }]
            
    )

    weed_detector_node = Node(
        package='elektra_navigation',
        executable='weed_detector',
        name='weed_detector',
        output='screen'
    )


    slam_toolbox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(slam_toolbox_share, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'slam_params_file': elektra_slam_yaml,
            'use_sim_time': 'false',
        }.items()
    )

    return LaunchDescription([
        gui_arg,
        robot_state_publisher_node,
        joint_state_publisher_node,
        rviz_node,
        laptop_listener_node,
        loop_closure_node,
        weed_detector_node,
        slam_toolbox_launch
    ])