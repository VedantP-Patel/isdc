cmake_minimum_required(VERSION 3.10)
project(uav_telemetry)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(mavros_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

add_executable(talker src/altitude_pub.cpp)
target_link_libraries(talker PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(altitude_pub src/altitude_pub.cpp)
target_link_libraries(altitude_pub PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(listener src/altitude_sub.cpp)
target_link_libraries(listener PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(altitude_sub src/altitude_sub.cpp)
target_link_libraries(altitude_sub PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(gps_pub src/gps_pub.cpp)
target_link_libraries(gps_pub PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(batt_volt_pub src/batt_volt_pub.cpp)
target_link_libraries(batt_volt_pub PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(batt_volt_sub src/batt_volt_sub.cpp)
target_link_libraries(batt_volt_sub PUBLIC rclcpp::rclcpp std_msgs::std_msgs)

add_executable(mission_1 src/mission_1.cpp)
target_link_libraries(mission_1 PUBLIC 
  rclcpp::rclcpp 
  std_msgs::std_msgs 
  sensor_msgs::sensor_msgs 
  mavros_msgs::mavros_msgs
)

add_executable(telemetry_adapter src/telemetry_adapter.cpp)
target_link_libraries(telemetry_adapter PUBLIC 
  rclcpp::rclcpp 
  std_msgs::std_msgs 
  sensor_msgs::sensor_msgs 
  nav_msgs::nav_msgs 
  mavros_msgs::mavros_msgs
)

add_executable(waypoint_mission src/waypoint_mission.cpp)
target_link_libraries(waypoint_mission PUBLIC 
  rclcpp::rclcpp 
  geometry_msgs::geometry_msgs
  nav_msgs::nav_msgs
)

install(TARGETS
  talker
  altitude_pub
  listener
  altitude_sub
  gps_pub
  batt_volt_pub
  batt_volt_sub
  mission_1
  telemetry_adapter
  waypoint_mission
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch models worlds config scripts
  DESTINATION share/${PROJECT_NAME})

ament_package()