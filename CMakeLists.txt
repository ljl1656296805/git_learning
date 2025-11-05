cmake_minimum_required(VERSION 3.0.2)
project(object_tracking)

add_compile_options(-std=c++14 -O3 -Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  nav_msgs
  visualization_msgs
  tf
  tf2
  tf2_ros
  pcl_ros
  pcl_conversions
  object_tracking_msgs        # ← 只“用”消息，不在本包生成
)

find_package(Eigen3 REQUIRED)
# 如果你的源码里直接用到 PCL 类型，建议也找一下 PCL（保险）
find_package(PCL REQUIRED COMPONENTS common io)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    std_msgs
    sensor_msgs
    nav_msgs
    visualization_msgs
    tf
    tf2
    tf2_ros
    pcl_ros
    pcl_conversions
    object_tracking_msgs
  DEPENDS Eigen3
  INCLUDE_DIRS include
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_executable(obj_track_node
  src/obj_track_node.cpp
  src/imm_ukf_jpda.cpp
  src/ukf.cpp
  src/pda_ekf_gp_tracker.cpp
)

add_dependencies(obj_track_node ${catkin_EXPORTED_TARGETS})
target_link_libraries(obj_track_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)
