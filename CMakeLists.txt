cmake_minimum_required(VERSION 3.16)
project(lio_odom)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --- ROS 2 / ament dependencies ---
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)

# --- Algorithm libraries ---
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io filters segmentation registration sample_consensus)
find_package(GTSAM REQUIRED)

# --- Rerun C++ SDK via FetchContent ---
include(FetchContent)
FetchContent_Declare(
  rerun_sdk
  URL https://github.com/rerun-io/rerun/releases/download/0.31.3/rerun_cpp_sdk.zip
)
FetchContent_MakeAvailable(rerun_sdk)

# --- Algorithm library (rclcpp-free) ---
add_library(${PROJECT_NAME}_lib
  src/deskewer.cpp
  src/preprocessor.cpp
  src/wall_extractor.cpp
  src/wall_matcher.cpp
  src/local_map.cpp
  src/imu_integrator.cpp
  src/ekf_estimator.cpp
  src/factor_graph_estimator.cpp
  src/csv_writer.cpp
  src/viz.cpp
)
target_include_directories(${PROJECT_NAME}_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)
target_link_libraries(${PROJECT_NAME}_lib PUBLIC
  Eigen3::Eigen
  ${PCL_LIBRARIES}
  gtsam
  rerun_sdk
)

# --- Node executable ---
add_executable(odom_node src/odometry_node.cpp)
target_link_libraries(odom_node ${PROJECT_NAME}_lib)
ament_target_dependencies(odom_node
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_eigen
  pcl_ros
  pcl_conversions
)

# --- Install ---
install(TARGETS ${PROJECT_NAME}_lib
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
)
install(TARGETS odom_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

# --- Tests ---
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_types test/test_types.cpp)
  target_link_libraries(test_types ${PROJECT_NAME}_lib)

  ament_add_gtest(test_deskewer test/test_deskewer.cpp)
  target_link_libraries(test_deskewer ${PROJECT_NAME}_lib)

  # test_wall_matcher tested the closed-form 2D-line matcher API (vector<Wall>);
  # the matcher is now point-to-plane ICP on PointCloud inputs. New tests TBD.
  # ament_add_gtest(test_wall_matcher test/test_wall_matcher.cpp)
  # target_link_libraries(test_wall_matcher ${PROJECT_NAME}_lib)
endif()

ament_package()
