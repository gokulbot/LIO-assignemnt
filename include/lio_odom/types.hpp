#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <vector>

namespace lio_odom {

/// 2D pose: x, y in meters, yaw in radians.
struct Pose2D {
  double x{0.0};
  double y{0.0};
  double yaw{0.0};

  static Pose2D identity() { return {}; }

  Eigen::Matrix3d toMatrix() const {
    Eigen::Matrix3d T = Eigen::Matrix3d::Identity();
    const double c = std::cos(yaw), s = std::sin(yaw);
    T(0, 0) = c; T(0, 1) = -s; T(0, 2) = x;
    T(1, 0) = s; T(1, 1) =  c; T(1, 2) = y;
    return T;
  }

  static Pose2D fromMatrix(const Eigen::Matrix3d& T) {
    return {T(0, 2), T(1, 2), std::atan2(T(1, 0), T(0, 0))};
  }

  /// Compose: this * other. Applies `this` after `other`.
  Pose2D operator*(const Pose2D& other) const {
    return fromMatrix(toMatrix() * other.toMatrix());
  }

  Pose2D inverse() const { return fromMatrix(toMatrix().inverse()); }
};

/// 2D wall as an infinite line in Hessian form: normal . p = d.
/// `normal` is a unit 2D vector, `d` is the signed perpendicular distance from origin.
/// Endpoints are optional and used only for visualization / scoring.
struct Wall {
  Eigen::Vector2d normal{1.0, 0.0};   // unit normal
  double d{0.0};                      // signed distance from origin
  Eigen::Vector2d p_start{0.0, 0.0};  // optional segment endpoints
  Eigen::Vector2d p_end{0.0, 0.0};
  int inliers{0};

  /// Angle of the line direction (perpendicular to normal), in radians, in [-pi/2, pi/2].
  double angle() const {
    double a = std::atan2(normal.y(), normal.x()) - M_PI_2;
    while (a >  M_PI_2) a -= M_PI;
    while (a < -M_PI_2) a += M_PI;
    return a;
  }
};

/// One scan's worth of wall extraction output. Mode-agnostic.
/// The 2D pipeline populates `walls` and uses them directly for matching.
/// The 3D pipeline populates `wall_points` and uses those for ICP.
/// `walls` is also kept in 3D mode (for viz). `wall_points` is empty in 2D mode.
struct WallObservation {
  std::vector<Wall> walls;
  pcl::PointCloud<pcl::PointXYZ>::Ptr wall_points;
};

/// IMU sample. timestamps in seconds.
struct ImuSample {
  double t{0.0};
  Eigen::Vector3d gyro{0.0, 0.0, 0.0};   // rad/s, body frame (x, y, z)
  Eigen::Vector3d accel{0.0, 0.0, 0.0};  // m/s^2, body frame
};

/// Wrap an angle to [-pi, pi].
inline double wrapAngle(double a) {
  while (a >  M_PI) a -= 2 * M_PI;
  while (a < -M_PI) a += 2 * M_PI;
  return a;
}

}  // namespace lio_odom
