#pragma once

#include <Eigen/Core>

#include "lio_odom/estimator_base.hpp"

namespace lio_odom {

/// Phase 1 estimator: tightly-coupled EKF with state [x, y, yaw, b_g].
///   - IMU predict: gyro-z drives yaw; translation stays put (no accel integration).
///   - Wall-match update: relative SE(2) measurement.
class EkfEstimator : public EstimatorBase {
 public:
  struct Params {
    double sigma_gyro{0.005};        // rad/s; gyro process noise std
    double sigma_gyro_bias{1e-5};    // rad/s/sqrt(s); bias random walk
    double sigma_xy_process{0.05};   // m/sqrt(s); xy random walk between updates
    double initial_bias_var{1e-4};
    // Adaptive IMU-yaw trust. When the average |gyro_z| since the last wall
    // match is below `imu_trust_threshold`, the wall match is fully trusted
    // (current behavior). Above the threshold, IMU yaw gets weight up to
    // `imu_trust_max`. Helps when wall_matcher under-shoots during fast turns.
    double imu_trust_threshold{0.17};  // rad/s (~10°/s)
    double imu_trust_max{0.7};
  };

  explicit EkfEstimator(const Params& p);

  void integrateImu(const ImuSample& imu) override;
  void updateWallMatch(const Pose2D& delta,
                       const Eigen::Matrix3d& cov,
                       double t) override;
  Pose2D currentPose() const override;
  double currentTime() const override;
  double gyroBias() const override;
  Pose2D predictedDelta() const override;
  Pose2D refPose() const override;

 private:
  Params params_;
  // State: [x, y, yaw, b_g]
  Eigen::Vector4d state_{Eigen::Vector4d::Zero()};
  Eigen::Matrix4d P_{Eigen::Matrix4d::Identity() * 0.01};
  // Pose at the last wall-match update (anchor for relative measurements).
  Eigen::Vector3d ref_pose_{Eigen::Vector3d::Zero()};
  double t_ref_{0.0};       // time of the last wall match
  bool have_ref_{false};
  double t_{0.0};
  bool have_t_{false};
  // Accumulators since last wall match — used for adaptive IMU-yaw trust.
  double sum_abs_gyro_z_{0.0};
  int n_imu_samples_since_ref_{0};
};

}  // namespace lio_odom
