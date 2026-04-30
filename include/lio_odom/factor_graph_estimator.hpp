#pragma once

#include <memory>

#include "lio_odom/estimator_base.hpp"

namespace lio_odom {

/// Phase 2 estimator: GTSAM sliding-window factor graph.
/// IMU pre-integration factors + wall-match between-factors. iSAM2 backend.
/// Implementation is hidden (pImpl) to keep GTSAM out of this header.
class FactorGraphEstimator : public EstimatorBase {
 public:
  struct Params {
    int window_size{10};
    double sigma_gyro{0.005};       // rad/s; for the IMU-yaw factor noise
    double imu_xy_loose_sigma{100.0}; // m; effectively unconstrained xy on IMU factor
    double sigma_bias_prior{1e-3};  // rad/s; std-dev of the bias prior
    int bias_init_keyframes{20};    // # keyframes for initial bias estimate

    // Walls-as-landmarks (item 3 in next_steps.md).
    bool use_wall_landmarks{false};
    double wall_assoc_angle_gate_rad{0.17};   // ~10°
    double wall_assoc_dist_gate_m{0.30};
    double sigma_wall_obs_yaw_rad{0.02};      // ~1.1°
    double sigma_wall_obs_d_m{0.05};          // 5 cm
    double sigma_wall_prior_yaw_rad{1.0};     // weak prior on first sighting
    double sigma_wall_prior_d_m{10.0};
  };

  explicit FactorGraphEstimator(const Params& p);
  ~FactorGraphEstimator() override;

  void integrateImu(const ImuSample& imu) override;
  void updateWallMatch(const Pose2D& delta,
                       const Eigen::Matrix3d& cov,
                       double t) override;
  Pose2D currentPose() const override;
  double currentTime() const override;
  Pose2D predictedDelta() const override;
  Pose2D refPose() const override;
  void addWallObservations(const std::vector<Wall>& walls_sensor,
                           double t) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lio_odom
