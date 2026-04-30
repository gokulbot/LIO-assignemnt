#pragma once

#include <Eigen/Core>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// Common interface for the fusion backend.
/// Phase 1 implements this with an EKF; Phase 2 with a sliding-window factor graph.
/// The node owns std::unique_ptr<EstimatorBase> and selects the impl by ROS param.
class EstimatorBase {
 public:
  virtual ~EstimatorBase() = default;

  /// Process an IMU sample. Should be called for every IMU msg in time order.
  /// Backend uses this for prediction (EKF) or pre-integration (factor graph).
  virtual void integrateImu(const ImuSample& imu) = 0;

  /// Apply a relative pose measurement from wall matching.
  /// `delta` is the relative SE(2) pose from the previous keyframe to time `t`.
  /// `cov` is the 3x3 covariance of `delta` in (x, y, yaw).
  virtual void updateWallMatch(const Pose2D& delta,
                               const Eigen::Matrix3d& cov,
                               double t) = 0;

  /// Best current pose estimate.
  virtual Pose2D currentPose() const = 0;

  /// Timestamp of the current pose estimate (seconds).
  virtual double currentTime() const = 0;

  /// Optional: current gyro-z bias (for diagnostics / Rerun).
  virtual double gyroBias() const { return 0.0; }

  /// Predicted relative motion since the last wall-match update.
  /// The node uses this as the initial_guess for the next wall_matcher call.
  /// Default: identity (override in concrete estimators).
  virtual Pose2D predictedDelta() const { return Pose2D::identity(); }

  /// Pose at the last wall-match update — the "anchor" for the next relative
  /// measurement. The node uses this when transforming local_map walls into
  /// the previous keyframe's frame for scan-to-local-map matching.
  /// Default: current pose (good first approximation).
  virtual Pose2D refPose() const { return currentPose(); }

  /// Optional: ingest the walls observed at the latest scan as per-wall
  /// observations (for landmark-style backends). Default: no-op (EKF / pose-
  /// graph backends ignore this; only FactorGraphEstimator with landmarks on
  /// uses it).
  virtual void addWallObservations(const std::vector<Wall>& /*walls_sensor*/,
                                   double /*t*/) {}
};

}  // namespace lio_odom
