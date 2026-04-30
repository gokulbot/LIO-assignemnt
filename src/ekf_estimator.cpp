#include "lio_odom/ekf_estimator.hpp"

#include <cmath>

namespace lio_odom {

// Loosely-coupled EKF for indoor 2D wall-feature LIO.
//
// State: [x, y, yaw, b_g]
// Predict: yaw integrates from gyro_z; xy untouched (no IMU-translation trust).
// Update (wall match):
//   - xy: DIRECT COMPOSITION (no Kalman). Preserves ATE; the wall measurement
//     is treated as the truth for xy because the matcher's internal LS already
//     weighed correspondences.
//   - yaw: replaced by wall-match-corrected value (ref.yaw + delta.yaw).
//   - bias: complementary-filter step from the discrepancy between
//     IMU-integrated yaw and wall-match yaw over the inter-scan interval.
//
// A "tight" EKF (full Kalman update on xy) was tried but exhibited unstable
// gain dynamics on this dataset (P collapses to a small R after first update,
// then grows from process noise; net effect is ~1% per-scan loss that compounds
// over the 2200-scan trajectory and produces over/undershoot in the plot).

EkfEstimator::EkfEstimator(const Params& p) : params_(p) {
  P_ = Eigen::Matrix4d::Identity() * 0.01;
  P_(3, 3) = params_.initial_bias_var;
}

void EkfEstimator::integrateImu(const ImuSample& imu) {
  if (!have_t_) {
    t_ = imu.t;
    have_t_ = true;
    return;
  }
  const double dt = imu.t - t_;
  if (dt <= 0.0 || dt > 0.5) {
    t_ = imu.t;
    return;
  }

  // Predict yaw — gyro-z minus bias estimate.
  const double gyro_z_corrected = imu.gyro.z() - state_(3);
  state_(2) = wrapAngle(state_(2) + gyro_z_corrected * dt);

  // Track average |gyro_z| over the inter-scan interval for adaptive trust.
  sum_abs_gyro_z_ += std::abs(gyro_z_corrected);
  ++n_imu_samples_since_ref_;

  // Predict covariance (used only for yaw / bias diagnostics, not for xy update).
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(2, 3) = -dt;
  P_ = F * P_ * F.transpose();
  P_(2, 2) += params_.sigma_gyro * params_.sigma_gyro * dt;
  P_(3, 3) += params_.sigma_gyro_bias * params_.sigma_gyro_bias * dt;

  t_ = imu.t;
}

void EkfEstimator::updateWallMatch(const Pose2D& delta,
                                   const Eigen::Matrix3d& /*cov*/,
                                   double t) {
  // First wall match: just establish the anchor.
  if (!have_ref_) {
    ref_pose_ = state_.head<3>();
    t_ref_ = t;
    have_ref_ = true;
    t_ = t;
    return;
  }

  // -------- xy: direct composition ----------------------------------------
  const double c = std::cos(ref_pose_(2));
  const double s = std::sin(ref_pose_(2));
  state_(0) = ref_pose_(0) + c * delta.x - s * delta.y;
  state_(1) = ref_pose_(1) + s * delta.x + c * delta.y;

  // -------- yaw + bias correction -----------------------------------------
  // The IMU has been integrating yaw since the previous wall match. Compare:
  //   imu_drift = state.yaw - ref.yaw   (what IMU thinks happened)
  //   wall_drift = delta.yaw            (what wall matcher says happened)
  // Discrepancy → bias error.
  const double imu_drift  = wrapAngle(state_(2) - ref_pose_(2));
  const double wall_drift = wrapAngle(delta.yaw);
  const double yaw_err    = wrapAngle(imu_drift - wall_drift);

  // Inter-scan interval. Used to convert yaw error → bias rate.
  const double dt_total = std::max(1e-3, t - t_ref_);
  // Small complementary-filter step on bias (Kalman-style would need a
  // measurement model that depends on bias; for indoor walking and a short
  // 85s trajectory this is sufficient).
  const double alpha_bias = 0.05;
  state_(3) += alpha_bias * yaw_err / dt_total;

  // Adaptive IMU-yaw trust: blend wall-corrected yaw with IMU-integrated yaw
  // based on the average rotation rate over this interval. At low rotation
  // rates (≤ threshold) the wall match is fully trusted; at high rates the
  // IMU contributes up to imu_trust_max. Avoids the wall-matcher's known
  // under-shoot during sharp turns (visible at t≈28s in this dataset).
  const double yaw_from_wall = wrapAngle(ref_pose_(2) + delta.yaw);
  const double yaw_from_imu  = state_(2);   // post-IMU integration

  const double avg_abs_gyro = (n_imu_samples_since_ref_ > 0)
      ? sum_abs_gyro_z_ / static_cast<double>(n_imu_samples_since_ref_)
      : 0.0;
  const double w_imu = std::min(
      params_.imu_trust_max,
      avg_abs_gyro / std::max(1e-6, params_.imu_trust_threshold));

  // Wrap-aware blend: rotate "extra" toward IMU by w_imu.
  const double diff = wrapAngle(yaw_from_imu - yaw_from_wall);
  state_(2) = wrapAngle(yaw_from_wall + w_imu * diff);

  // Reset accumulators for the next interval.
  sum_abs_gyro_z_ = 0.0;
  n_imu_samples_since_ref_ = 0;

  // Re-anchor for the next interval.
  ref_pose_ = state_.head<3>();
  t_ref_ = t;
  t_ = t;
}

Pose2D EkfEstimator::currentPose() const {
  return {state_(0), state_(1), state_(2)};
}

double EkfEstimator::currentTime() const { return t_; }
double EkfEstimator::gyroBias() const { return state_(3); }

Pose2D EkfEstimator::predictedDelta() const {
  if (!have_ref_) return Pose2D::identity();
  const double c = std::cos(ref_pose_(2));
  const double s = std::sin(ref_pose_(2));
  const double dx = state_(0) - ref_pose_(0);
  const double dy = state_(1) - ref_pose_(1);
  Pose2D out;
  out.x   =  c * dx + s * dy;
  out.y   = -s * dx + c * dy;
  out.yaw = wrapAngle(state_(2) - ref_pose_(2));
  return out;
}

Pose2D EkfEstimator::refPose() const {
  if (!have_ref_) return currentPose();
  return {ref_pose_(0), ref_pose_(1), ref_pose_(2)};
}

}  // namespace lio_odom
