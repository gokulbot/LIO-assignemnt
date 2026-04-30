#pragma once

#include "lio_odom/types.hpp"

namespace lio_odom {

/// 2D-simplified IMU integration. We only integrate gyro-z for yaw and track its bias.
/// Translation is left to LiDAR (accel double-integration drifts too fast indoors).
class ImuIntegrator {
 public:
  ImuIntegrator() = default;

  /// Reset state. Call once at startup with initial yaw / bias / time.
  void reset(double yaw0 = 0.0, double bias0 = 0.0, double t0 = 0.0);

  /// Integrate one IMU sample. No-op for the first sample (sets t0).
  void integrate(const ImuSample& imu);

  double yaw() const { return yaw_; }
  double bias() const { return bias_; }
  double time() const { return t_; }

  void setBias(double b) { bias_ = b; }
  void setYaw(double y) { yaw_ = y; }

 private:
  double yaw_{0.0};
  double bias_{0.0};   // gyro-z bias (rad/s)
  double t_{0.0};
  bool have_t_{false};
};

}  // namespace lio_odom
