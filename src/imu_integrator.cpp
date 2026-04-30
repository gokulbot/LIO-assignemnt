#include "lio_odom/imu_integrator.hpp"

namespace lio_odom {

void ImuIntegrator::reset(double yaw0, double bias0, double t0) {
  yaw_ = yaw0;
  bias_ = bias0;
  t_ = t0;
  have_t_ = (t0 > 0.0);
}

void ImuIntegrator::integrate(const ImuSample& imu) {
  if (!have_t_) {
    t_ = imu.t;
    have_t_ = true;
    return;
  }
  // TODO(day-2): consider trapezoidal integration / proper bias handling.
  const double dt = imu.t - t_;
  if (dt > 0.0 && dt < 0.5) {  // sanity: ignore dropouts
    yaw_ = wrapAngle(yaw_ + (imu.gyro.z() - bias_) * dt);
  }
  t_ = imu.t;
}

}  // namespace lio_odom
