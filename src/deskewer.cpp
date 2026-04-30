#include "lio_odom/deskewer.hpp"

#include <algorithm>
#include <cmath>

namespace lio_odom {

namespace {

// Trapezoidal integral of gyro_z over [t_a, t_b] using buffered samples.
// Linearly interpolates the value at the endpoints. Returns 0.0 if the
// buffer doesn't bracket the interval.
double integrateYaw(const std::deque<ImuSample>& buf,
                    double t_a, double t_b) {
  if (buf.empty() || t_a == t_b) return 0.0;
  if (t_a > t_b) return -integrateYaw(buf, t_b, t_a);
  if (t_b <= buf.front().t || t_a >= buf.back().t) return 0.0;

  auto sample_at = [&](double t) -> double {
    auto it = std::lower_bound(
        buf.begin(), buf.end(), t,
        [](const ImuSample& s, double tt) { return s.t < tt; });
    if (it == buf.begin()) return it->gyro.z();
    if (it == buf.end())   return buf.back().gyro.z();
    auto prev = std::prev(it);
    const double w = (t - prev->t) / (it->t - prev->t);
    return (1.0 - w) * prev->gyro.z() + w * it->gyro.z();
  };

  double sum = 0.0;
  double t_prev = t_a;
  double w_prev = sample_at(t_a);
  for (const auto& s : buf) {
    if (s.t <= t_a) continue;
    if (s.t >= t_b) break;
    sum += 0.5 * (w_prev + s.gyro.z()) * (s.t - t_prev);
    t_prev = s.t;
    w_prev = s.gyro.z();
  }
  // Final segment to t_b.
  const double w_b = sample_at(t_b);
  sum += 0.5 * (w_prev + w_b) * (t_b - t_prev);
  return sum;
}

}  // namespace

Deskewer::Deskewer(const Params& p) : params_(p) {}

void Deskewer::pushImu(const ImuSample& imu) {
  imu_buf_.push_back(imu);
  while (static_cast<int>(imu_buf_.size()) > params_.imu_buffer_size) {
    imu_buf_.pop_front();
  }
}

pcl::PointCloud<pcl::PointXYZ>::Ptr Deskewer::deskew(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& in,
    double t_scan_end) const {
  auto out = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  if (!in || in->empty()) {
    return out;
  }

  const double t_start = t_scan_end - params_.sweep_duration;

  // Need the IMU buffer to overlap the sweep window. integrateYaw extrapolates
  // safely at edges using the bracketing samples, so partial coverage is OK
  // — only a buffer that doesn't overlap the sweep at all forces passthrough.
  if (imu_buf_.empty() ||
      imu_buf_.back().t  < t_start ||
      imu_buf_.front().t > t_scan_end) {
    *out = *in;
    return out;
  }

  out->header = in->header;
  out->is_dense = in->is_dense;
  out->height = 1;
  out->reserve(in->size());

  const size_t n = in->size();
  for (size_t i = 0; i < n; ++i) {
    // Per-point timestamp: linear interpolation across the sweep window.
    // (Livox messages in this bag don't carry per-point time fields, so we
    // assume points were captured at uniform intervals across the sweep.)
    const double t_i = (n == 1)
        ? t_scan_end
        : t_start + params_.sweep_duration *
              (static_cast<double>(i) / static_cast<double>(n - 1));

    // Δθ_i = θ(t_scan_end) - θ(t_i) = ∫_{t_i}^{t_scan_end} ω_z(τ) dτ
    const double dtheta = integrateYaw(imu_buf_, t_i, t_scan_end);

    // Rotate point by R(-Δθ_i) to bring it into the t_scan_end frame.
    const double c = std::cos(dtheta);
    const double s = std::sin(dtheta);
    const auto& p = in->points[i];
    pcl::PointXYZ q;
    q.x = static_cast<float>(c * p.x + s * p.y);
    q.y = static_cast<float>(-s * p.x + c * p.y);
    q.z = p.z;
    out->points.push_back(q);
  }
  out->width = static_cast<uint32_t>(out->points.size());
  return out;
}

}  // namespace lio_odom
