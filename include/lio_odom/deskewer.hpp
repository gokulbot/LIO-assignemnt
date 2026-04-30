#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <deque>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// IMU-aided motion compensation for a single LiDAR sweep.
///
/// Livox scans are non-repetitive and span tens of ms — points within one
/// PointCloud2 message are at different sensor poses. This module rolls each
/// point back to the message timestamp using IMU yaw integration over the
/// scan window.
///
/// Usage:
///   1. Push every IMU sample into the buffer with `pushImu`.
///   2. For each LiDAR scan, call `deskew(cloud, t_scan, dt_per_point)`.
///
/// `dt_per_point` lets the caller specify how the per-point time offset is
/// derived: if Livox per-point t fields are available, pass them in directly
/// (overload TBD on Day 1); else assume linear interpolation across the sweep.
class Deskewer {
 public:
  struct Params {
    double sweep_duration{0.04};   // seconds; default ~26 Hz
    int imu_buffer_size{500};      // samples; sliding window
  };

  explicit Deskewer(const Params& p);

  void pushImu(const ImuSample& imu);

  /// Apply yaw-only de-skew (sufficient for 2D walls). Returns a new cloud.
  /// Falls through (returns input) if IMU buffer doesn't cover the sweep.
  pcl::PointCloud<pcl::PointXYZ>::Ptr deskew(
      const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& in,
      double t_scan_end) const;

 private:
  Params params_;
  std::deque<ImuSample> imu_buf_;
};

}  // namespace lio_odom
