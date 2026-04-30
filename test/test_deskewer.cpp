// Tests for Deskewer.
//
// Note: until deskewer.cpp is filled in (Day 1 work), the deskew() method is a
// passthrough — these tests document the *intended* behavior. KnownRotation*,
// BiasSubtraction will fail. ZeroRotation*, EmptyCloud, ImuBufferEmpty pass
// trivially because passthrough satisfies them.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lio_odom/deskewer.hpp"

using lio_odom::Deskewer;
using lio_odom::ImuSample;

namespace {

// Build an IMU buffer of constant gyro_z over [t_start, t_end] at given rate.
void pushConstantGyroZ(Deskewer& d, double t_start, double t_end,
                       double gyro_z, double rate_hz = 200.0) {
  const double dt = 1.0 / rate_hz;
  for (double t = t_start; t <= t_end + 1e-9; t += dt) {
    ImuSample s;
    s.t = t;
    s.gyro = {0.0, 0.0, gyro_z};
    d.pushImu(s);
  }
}

// Synthesize a "skewed" cloud: a single world point at (R, 0) in world frame,
// observed at multiple times t_i ∈ [t_msg - sweep, t_msg]. At each t_i the
// sensor has yaw = ω·(t_i - t_start). The point in sensor frame at t_i is
// R(-yaw(t_i)) · (R, 0). When the de-skewer applies its correction these
// should all collapse back to the t_msg-frame representation.
pcl::PointCloud<pcl::PointXYZ>::Ptr makeSkewedCloud(double world_R,
                                                    double t_msg,
                                                    double sweep,
                                                    double omega,
                                                    int n_points = 10) {
  auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  cloud->reserve(n_points);
  for (int i = 0; i < n_points; ++i) {
    const double t_i = t_msg - sweep + (sweep * i) / (n_points - 1);
    const double yaw_i = omega * (t_i - (t_msg - sweep));   // sensor yaw at t_i
    // World point (R, 0) seen in sensor frame at t_i = R(-yaw_i) · (R, 0)
    pcl::PointXYZ p;
    p.x = static_cast<float>(world_R * std::cos(-yaw_i));
    p.y = static_cast<float>(world_R * std::sin(-yaw_i));
    p.z = 0.0f;
    cloud->points.push_back(p);
  }
  cloud->width = static_cast<uint32_t>(cloud->points.size());
  cloud->height = 1;
  return cloud;
}

}  // namespace

TEST(Deskewer, ZeroRotationIsNoOp) {
  Deskewer::Params p;
  p.sweep_duration = 0.04;
  Deskewer d(p);

  const double t_msg = 100.0;
  pushConstantGyroZ(d, t_msg - 0.5, t_msg, /*gyro_z=*/0.0);

  auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  cloud->points.push_back({1.0f, 2.0f, 0.0f});
  cloud->points.push_back({3.0f, 4.0f, 0.0f});

  auto out = d.deskew(cloud, t_msg);
  ASSERT_NE(out, nullptr);
  ASSERT_EQ(out->size(), cloud->size());
  for (size_t i = 0; i < cloud->size(); ++i) {
    EXPECT_NEAR(out->points[i].x, cloud->points[i].x, 1e-5);
    EXPECT_NEAR(out->points[i].y, cloud->points[i].y, 1e-5);
  }
}

TEST(Deskewer, EmptyCloudReturnsEmpty) {
  Deskewer d({});
  auto in = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  auto out = d.deskew(in, 100.0);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(out->size(), 0u);
}

TEST(Deskewer, ImuBufferEmptyFallsThroughToPassthrough) {
  Deskewer d({});
  auto in = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  in->points.push_back({1.0f, 0.0f, 0.0f});
  auto out = d.deskew(in, 100.0);
  ASSERT_NE(out, nullptr);
  ASSERT_EQ(out->size(), 1u);
  // No IMU → no de-skew possible, output equals input.
  EXPECT_NEAR(out->points[0].x, 1.0f, 1e-5);
  EXPECT_NEAR(out->points[0].y, 0.0f, 1e-5);
}

// EXPECTED TO FAIL until Day-1 implementation lands.
TEST(Deskewer, KnownRotationRecovery) {
  Deskewer::Params p;
  p.sweep_duration = 0.04;
  Deskewer d(p);

  const double t_msg = 100.0;
  const double sweep = 0.04;
  const double omega = 1.0;       // 1 rad/s
  const double world_R = 5.0;

  pushConstantGyroZ(d, t_msg - 0.2, t_msg, omega);

  auto skewed = makeSkewedCloud(world_R, t_msg, sweep, omega, /*n_points=*/10);
  auto deskewed = d.deskew(skewed, t_msg);

  // After de-skew, every point should land at the same place — the world
  // point represented in the sensor frame at t_msg, which is
  // (R · cos(-omega·sweep), R · sin(-omega·sweep)) = R(-omega·sweep)·(R,0).
  const double yaw_at_msg = omega * sweep;
  const double expected_x = world_R * std::cos(-yaw_at_msg);
  const double expected_y = world_R * std::sin(-yaw_at_msg);

  ASSERT_EQ(deskewed->size(), skewed->size());
  for (const auto& pt : deskewed->points) {
    EXPECT_NEAR(pt.x, expected_x, 1e-3);
    EXPECT_NEAR(pt.y, expected_y, 1e-3);
  }
}

// EXPECTED TO FAIL until Day-1 implementation handles bias.
TEST(Deskewer, BiasSubtraction) {
  // If gyro_z reading equals the bias, the *true* rotation rate is zero and
  // de-skew should be a no-op. (When implementation supports a bias param,
  // wire it in here. For now: skip if API doesn't expose bias.)
  GTEST_SKIP() << "Pending Deskewer bias-handling API; revisit once Day-1 impl lands.";
}
