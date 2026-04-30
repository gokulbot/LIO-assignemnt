#include <gtest/gtest.h>

#include "lio_odom/types.hpp"

using lio_odom::Pose2D;
using lio_odom::wrapAngle;

namespace {
constexpr double kEps = 1e-9;
}

TEST(Pose2D, IdentityIsZero) {
  const auto I = Pose2D::identity();
  EXPECT_NEAR(I.x, 0.0, kEps);
  EXPECT_NEAR(I.y, 0.0, kEps);
  EXPECT_NEAR(I.yaw, 0.0, kEps);
}

TEST(Pose2D, MatrixRoundTrip) {
  const Pose2D p{1.0, -2.0, 0.7};
  const auto T = p.toMatrix();
  const Pose2D q = Pose2D::fromMatrix(T);
  EXPECT_NEAR(q.x, p.x, 1e-12);
  EXPECT_NEAR(q.y, p.y, 1e-12);
  EXPECT_NEAR(q.yaw, p.yaw, 1e-12);
}

TEST(Pose2D, ComposeWithIdentityIsIdentity) {
  const Pose2D p{1.5, 2.5, 0.3};
  const auto I = Pose2D::identity();
  const Pose2D pi = p * I;
  const Pose2D ip = I * p;
  EXPECT_NEAR(pi.x, p.x, 1e-12);
  EXPECT_NEAR(pi.y, p.y, 1e-12);
  EXPECT_NEAR(pi.yaw, p.yaw, 1e-12);
  EXPECT_NEAR(ip.x, p.x, 1e-12);
  EXPECT_NEAR(ip.y, p.y, 1e-12);
  EXPECT_NEAR(ip.yaw, p.yaw, 1e-12);
}

TEST(Pose2D, InverseIsLeftAndRightInverse) {
  const Pose2D p{2.0, -3.0, 1.2};
  const auto pinv = p.inverse();
  const auto I1 = p * pinv;
  const auto I2 = pinv * p;
  for (auto* a : {&I1, &I2}) {
    EXPECT_NEAR(a->x, 0.0, 1e-9);
    EXPECT_NEAR(a->y, 0.0, 1e-9);
    EXPECT_NEAR(a->yaw, 0.0, 1e-9);
  }
}

TEST(Pose2D, ComposeAddsYaws) {
  const Pose2D a{0.0, 0.0, 0.5};
  const Pose2D b{0.0, 0.0, 0.3};
  const auto c = a * b;
  EXPECT_NEAR(c.yaw, 0.8, 1e-12);
}

TEST(Pose2D, ComposeRotatesTranslation) {
  // Rotate frame 90 deg, then translate (1, 0) — end up at (0, 1) in original frame.
  const Pose2D r{0.0, 0.0, M_PI_2};
  const Pose2D t{1.0, 0.0, 0.0};
  const auto rt = r * t;
  EXPECT_NEAR(rt.x, 0.0, 1e-12);
  EXPECT_NEAR(rt.y, 1.0, 1e-12);
  EXPECT_NEAR(rt.yaw, M_PI_2, 1e-12);
}

TEST(WrapAngle, BasicCases) {
  EXPECT_NEAR(wrapAngle(0.0), 0.0, kEps);
  EXPECT_NEAR(wrapAngle(M_PI), M_PI, kEps);
  EXPECT_NEAR(wrapAngle(-M_PI + 1e-12), -M_PI + 1e-12, kEps);
  EXPECT_NEAR(wrapAngle(2 * M_PI), 0.0, 1e-12);
  EXPECT_NEAR(wrapAngle(3 * M_PI), M_PI, 1e-12);
  EXPECT_NEAR(wrapAngle(-2 * M_PI), 0.0, 1e-12);
}
