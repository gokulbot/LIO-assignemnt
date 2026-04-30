// Tests for WallMatcher.
//
// wall_matcher.cpp is a stub on Day 0. KnownRotation*, KnownTranslation*,
// IdentityMatch will fail until Day 1 implementation lands. TooFewCorrespondences
// passes trivially (stub returns ok=false).

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "lio_odom/types.hpp"
#include "lio_odom/wall_matcher.hpp"

using lio_odom::Pose2D;
using lio_odom::Wall;
using lio_odom::WallMatcher;
using lio_odom::WallMatchResult;

namespace {

Wall makeWall(double angle_rad, double d, int inliers = 100) {
  Wall w;
  w.normal = {std::cos(angle_rad), std::sin(angle_rad)};
  w.d = d;
  w.inliers = inliers;
  return w;
}

// Apply a 2D rigid transform to a wall: rotate normal, shift d.
// For Hessian form n·p = d, after p' = R p + t we have n'·p' = d', where
// n' = R n and d' = d + n'·t.
Wall transformWall(const Wall& w, const Pose2D& pose) {
  const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
  Wall w2;
  w2.normal = { c * w.normal.x() - s * w.normal.y(),
                s * w.normal.x() + c * w.normal.y() };
  w2.d = w.d + w2.normal.x() * pose.x + w2.normal.y() * pose.y;
  w2.inliers = w.inliers;
  return w2;
}

// A simple rectangular-room set of 4 walls (two pairs of parallels, perpendicular).
std::vector<Wall> makeRoom() {
  return {
      makeWall(0.0,         3.0),   // wall to the right (n = +x)
      makeWall(M_PI,        3.0),   // wall to the left  (n = -x)
      makeWall(M_PI_2,      2.0),   // wall in front     (n = +y)
      makeWall(-M_PI_2,     2.0),   // wall behind       (n = -y)
  };
}

}  // namespace

TEST(WallMatcher, IdentityMatchReturnsZeroDelta) {
  WallMatcher::Params p;
  WallMatcher m(p);

  const auto walls = makeRoom();
  const auto res = m.match(walls, walls, Pose2D::identity());

  EXPECT_TRUE(res.ok);
  EXPECT_NEAR(res.delta.x, 0.0, 1e-3);
  EXPECT_NEAR(res.delta.y, 0.0, 1e-3);
  EXPECT_NEAR(res.delta.yaw, 0.0, 1e-3);
}

TEST(WallMatcher, TooFewCorrespondencesReturnsFail) {
  WallMatcher::Params p;
  p.min_correspondences = 4;
  WallMatcher m(p);

  std::vector<Wall> source = {makeWall(0.0, 1.0)};
  std::vector<Wall> target = {makeWall(0.0, 1.0)};

  const auto res = m.match(source, target, Pose2D::identity());
  EXPECT_FALSE(res.ok);
}

TEST(WallMatcher, EmptyInputsReturnFail) {
  WallMatcher m({});
  const auto res = m.match({}, {}, Pose2D::identity());
  EXPECT_FALSE(res.ok);
}

TEST(WallMatcher, KnownRotationRecovery) {
  WallMatcher::Params p;
  WallMatcher m(p);

  const auto source = makeRoom();
  const Pose2D true_delta{0.0, 0.0, 0.10};   // 0.10 rad ~ 5.7 degrees CCW

  std::vector<Wall> target;
  target.reserve(source.size());
  for (const auto& w : source) target.push_back(transformWall(w, true_delta));

  const auto res = m.match(source, target, Pose2D::identity());

  ASSERT_TRUE(res.ok);
  EXPECT_NEAR(res.delta.yaw, true_delta.yaw, 5e-3);
  EXPECT_NEAR(res.delta.x, 0.0, 5e-3);
  EXPECT_NEAR(res.delta.y, 0.0, 5e-3);
}

TEST(WallMatcher, KnownTranslationRecovery) {
  WallMatcher::Params p;
  WallMatcher m(p);

  const auto source = makeRoom();
  const Pose2D true_delta{0.20, -0.15, 0.0};

  std::vector<Wall> target;
  target.reserve(source.size());
  for (const auto& w : source) target.push_back(transformWall(w, true_delta));

  const auto res = m.match(source, target, Pose2D::identity());

  ASSERT_TRUE(res.ok);
  EXPECT_NEAR(res.delta.x, true_delta.x, 5e-3);
  EXPECT_NEAR(res.delta.y, true_delta.y, 5e-3);
  EXPECT_NEAR(res.delta.yaw, 0.0, 5e-3);
}

TEST(WallMatcher, KnownRigidMotionRecovery) {
  WallMatcher::Params p;
  WallMatcher m(p);

  const auto source = makeRoom();
  const Pose2D true_delta{0.10, 0.20, 0.05};

  std::vector<Wall> target;
  target.reserve(source.size());
  for (const auto& w : source) target.push_back(transformWall(w, true_delta));

  const auto res = m.match(source, target, Pose2D::identity());

  ASSERT_TRUE(res.ok);
  EXPECT_NEAR(res.delta.x, true_delta.x, 5e-3);
  EXPECT_NEAR(res.delta.y, true_delta.y, 5e-3);
  EXPECT_NEAR(res.delta.yaw, true_delta.yaw, 5e-3);
}
