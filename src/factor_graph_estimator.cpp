#include "lio_odom/factor_graph_estimator.hpp"

#include <gtsam/geometry/Pose2.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <boost/make_shared.hpp>
#include <boost/optional.hpp>

#include <cmath>

namespace lio_odom {

using gtsam::symbol_shorthand::X;
namespace gss = gtsam::symbol_shorthand;

// =============================================================================
// Wall landmark — gtsam::Vector2 (theta_normal, d) in world frame.
//   theta_normal: angle of wall normal in [-π, π]
//   d:            signed perpendicular distance from world origin
// (n, d) ≡ (-n, -d) describes the same line — we canonicalize at observation
// time by enforcing d ≥ 0 (flip both signs if d < 0).
// =============================================================================

namespace wall_landmark {

struct CanonObs {
  double theta_normal;
  double d;
};

inline double wrap_pi(double a) {
  while (a >  M_PI) a -= 2.0 * M_PI;
  while (a < -M_PI) a += 2.0 * M_PI;
  return a;
}

// Canonicalize a Wall (sensor-frame) observation.
inline CanonObs canonicalize(const Eigen::Vector2d& normal, double d) {
  double th = std::atan2(normal.y(), normal.x());
  double dd = d;
  if (dd < 0.0) {
    th = wrap_pi(th + M_PI);
    dd = -dd;
  }
  return {th, dd};
}

// Predicted observation of world wall (theta_w, d_w) by sensor at pose (x, y, yaw).
// theta_obs_pred = wrap(theta_w - yaw)
// d_obs_pred     = d_w - cos(theta_w)*x - sin(theta_w)*y
inline std::pair<double, double> predict(double theta_w, double d_w,
                                         double x, double y, double yaw) {
  return { wrap_pi(theta_w - yaw),
           d_w - std::cos(theta_w) * x - std::sin(theta_w) * y };
}

}  // namespace wall_landmark

// Custom factor: WallObservationFactor (Pose2, Vector2 → 2-residual).
//   r_theta = wrap(theta_obs - (theta_w - yaw))
//   r_d     = d_obs     - (d_w - cos(theta_w)*x - sin(theta_w)*y)
//
// Analytical Jacobians (rows: r_theta, r_d):
//   ∂r/∂Pose = [[0, 0, +1                       ],
//               [cos(theta_w), sin(theta_w), 0   ]]
//   ∂r/∂Wall = [[-1, 0                           ],
//               [sin(theta_w)*x - cos(theta_w)*y, -1]]
class WallObservationFactor
    : public gtsam::NoiseModelFactor2<gtsam::Pose2, gtsam::Vector2> {
 public:
  WallObservationFactor(gtsam::Key pose_key, gtsam::Key wall_key,
                        double theta_obs, double d_obs,
                        const gtsam::SharedNoiseModel& noise)
      : NoiseModelFactor2<gtsam::Pose2, gtsam::Vector2>(noise, pose_key, wall_key),
        theta_obs_(theta_obs),
        d_obs_(d_obs) {}

  gtsam::Vector evaluateError(
      const gtsam::Pose2& pose, const gtsam::Vector2& wall,
      boost::optional<gtsam::Matrix&> H1 = boost::none,
      boost::optional<gtsam::Matrix&> H2 = boost::none) const override {
    const double theta_w = wall(0);
    const double d_w     = wall(1);
    const double x   = pose.x();
    const double y   = pose.y();
    const double yaw = pose.theta();

    const double cw = std::cos(theta_w);
    const double sw = std::sin(theta_w);

    // Predicted observation in sensor frame.
    const double theta_obs_pred = wall_landmark::wrap_pi(theta_w - yaw);
    const double d_obs_pred     = d_w - cw * x - sw * y;

    // Residuals.
    const double r_theta = wall_landmark::wrap_pi(theta_obs_ - theta_obs_pred);
    const double r_d     = d_obs_ - d_obs_pred;

    if (H1) {
      // GTSAM Pose2 tangent space is (xi_x, xi_y, xi_theta) in the BODY
      // frame (right-multiply retract). World-frame ∂r/∂(x, y, yaw) needs
      // a frame conversion via R(yaw):
      //   ∂r/∂xi_x     = cos(yaw)*∂r/∂x + sin(yaw)*∂r/∂y
      //   ∂r/∂xi_y     = -sin(yaw)*∂r/∂x + cos(yaw)*∂r/∂y
      //   ∂r/∂xi_theta = ∂r/∂yaw
      // For r_theta the world-frame deriv is (0, 0, 1) — unchanged.
      // For r_d, world-frame is (cos(theta_w), sin(theta_w), 0). Converting:
      //   xi_x: cos(theta_w)*cos(yaw) + sin(theta_w)*sin(yaw) = cos(theta_w - yaw)
      //   xi_y: -cos(theta_w)*sin(yaw) + sin(theta_w)*cos(yaw) = sin(theta_w - yaw)
      // (theta_w - yaw is precisely the predicted theta_obs.)
      const double co = std::cos(theta_obs_pred);
      const double so = std::sin(theta_obs_pred);
      *H1 = (gtsam::Matrix(2, 3) <<
                 0.0, 0.0, 1.0,
                  co,  so, 0.0).finished();
    }
    if (H2) {
      // Vector2 is a flat manifold; Jacobian wrt (theta_w, d_w) directly.
      //   ∂r_theta/∂theta_w = -1,  ∂r_theta/∂d_w = 0
      //   ∂r_d/∂theta_w     = -sin(theta_w)*x + cos(theta_w)*y
      //   ∂r_d/∂d_w         = -1
      *H2 = (gtsam::Matrix(2, 2) <<
                -1.0, 0.0,
                -sw * x + cw * y, -1.0).finished();
    }
    return (gtsam::Vector(2) << r_theta, r_d).finished();
  }

 private:
  double theta_obs_;
  double d_obs_;
};

namespace {

// Custom factor: ternary (Pose2, Pose2, double) — relates two poses and a
// gyro-z bias variable through pre-integrated yaw measurements.
//
// Residual: r = wrap( (yaw_curr - yaw_prev) - (accum_gyro_yaw - bias * accum_dt) )
//
// Jacobians (analytical):
//   ∂r/∂Pose_prev  = [0, 0, -1]   (only yaw)
//   ∂r/∂Pose_curr  = [0, 0,  1]
//   ∂r/∂bias       = accum_dt
class ImuYawWithBiasFactor
    : public gtsam::NoiseModelFactor3<gtsam::Pose2, gtsam::Pose2, double> {
 public:
  ImuYawWithBiasFactor(gtsam::Key key_prev, gtsam::Key key_curr, gtsam::Key key_bias,
                       double accum_yaw, double accum_dt,
                       const gtsam::SharedNoiseModel& noise)
      : NoiseModelFactor3<gtsam::Pose2, gtsam::Pose2, double>(
            noise, key_prev, key_curr, key_bias),
        accum_yaw_(accum_yaw),
        accum_dt_(accum_dt) {}

  gtsam::Vector evaluateError(
      const gtsam::Pose2& x_prev, const gtsam::Pose2& x_curr,
      const double& bias,
      boost::optional<gtsam::Matrix&> H1 = boost::none,
      boost::optional<gtsam::Matrix&> H2 = boost::none,
      boost::optional<gtsam::Matrix&> H3 = boost::none) const override {
    const double dyaw = x_curr.theta() - x_prev.theta();
    const double pred = accum_yaw_ - bias * accum_dt_;
    double r = dyaw - pred;
    while (r >  M_PI) r -= 2.0 * M_PI;
    while (r < -M_PI) r += 2.0 * M_PI;

    if (H1) {
      *H1 = (gtsam::Matrix(1, 3) << 0.0, 0.0, -1.0).finished();
    }
    if (H2) {
      *H2 = (gtsam::Matrix(1, 3) << 0.0, 0.0, 1.0).finished();
    }
    if (H3) {
      *H3 = (gtsam::Matrix(1, 1) << accum_dt_).finished();
    }
    return (gtsam::Vector(1) << r).finished();
  }

 private:
  double accum_yaw_;
  double accum_dt_;
};

}  // namespace

struct FactorGraphEstimator::Impl {
  Params params;

  gtsam::ISAM2 isam;
  gtsam::Values current_estimate;
  gtsam::NonlinearFactorGraph new_factors;
  gtsam::Values new_values;

  int next_key_idx{0};
  int last_key_idx{-1};

  // Single shared bias variable (key B(0)).
  bool bias_added_to_graph{false};

  // IMU pre-integration accumulators between keyframes.
  double accum_yaw_imu{0.0};
  double accum_dt{0.0};
  double last_imu_t{0.0};
  bool have_last_imu_t{false};

  // Bias-init bookkeeping.
  double bias_init_accum_numerator{0.0};
  int    bias_init_count{0};
  bool   bias_initialized{false};
  double current_bias{0.0};

  // Wall landmarks. WorldWall uses canonicalized (theta_w in [-π, π], d ≥ 0).
  struct WorldWall {
    int id;                 // GTSAM key idx (we use gtsam::symbol_shorthand::L(id))
    double theta_w;
    double d_w;
    int last_seen_keyframe;
    int obs_count;
  };
  std::vector<WorldWall> world_walls;
  int next_wall_id{0};

  // Cached.
  Pose2D current_pose;
  Pose2D ref_pose;
  double current_t{0.0};
};

FactorGraphEstimator::FactorGraphEstimator(const Params& p)
    : impl_(std::make_unique<Impl>()) {
  impl_->params = p;

  gtsam::ISAM2Params isam_params;
  isam_params.factorization = gtsam::ISAM2Params::CHOLESKY;
  isam_params.relinearizeThreshold = 0.01;
  isam_params.relinearizeSkip = 1;
  impl_->isam = gtsam::ISAM2(isam_params);
}

FactorGraphEstimator::~FactorGraphEstimator() = default;

void FactorGraphEstimator::integrateImu(const ImuSample& imu) {
  if (!impl_->have_last_imu_t) {
    impl_->last_imu_t = imu.t;
    impl_->have_last_imu_t = true;
    return;
  }
  const double dt = imu.t - impl_->last_imu_t;
  if (dt > 0.0 && dt < 0.5) {
    // Apply current bias estimate so accumulated yaw is bias-corrected for
    // the IMU factor (the factor still includes a small bias-correction term
    // for residual optimization, but starting from a bias-corrected estimate
    // helps numerical conditioning).
    impl_->accum_yaw_imu += (imu.gyro.z() - impl_->current_bias) * dt;
    impl_->accum_dt += dt;
  }
  impl_->last_imu_t = imu.t;
  impl_->current_t = imu.t;
}

void FactorGraphEstimator::updateWallMatch(const Pose2D& delta,
                                           const Eigen::Matrix3d& cov,
                                           double t) {
  const int k = impl_->next_key_idx;
  const gtsam::Key key_curr = X(k);
  const gtsam::Key key_bias = gss::B(0);

  if (impl_->last_key_idx < 0) {
    // First keyframe: anchor at origin with a tight prior + add the bias var.
    impl_->new_values.insert(key_curr, gtsam::Pose2(0.0, 0.0, 0.0));
    auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(3) << 1e-3, 1e-3, 1e-3).finished());
    impl_->new_factors.add(gtsam::PriorFactor<gtsam::Pose2>(
        key_curr, gtsam::Pose2(0.0, 0.0, 0.0), prior_noise));

    impl_->new_values.insert(key_bias, 0.0);
    auto bias_prior = gtsam::noiseModel::Isotropic::Sigma(
        1, impl_->params.sigma_bias_prior);
    impl_->new_factors.add(gtsam::PriorFactor<double>(key_bias, 0.0, bias_prior));
    impl_->bias_added_to_graph = true;
  } else {
    const gtsam::Key key_prev = X(impl_->last_key_idx);

    // 1) Wall match factor — full SE(2) constraint with the matcher's covariance.
    const gtsam::Pose2 wall_delta(delta.x, delta.y, delta.yaw);
    auto wall_noise = gtsam::noiseModel::Gaussian::Covariance(cov);
    impl_->new_factors.add(gtsam::BetweenFactor<gtsam::Pose2>(
        key_prev, key_curr, wall_delta, wall_noise));

    // 2) IMU yaw factor with bias variable. Residual is in radians.
    if (impl_->accum_dt > 1e-3) {
      const double sigma_yaw = std::max(
          1e-3, impl_->params.sigma_gyro * std::sqrt(impl_->accum_dt));
      auto imu_noise = gtsam::noiseModel::Isotropic::Sigma(1, sigma_yaw);
      impl_->new_factors.add(boost::make_shared<ImuYawWithBiasFactor>(
          key_prev, key_curr, key_bias,
          impl_->accum_yaw_imu, impl_->accum_dt,
          imu_noise));
    }

    // First-N-keyframes bias init: compare wall yaw delta with raw IMU yaw drift.
    // The discrepancy / total dt is an approximate bias estimate.
    if (!impl_->bias_initialized && impl_->accum_dt > 1e-3) {
      // accum_yaw_imu is *already bias-corrected* by current_bias (which is 0
      // initially), so we recover raw drift = accum_yaw_imu + current_bias * accum_dt.
      const double raw_drift = impl_->accum_yaw_imu + impl_->current_bias * impl_->accum_dt;
      // bias = (raw_drift - wall_yaw) / dt. Accumulate weighted by dt.
      impl_->bias_init_accum_numerator += (raw_drift - delta.yaw);
      impl_->bias_init_count += 1;
      if (impl_->bias_init_count >= impl_->params.bias_init_keyframes) {
        // Mean discrepancy / mean dt ≈ average bias.
        const double estimated_bias = impl_->bias_init_accum_numerator /
            (static_cast<double>(impl_->bias_init_count) * impl_->accum_dt);
        impl_->current_bias = estimated_bias;
        impl_->bias_initialized = true;
        // Also nudge the FG's bias variable estimate (best-effort).
      }
    }

    // Initial guess for the new pose: previous pose composed with wall delta.
    const gtsam::Pose2 prev_pose =
        impl_->current_estimate.at<gtsam::Pose2>(key_prev);
    impl_->new_values.insert(key_curr, prev_pose * wall_delta);
  }

  // ISAM2 update — adds new factors / values, re-optimizes.
  impl_->isam.update(impl_->new_factors, impl_->new_values);
  impl_->new_factors.resize(0);
  impl_->new_values.clear();
  impl_->current_estimate = impl_->isam.calculateEstimate();

  // Keep a local cache of the current bias estimate.
  if (impl_->current_estimate.exists(key_bias)) {
    impl_->current_bias = impl_->current_estimate.at<double>(key_bias);
  }

  // Cache outputs.
  const gtsam::Pose2& p_curr =
      impl_->current_estimate.at<gtsam::Pose2>(key_curr);
  impl_->ref_pose = impl_->current_pose;   // previous becomes the ref
  impl_->current_pose = {p_curr.x(), p_curr.y(), p_curr.theta()};
  impl_->current_t = t;

  impl_->last_key_idx = k;
  ++impl_->next_key_idx;

  // Reset IMU accumulators for the next interval.
  impl_->accum_yaw_imu = 0.0;
  impl_->accum_dt = 0.0;
}

Pose2D FactorGraphEstimator::currentPose() const {
  return impl_->current_pose;
}

double FactorGraphEstimator::currentTime() const {
  return impl_->current_t;
}

Pose2D FactorGraphEstimator::predictedDelta() const {
  Pose2D out;
  out.yaw = wrapAngle(impl_->accum_yaw_imu);
  return out;
}

Pose2D FactorGraphEstimator::refPose() const {
  return impl_->ref_pose;
}

void FactorGraphEstimator::addWallObservations(
    const std::vector<Wall>& walls_sensor, double t) {
  if (!impl_->params.use_wall_landmarks) return;
  if (impl_->last_key_idx < 0) return;   // need a pose key first
  (void)t;

  using gtsam::symbol_shorthand::L;
  const gtsam::Key key_pose_curr = X(impl_->last_key_idx);
  const gtsam::Pose2 pose_curr =
      impl_->current_estimate.at<gtsam::Pose2>(key_pose_curr);
  const double px = pose_curr.x();
  const double py = pose_curr.y();
  const double pyaw = pose_curr.theta();

  // Noise model on the (theta, d) wall observation residual.
  const double sigma_y = std::max(1e-4, impl_->params.sigma_wall_obs_yaw_rad);
  const double sigma_d = std::max(1e-4, impl_->params.sigma_wall_obs_d_m);
  auto obs_noise = gtsam::noiseModel::Diagonal::Sigmas(
      (gtsam::Vector(2) << sigma_y, sigma_d).finished());

  for (const auto& w : walls_sensor) {
    // 1. Canonicalize the sensor-frame observation (force d ≥ 0).
    auto obs_can = wall_landmark::canonicalize(w.normal, w.d);
    const double theta_obs = obs_can.theta_normal;
    const double d_obs     = obs_can.d;

    // 2. Predict in world frame using current pose:
    //      theta_w = wrap(theta_obs + yaw)
    //      d_w     = d_obs + cos(theta_w) * x + sin(theta_w) * y
    double theta_w_pred = wall_landmark::wrap_pi(theta_obs + pyaw);
    double d_w_pred     = d_obs + std::cos(theta_w_pred) * px +
                                  std::sin(theta_w_pred) * py;
    // Re-canonicalize world wall (the addition above might flip d's sign).
    if (d_w_pred < 0.0) {
      theta_w_pred = wall_landmark::wrap_pi(theta_w_pred + M_PI);
      d_w_pred = -d_w_pred;
    }

    // 3. Search WorldWallMap for nearest match (gates).
    int matched_idx = -1;
    double best_score = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < impl_->world_walls.size(); ++i) {
      const auto& ww = impl_->world_walls[i];
      const double dtheta =
          std::abs(wall_landmark::wrap_pi(ww.theta_w - theta_w_pred));
      const double dd = std::abs(ww.d_w - d_w_pred);
      if (dtheta > impl_->params.wall_assoc_angle_gate_rad) continue;
      if (dd > impl_->params.wall_assoc_dist_gate_m) continue;
      const double score = dtheta * dtheta /
                           (impl_->params.wall_assoc_angle_gate_rad *
                            impl_->params.wall_assoc_angle_gate_rad) +
                           dd * dd /
                           (impl_->params.wall_assoc_dist_gate_m *
                            impl_->params.wall_assoc_dist_gate_m);
      if (score < best_score) {
        best_score = score;
        matched_idx = static_cast<int>(i);
      }
    }

    int wall_id;
    if (matched_idx >= 0) {
      wall_id = impl_->world_walls[matched_idx].id;
      impl_->world_walls[matched_idx].last_seen_keyframe = impl_->last_key_idx;
      impl_->world_walls[matched_idx].obs_count += 1;
    } else {
      // New wall — insert into the graph as a fresh variable.
      wall_id = impl_->next_wall_id++;
      Impl::WorldWall ww{wall_id, theta_w_pred, d_w_pred,
                          impl_->last_key_idx, 1};
      impl_->world_walls.push_back(ww);
      impl_->new_values.insert(L(wall_id),
          (gtsam::Vector(2) << theta_w_pred, d_w_pred).finished());
      // Weak prior on the first sighting so unobserved DOFs don't blow up.
      auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
          (gtsam::Vector(2)
              << impl_->params.sigma_wall_prior_yaw_rad,
                 impl_->params.sigma_wall_prior_d_m).finished());
      impl_->new_factors.add(gtsam::PriorFactor<gtsam::Vector2>(
          L(wall_id),
          (gtsam::Vector(2) << theta_w_pred, d_w_pred).finished(),
          prior_noise));
    }

    // 4. Add the observation factor connecting current pose key and the wall.
    impl_->new_factors.add(boost::make_shared<WallObservationFactor>(
        key_pose_curr, L(wall_id),
        theta_obs, d_obs, obs_noise));
  }

  // Apply the new factors / values immediately so the next step (or the next
  // updateWallMatch) sees a consistent estimate.
  if (impl_->new_factors.size() > 0 || impl_->new_values.size() > 0) {
    impl_->isam.update(impl_->new_factors, impl_->new_values);
    impl_->new_factors.resize(0);
    impl_->new_values.clear();
    impl_->current_estimate = impl_->isam.calculateEstimate();
    // Update cached pose / bias from the new estimate.
    if (impl_->current_estimate.exists(key_pose_curr)) {
      const gtsam::Pose2 p =
          impl_->current_estimate.at<gtsam::Pose2>(key_pose_curr);
      impl_->current_pose = {p.x(), p.y(), p.theta()};
    }
    if (impl_->current_estimate.exists(gss::B(0))) {
      impl_->current_bias = impl_->current_estimate.at<double>(gss::B(0));
    }
    // Refresh stored world-wall estimates.
    for (auto& ww : impl_->world_walls) {
      const gtsam::Key kw = L(ww.id);
      if (impl_->current_estimate.exists(kw)) {
        const gtsam::Vector2 v =
            impl_->current_estimate.at<gtsam::Vector2>(kw);
        ww.theta_w = v(0);
        ww.d_w = v(1);
      }
    }
  }
}

}  // namespace lio_odom
