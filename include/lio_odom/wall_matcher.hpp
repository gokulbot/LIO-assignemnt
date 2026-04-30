#pragma once

#include <Eigen/Core>

#include "lio_odom/types.hpp"

namespace lio_odom {

struct WallMatchResult {
  bool ok{false};
  Pose2D delta{};
  Eigen::Matrix3d covariance{Eigen::Matrix3d::Identity()};
  int n_correspondences{0};
};

/// Abstract matcher interface.
class IWallMatcher {
 public:
  virtual ~IWallMatcher() = default;
  virtual WallMatchResult match(const WallObservation& source,
                                const WallObservation& target,
                                const Pose2D& initial_guess) const = 0;
};

/// 2D matcher — closed-form yaw + linear LS translation on wall summaries
/// (n, d). Uses `source.walls` / `target.walls`. Global-greedy data association.
class WallMatcher2D : public IWallMatcher {
 public:
  struct Params {
    double angle_gate_rad{0.17};
    double dist_gate_m{0.30};
    int min_correspondences{2};
  };
  explicit WallMatcher2D(const Params& p);
  WallMatchResult match(const WallObservation& source,
                        const WallObservation& target,
                        const Pose2D& initial_guess) const override;
 private:
  Params params_;
};

/// 3D matcher — point-to-plane ICP on wall inlier point clouds. Uses
/// `source.wall_points` / `target.wall_points`.
///
/// Adaptive correspondence threshold (KISS-ICP style): we track an EWMA of
/// the ICP RMSE residual from past scans (sigma_icp) and set
/// max_correspondence_dist = clamp(k * sigma_icp, [floor, ceil]) per match.
/// When walls fit cleanly the gate tightens (rejects spurious matches);
/// during fast turns the gate loosens (accommodates motion). Initialized
/// from `initial_sigma_icp`.
class WallMatcher3D : public IWallMatcher {
 public:
  struct Params {
    double max_correspondence_dist{0.5};   // legacy; used if adaptive=false
    int max_iterations{20};
    double transformation_epsilon{1e-6};
    double sigma_meas_floor_trans{0.01};
    double sigma_meas_floor_yaw_deg{0.5};
    double normal_search_radius{0.3};
    // Adaptive threshold (KISS-ICP-style).
    bool adaptive_threshold{true};
    double initial_sigma_icp{0.10};      // m; initial running sigma estimate
    double sigma_ewma_alpha{0.3};        // EWMA weight on the latest residual
    double adaptive_k{3.0};              // gate = k * sigma
    double adaptive_floor{0.05};         // m; min gate
    double adaptive_ceil{1.0};           // m; max gate
  };
  explicit WallMatcher3D(const Params& p);
  WallMatchResult match(const WallObservation& source,
                        const WallObservation& target,
                        const Pose2D& initial_guess) const override;
 private:
  Params params_;
  mutable double running_sigma_icp_;     // updated each successful match
};

}  // namespace lio_odom
