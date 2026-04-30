#include "lio_odom/wall_matcher.hpp"

#include <pcl/features/normal_3d.h>
#include <pcl/registration/icp.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lio_odom {

// =============================================================================
// 2D matcher — closed-form yaw + linear LS translation on (n, d) summaries
// =============================================================================

namespace {

Wall transformWall2D(const Wall& w, const Pose2D& pose) {
  const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
  Wall w2;
  w2.normal = { c * w.normal.x() - s * w.normal.y(),
                s * w.normal.x() + c * w.normal.y() };
  w2.d = w.d + w2.normal.x() * pose.x + w2.normal.y() * pose.y;
  w2.inliers = w.inliers;
  return w2;
}

}  // namespace

WallMatcher2D::WallMatcher2D(const Params& p) : params_(p) {}

WallMatchResult WallMatcher2D::match(const WallObservation& source,
                                     const WallObservation& target,
                                     const Pose2D& initial_guess) const {
  WallMatchResult res;
  res.delta = Pose2D::identity();
  res.ok = false;
  if (source.walls.empty() || target.walls.empty()) return res;

  // Apply initial guess to source.
  std::vector<Wall> source_init;
  source_init.reserve(source.walls.size());
  for (const auto& w : source.walls)
    source_init.push_back(transformWall2D(w, initial_guess));

  // Global-greedy data association.
  struct MatchPair { int s; int t; bool flip; };
  struct Candidate { int s; int t; bool flip; double score; };

  const double dist_gate = params_.dist_gate_m;
  const double dist_gate_sq = dist_gate * dist_gate;
  const double angle_gate_sq = params_.angle_gate_rad * params_.angle_gate_rad;

  std::vector<Candidate> candidates;
  candidates.reserve(source_init.size() * target.walls.size() * 2);
  for (size_t si = 0; si < source_init.size(); ++si) {
    const auto& sw = source_init[si];
    for (size_t ti = 0; ti < target.walls.size(); ++ti) {
      for (int f = 0; f < 2; ++f) {
        const Eigen::Vector2d tn = (f == 0) ? target.walls[ti].normal : -target.walls[ti].normal;
        const double td = (f == 0) ? target.walls[ti].d : -target.walls[ti].d;
        const double dot   = sw.normal.x() * tn.x() + sw.normal.y() * tn.y();
        const double cross = sw.normal.x() * tn.y() - sw.normal.y() * tn.x();
        const double angle_diff = std::atan2(std::abs(cross), dot);
        if (angle_diff > params_.angle_gate_rad) continue;
        const double dist_diff = std::abs(sw.d - td);
        if (dist_diff > dist_gate) continue;
        const double score = (angle_diff * angle_diff) / angle_gate_sq +
                             (dist_diff * dist_diff) / dist_gate_sq;
        candidates.push_back({static_cast<int>(si), static_cast<int>(ti), (f == 1), score});
      }
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.score < b.score; });

  std::vector<MatchPair> matches;
  std::vector<bool> source_used(source_init.size(), false);
  std::vector<bool> target_used(target.walls.size(), false);
  for (const auto& c : candidates) {
    if (source_used[c.s] || target_used[c.t]) continue;
    matches.push_back({c.s, c.t, c.flip});
    source_used[c.s] = true;
    target_used[c.t] = true;
  }
  if (static_cast<int>(matches.size()) < params_.min_correspondences) return res;

  // Closed-form yaw.
  double sum_cross = 0.0, sum_dot = 0.0;
  for (const auto& m : matches) {
    const auto& sn = source_init[m.s].normal;
    const Eigen::Vector2d tn = m.flip ? -target.walls[m.t].normal : target.walls[m.t].normal;
    const double w = static_cast<double>(std::max(1, source_init[m.s].inliers));
    sum_cross += w * (sn.x() * tn.y() - sn.y() * tn.x());
    sum_dot   += w * (sn.x() * tn.x() + sn.y() * tn.y());
  }
  const double yaw_residual = std::atan2(sum_cross, sum_dot);

  // Translation LS.
  const double cy = std::cos(yaw_residual);
  const double sy = std::sin(yaw_residual);
  Eigen::Matrix2d AtA = Eigen::Matrix2d::Zero();
  Eigen::Vector2d Atb = Eigen::Vector2d::Zero();
  double sum_residual_sq = 0.0;
  int n_constraints = 0;
  for (const auto& m : matches) {
    const auto& sn = source_init[m.s].normal;
    Eigen::Vector2d n_rot;
    n_rot << cy * sn.x() - sy * sn.y(), sy * sn.x() + cy * sn.y();
    const double sd = source_init[m.s].d;
    const double td = m.flip ? -target.walls[m.t].d : target.walls[m.t].d;
    const double w = static_cast<double>(std::max(1, source_init[m.s].inliers));
    AtA += w * n_rot * n_rot.transpose();
    Atb += w * n_rot * (td - sd);
    ++n_constraints;
  }
  if (std::abs(AtA.determinant()) < 1e-9) return res;
  const Eigen::Vector2d t_residual = AtA.ldlt().solve(Atb);

  // Per-correspondence residual stats for covariance.
  for (const auto& m : matches) {
    const auto& sn = source_init[m.s].normal;
    Eigen::Vector2d n_rot;
    n_rot << cy * sn.x() - sy * sn.y(), sy * sn.x() + cy * sn.y();
    const double sd = source_init[m.s].d;
    const double td = m.flip ? -target.walls[m.t].d : target.walls[m.t].d;
    const double r = (td - sd) - n_rot.dot(t_residual);
    sum_residual_sq += r * r;
  }
  const double sigma2_trans = (n_constraints > 2)
      ? sum_residual_sq / static_cast<double>(n_constraints - 2)
      : 1e-4;
  double sum_yaw_residual_sq = 0.0;
  for (const auto& m : matches) {
    const auto& sn = source_init[m.s].normal;
    Eigen::Vector2d sn_rot;
    sn_rot << cy * sn.x() - sy * sn.y(), sy * sn.x() + cy * sn.y();
    const Eigen::Vector2d tn = m.flip ? -target.walls[m.t].normal : target.walls[m.t].normal;
    const double cross = sn_rot.x() * tn.y() - sn_rot.y() * tn.x();
    const double dot   = sn_rot.x() * tn.x() + sn_rot.y() * tn.y();
    const double residual_angle = std::atan2(cross, dot);
    sum_yaw_residual_sq += residual_angle * residual_angle;
  }
  const double sigma2_yaw_per_obs = (n_constraints > 1)
      ? sum_yaw_residual_sq / static_cast<double>(n_constraints - 1) : 1e-6;

  const Pose2D residual{t_residual.x(), t_residual.y(), yaw_residual};
  res.delta = residual * initial_guess;
  res.ok = true;
  res.n_correspondences = static_cast<int>(matches.size());

  // Proper analytical cov + realistic floor.
  const Eigen::Matrix2d cov_t = AtA.inverse() * sigma2_trans;
  res.covariance = Eigen::Matrix3d::Zero();
  res.covariance.topLeftCorner<2, 2>() = cov_t;
  res.covariance(2, 2) = std::max(1e-8,
      sigma2_yaw_per_obs / static_cast<double>(n_constraints));
  constexpr double kSigmaTransFloor = 0.01;
  constexpr double kSigmaYawFloor = 0.5 * M_PI / 180.0;
  res.covariance(0, 0) = std::max(res.covariance(0, 0), kSigmaTransFloor * kSigmaTransFloor);
  res.covariance(1, 1) = std::max(res.covariance(1, 1), kSigmaTransFloor * kSigmaTransFloor);
  res.covariance(2, 2) = std::max(res.covariance(2, 2), kSigmaYawFloor * kSigmaYawFloor);
  return res;
}

// =============================================================================
// 3D matcher — point-to-plane ICP on wall inlier point clouds
// =============================================================================

namespace {

Eigen::Matrix4f pose2dToSE3f(const Pose2D& p) {
  Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
  const float c = static_cast<float>(std::cos(p.yaw));
  const float s = static_cast<float>(std::sin(p.yaw));
  T(0, 0) =  c;  T(0, 1) = -s;
  T(1, 0) =  s;  T(1, 1) =  c;
  T(0, 3) = static_cast<float>(p.x);
  T(1, 3) = static_cast<float>(p.y);
  return T;
}

Pose2D se3fToPose2d(const Eigen::Matrix4f& T) {
  Pose2D p;
  p.x = T(0, 3); p.y = T(1, 3);
  p.yaw = std::atan2(T(1, 0), T(0, 0));
  return p;
}

pcl::PointCloud<pcl::PointNormal>::Ptr withNormals(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud, double search_radius) {
  pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
  pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
  ne.setInputCloud(cloud);
  pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
  ne.setSearchMethod(tree);
  ne.setRadiusSearch(search_radius);
  ne.compute(*normals);
  auto out = std::make_shared<pcl::PointCloud<pcl::PointNormal>>();
  out->reserve(cloud->size());
  for (size_t i = 0; i < cloud->size(); ++i) {
    pcl::PointNormal pn;
    pn.x = cloud->points[i].x;
    pn.y = cloud->points[i].y;
    pn.z = cloud->points[i].z;
    pn.normal_x = normals->points[i].normal_x;
    pn.normal_y = normals->points[i].normal_y;
    pn.normal_z = normals->points[i].normal_z;
    if (std::isfinite(pn.normal_x) && std::isfinite(pn.normal_y) && std::isfinite(pn.normal_z)) {
      out->push_back(pn);
    }
  }
  out->is_dense = true;
  return out;
}

}  // namespace

WallMatcher3D::WallMatcher3D(const Params& p)
    : params_(p), running_sigma_icp_(p.initial_sigma_icp) {}

WallMatchResult WallMatcher3D::match(const WallObservation& source,
                                     const WallObservation& target,
                                     const Pose2D& initial_guess) const {
  WallMatchResult res;
  res.delta = Pose2D::identity();
  res.ok = false;
  if (!source.wall_points || !target.wall_points ||
      source.wall_points->empty() || target.wall_points->empty()) {
    return res;
  }

  auto target_pn = withNormals(target.wall_points, params_.normal_search_radius);
  auto source_pn = withNormals(source.wall_points, params_.normal_search_radius);
  if (target_pn->empty() || source_pn->empty()) return res;

  // Adaptive correspondence threshold (KISS-ICP style):
  //   gate = clamp(k * running_sigma_icp, [floor, ceil])
  // running_sigma_icp_ is EWMA of past RMSE; tightens when ICP fits cleanly,
  // loosens during fast turns. Falls back to fixed gate if disabled.
  const double max_corr = params_.adaptive_threshold
      ? std::clamp(params_.adaptive_k * running_sigma_icp_,
                   params_.adaptive_floor, params_.adaptive_ceil)
      : params_.max_correspondence_dist;

  // PCL's IterativeClosestPointWithNormals is *symmetric* point-to-plane and
  // requires normals on BOTH source and target — its correspondence estimator
  // uses the source's KD-tree typed PointNormal. Computing source normals
  // also marginally improves accuracy vs single-sided point-to-plane.
  pcl::IterativeClosestPointWithNormals<pcl::PointNormal, pcl::PointNormal> icp;
  icp.setInputSource(source_pn);
  icp.setInputTarget(target_pn);
  icp.setMaxCorrespondenceDistance(max_corr);
  icp.setMaximumIterations(params_.max_iterations);
  icp.setTransformationEpsilon(params_.transformation_epsilon);

  pcl::PointCloud<pcl::PointNormal> aligned;
  icp.align(aligned, pose2dToSE3f(initial_guess));
  if (!icp.hasConverged()) return res;

  // Update running sigma from this scan's RMSE (EWMA).
  if (params_.adaptive_threshold) {
    const double rmse = std::sqrt(std::max(0.0, icp.getFitnessScore()));
    running_sigma_icp_ = (1.0 - params_.sigma_ewma_alpha) * running_sigma_icp_
                        + params_.sigma_ewma_alpha * rmse;
  }

  res.delta = se3fToPose2d(icp.getFinalTransformation());
  res.ok = true;
  res.n_correspondences = static_cast<int>(source.wall_points->size());

  const double fitness = icp.getFitnessScore();
  const double sigma_t = std::max(params_.sigma_meas_floor_trans,
                                  std::sqrt(std::max(0.0, fitness)));
  const double sigma_yaw = std::max(
      params_.sigma_meas_floor_yaw_deg * M_PI / 180.0, sigma_t);
  res.covariance = Eigen::Matrix3d::Zero();
  res.covariance(0, 0) = sigma_t * sigma_t;
  res.covariance(1, 1) = sigma_t * sigma_t;
  res.covariance(2, 2) = sigma_yaw * sigma_yaw;
  return res;
}

}  // namespace lio_odom
