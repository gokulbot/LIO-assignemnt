#include "lio_odom/wall_extractor.hpp"

#include <pcl/filters/extract_indices.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace lio_odom {

// =============================================================================
// 2D implementation — line RANSAC on flattened cloud
// =============================================================================

namespace {

Wall buildWall2D(const pcl::ModelCoefficients& coeffs,
                 const pcl::PointCloud<pcl::PointXYZ>& cloud,
                 const pcl::PointIndices& inliers) {
  // SACMODEL_LINE coefficients: [px, py, pz, dx, dy, dz].
  const double px = coeffs.values[0];
  const double py = coeffs.values[1];
  const double dx = coeffs.values[3];
  const double dy = coeffs.values[4];

  const double dlen = std::hypot(dx, dy);
  const double ux = (dlen > 1e-12) ? dx / dlen : 1.0;
  const double uy = (dlen > 1e-12) ? dy / dlen : 0.0;

  Wall w;
  w.normal = {-uy, ux};                        // left-perpendicular unit normal
  w.d      = w.normal.x() * px + w.normal.y() * py;
  w.inliers = static_cast<int>(inliers.indices.size());

  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  for (const int idx : inliers.indices) {
    const auto& p = cloud.points[idx];
    const double t = (p.x - px) * ux + (p.y - py) * uy;
    t_min = std::min(t_min, t);
    t_max = std::max(t_max, t);
  }
  if (!std::isfinite(t_min) || !std::isfinite(t_max)) {
    t_min = -1.0; t_max = 1.0;
  }
  w.p_start = {px + t_min * ux, py + t_min * uy};
  w.p_end   = {px + t_max * ux, py + t_max * uy};
  return w;
}

}  // namespace

WallExtractor2D::WallExtractor2D(const Params& p) : params_(p) {}

WallObservation WallExtractor2D::extract(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud) const {
  WallObservation out;
  if (!cloud || cloud->size() < static_cast<size_t>(params_.min_inliers)) return out;

  // Flatten internally — preprocessor leaves z intact for 3D mode.
  auto flat = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>(*cloud);
  for (auto& p : flat->points) p.z = 0.0f;

  pcl::SACSegmentation<pcl::PointXYZ> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_LINE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setMaxIterations(params_.max_iter);
  seg.setDistanceThreshold(params_.dist_threshold);

  pcl::ExtractIndices<pcl::PointXYZ> extract;
  auto working = flat;

  for (int pass = 0; pass < params_.max_walls; ++pass) {
    if (working->size() < static_cast<size_t>(params_.min_inliers)) break;

    pcl::ModelCoefficients coeffs;
    pcl::PointIndices inliers;
    seg.setInputCloud(working);
    seg.segment(inliers, coeffs);

    if (inliers.indices.size() < static_cast<size_t>(params_.min_inliers) ||
        coeffs.values.size() < 6) {
      break;
    }
    out.walls.push_back(buildWall2D(coeffs, *working, inliers));

    auto idx = std::make_shared<pcl::PointIndices>(inliers);
    auto remaining = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    extract.setInputCloud(working);
    extract.setIndices(idx);
    extract.setNegative(true);
    extract.filter(*remaining);
    working = remaining;
  }

  std::sort(out.walls.begin(), out.walls.end(),
            [](const Wall& a, const Wall& b) { return a.inliers > b.inliers; });
  return out;
}

// =============================================================================
// 3D implementation — plane RANSAC, vertical only, output point cloud + summaries
// =============================================================================

namespace {

Wall buildWallFromPlane3D(const pcl::ModelCoefficients& coeffs,
                          const pcl::PointCloud<pcl::PointXYZ>& cloud,
                          const pcl::PointIndices& inliers) {
  // SACMODEL_PLANE: a*x + b*y + c*z + d = 0
  const double a = coeffs.values[0];
  const double b = coeffs.values[1];
  const double d_plane = coeffs.values[3];

  const double xy_norm = std::hypot(a, b);
  const double nx = (xy_norm > 1e-12) ? a / xy_norm : 1.0;
  const double ny = (xy_norm > 1e-12) ? b / xy_norm : 0.0;

  Wall w;
  w.normal = {nx, ny};
  w.d = -d_plane / std::max(1e-12, xy_norm);
  w.inliers = static_cast<int>(inliers.indices.size());

  const double ux = -ny;
  const double uy =  nx;
  double t_min =  std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  Eigen::Vector2d origin{0.0, 0.0};
  if (!inliers.indices.empty()) {
    const auto& p0 = cloud.points[inliers.indices.front()];
    origin = {p0.x, p0.y};
  }
  for (const int idx : inliers.indices) {
    const auto& p = cloud.points[idx];
    const double t = (p.x - origin.x()) * ux + (p.y - origin.y()) * uy;
    t_min = std::min(t_min, t);
    t_max = std::max(t_max, t);
  }
  if (!std::isfinite(t_min) || !std::isfinite(t_max)) {
    t_min = -1.0; t_max = 1.0;
  }
  w.p_start = {origin.x() + t_min * ux, origin.y() + t_min * uy};
  w.p_end   = {origin.x() + t_max * ux, origin.y() + t_max * uy};
  return w;
}

}  // namespace

WallExtractor3D::WallExtractor3D(const Params& p) : params_(p) {}

WallObservation WallExtractor3D::extract(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud) const {
  WallObservation out;
  out.wall_points = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  if (!cloud || cloud->size() < static_cast<size_t>(params_.min_inliers)) return out;

  auto working = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>(*cloud);

  pcl::SACSegmentation<pcl::PointXYZ> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setMaxIterations(params_.max_iter);
  seg.setDistanceThreshold(params_.dist_threshold);

  pcl::ExtractIndices<pcl::PointXYZ> extract;

  for (int pass = 0; pass < params_.max_walls; ++pass) {
    if (working->size() < static_cast<size_t>(params_.min_inliers)) break;

    pcl::ModelCoefficients coeffs;
    pcl::PointIndices inliers;
    seg.setInputCloud(working);
    seg.segment(inliers, coeffs);

    if (inliers.indices.size() < static_cast<size_t>(params_.min_inliers) ||
        coeffs.values.size() < 4) {
      break;
    }

    auto idx_ptr = std::make_shared<pcl::PointIndices>(inliers);

    const double nz_abs = std::abs(coeffs.values[2]);
    if (nz_abs > params_.max_normal_z) {
      auto remaining = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
      extract.setInputCloud(working);
      extract.setIndices(idx_ptr);
      extract.setNegative(true);
      extract.filter(*remaining);
      working = remaining;
      continue;
    }

    for (int i : inliers.indices) {
      out.wall_points->push_back(working->points[i]);
    }
    out.walls.push_back(buildWallFromPlane3D(coeffs, *working, inliers));

    auto remaining = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    extract.setInputCloud(working);
    extract.setIndices(idx_ptr);
    extract.setNegative(true);
    extract.filter(*remaining);
    working = remaining;
  }

  std::sort(out.walls.begin(), out.walls.end(),
            [](const Wall& a, const Wall& b) { return a.inliers > b.inliers; });
  out.wall_points->width = static_cast<uint32_t>(out.wall_points->points.size());
  out.wall_points->height = 1;
  out.wall_points->is_dense = true;
  return out;
}

}  // namespace lio_odom
