#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <vector>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// Abstract wall-extraction strategy.
/// Concrete impls: WallExtractor2D (line RANSAC on flattened cloud),
///                 WallExtractor3D (plane RANSAC on full 3D cloud).
class IWallExtractor {
 public:
  virtual ~IWallExtractor() = default;
  /// Extract walls from a 3D preprocessed cloud (z-band-filtered + voxel-down).
  /// Returns wall summaries (always populated, for viz) and optionally a wall
  /// inlier point cloud (3D mode only).
  virtual WallObservation extract(
      const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud) const = 0;
};

/// 2D implementation — flatten to z=0, run SACMODEL_LINE iteratively.
class WallExtractor2D : public IWallExtractor {
 public:
  struct Params {
    double dist_threshold{0.05};
    int min_inliers{30};
    int max_walls{10};
    int max_iter{200};
  };
  explicit WallExtractor2D(const Params& p);
  WallObservation extract(
      const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud) const override;
 private:
  Params params_;
};

/// 3D implementation — plane RANSAC, filter for vertical walls,
/// keep both summary and inlier point cloud.
class WallExtractor3D : public IWallExtractor {
 public:
  struct Params {
    double dist_threshold{0.05};
    int min_inliers{50};
    int max_walls{10};
    int max_iter{200};
    double max_normal_z{0.30};
  };
  explicit WallExtractor3D(const Params& p);
  WallObservation extract(
      const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& cloud) const override;
 private:
  Params params_;
};

}  // namespace lio_odom
