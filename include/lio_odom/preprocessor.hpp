#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// Stateless preprocessor: voxel-downsample, z-band filter, project to 2D.
class Preprocessor {
 public:
  struct Params {
    double voxel_size{0.1};   // meters
    double z_min{-0.3};       // meters; drop floor below this in sensor frame
    double z_max{1.8};        // meters; drop ceiling above this
  };

  explicit Preprocessor(const Params& p);

  /// Run the pipeline on a 3D cloud. Returns a 2D-projected, downsampled cloud
  /// (points have z=0 after projection). Input cloud is not modified.
  pcl::PointCloud<pcl::PointXYZ>::Ptr process(
      const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& in) const;

 private:
  Params params_;
};

}  // namespace lio_odom
