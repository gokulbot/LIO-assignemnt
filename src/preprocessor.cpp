#include "lio_odom/preprocessor.hpp"

#include <pcl/filters/passthrough.h>
#include <pcl/filters/voxel_grid.h>

namespace lio_odom {

Preprocessor::Preprocessor(const Params& p) : params_(p) {}

pcl::PointCloud<pcl::PointXYZ>::Ptr Preprocessor::process(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& in) const {
  auto out = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  if (!in || in->empty()) return out;

  // 1. z-band filter — drop floor / ceiling.
  pcl::PassThrough<pcl::PointXYZ> pass;
  pass.setInputCloud(in);
  pass.setFilterFieldName("z");
  pass.setFilterLimits(static_cast<float>(params_.z_min),
                       static_cast<float>(params_.z_max));
  auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  pass.filter(*filtered);

  // 2. voxel-grid downsample. Keep 3D structure: vertical wall extent
  //    constrains pitch/roll-coupled errors and gives more constraints to
  //    plane RANSAC / point-to-plane ICP downstream.
  pcl::VoxelGrid<pcl::PointXYZ> vg;
  vg.setInputCloud(filtered);
  const float v = static_cast<float>(params_.voxel_size);
  vg.setLeafSize(v, v, v);
  vg.filter(*out);

  out->is_dense = true;
  out->height = 1;
  out->width = static_cast<uint32_t>(out->points.size());

  return out;
}

}  // namespace lio_odom
