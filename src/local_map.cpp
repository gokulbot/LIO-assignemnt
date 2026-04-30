#include "lio_odom/local_map.hpp"

#include <pcl/filters/voxel_grid.h>

#include <cmath>

namespace lio_odom {

namespace {

Wall transformWall(const Wall& w, const Pose2D& pose) {
  const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
  Wall w2;
  w2.normal = { c * w.normal.x() - s * w.normal.y(),
                s * w.normal.x() + c * w.normal.y() };
  w2.d = w.d + w2.normal.x() * pose.x + w2.normal.y() * pose.y;
  w2.p_start = { c * w.p_start.x() - s * w.p_start.y() + pose.x,
                 s * w.p_start.x() + c * w.p_start.y() + pose.y };
  w2.p_end   = { c * w.p_end.x()   - s * w.p_end.y()   + pose.x,
                 s * w.p_end.x()   + c * w.p_end.y()   + pose.y };
  w2.inliers = w.inliers;
  return w2;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr transformCloud(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& in, const Pose2D& pose) {
  auto out = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  if (!in) return out;
  out->reserve(in->size());
  const float c = static_cast<float>(std::cos(pose.yaw));
  const float s = static_cast<float>(std::sin(pose.yaw));
  const float tx = static_cast<float>(pose.x);
  const float ty = static_cast<float>(pose.y);
  for (const auto& p : in->points) {
    pcl::PointXYZ q;
    q.x = c * p.x - s * p.y + tx;
    q.y = s * p.x + c * p.y + ty;
    q.z = p.z;
    out->push_back(q);
  }
  out->is_dense = in ? in->is_dense : true;
  out->height = 1;
  out->width = static_cast<uint32_t>(out->points.size());
  return out;
}

}  // namespace

LocalMap::LocalMap(const Params& p) : params_(p) {}

void LocalMap::addObservation(const WallObservation& obs, const Pose2D& pose) {
  // Walls (summaries) — sliding window of vectors regardless of storage mode.
  std::vector<Wall> walls_world;
  walls_world.reserve(obs.walls.size());
  for (const auto& w : obs.walls) walls_world.push_back(transformWall(w, pose));
  walls_window_.push_back(std::move(walls_world));
  while (static_cast<int>(walls_window_.size()) > params_.window_size) {
    walls_window_.pop_front();
  }

  // Points — branch on storage mode.
  auto pts_world = transformCloud(obs.wall_points, pose);

  if (params_.storage == "voxel_hash") {
    // Hash each point to its cell, push, evict-oldest if cell full.
    if (pts_world) {
      const double cell = params_.hash_cell_size;
      const int cap = params_.hash_max_points_per_cell;
      for (const auto& p : pts_world->points) {
        const Voxel key{
            static_cast<int>(std::floor(p.x / cell)),
            static_cast<int>(std::floor(p.y / cell)),
            static_cast<int>(std::floor(p.z / cell))};
        auto& bucket = hash_grid_[key];
        bucket.push_back(p);
        while (static_cast<int>(bucket.size()) > cap) {
          bucket.pop_front();
        }
      }
    }
  } else {
    // Deque mode: append per-keyframe cloud, drop oldest beyond window_size.
    Frame f;
    f.obs_world.walls = walls_window_.back();
    f.obs_world.wall_points = pts_world;
    f.pose = pose;
    window_.push_back(std::move(f));
    while (static_cast<int>(window_.size()) > params_.window_size) {
      window_.pop_front();
    }
  }
}

WallObservation LocalMap::queryAll() const {
  WallObservation out;
  // Walls — flatten window.
  for (const auto& v : walls_window_) {
    out.walls.insert(out.walls.end(), v.begin(), v.end());
  }

  // Points — depends on storage mode.
  out.wall_points = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  if (params_.storage == "voxel_hash") {
    for (const auto& [key, bucket] : hash_grid_) {
      for (const auto& p : bucket) {
        out.wall_points->push_back(p);
      }
    }
  } else {
    auto merged = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    for (const auto& f : window_) {
      if (f.obs_world.wall_points) *merged += *f.obs_world.wall_points;
    }
    if (params_.query_voxel_size > 0.0 && !merged->empty()) {
      pcl::VoxelGrid<pcl::PointXYZ> vg;
      vg.setInputCloud(merged);
      const float v = static_cast<float>(params_.query_voxel_size);
      vg.setLeafSize(v, v, v);
      vg.filter(*out.wall_points);
    } else {
      out.wall_points = merged;
    }
  }
  out.wall_points->height = 1;
  out.wall_points->width = static_cast<uint32_t>(out.wall_points->points.size());
  out.wall_points->is_dense = true;
  return out;
}

WallObservation LocalMap::queryInFrame(const Pose2D& frame_pose) const {
  WallObservation all = queryAll();
  const Pose2D inv = frame_pose.inverse();
  WallObservation out;
  out.walls.reserve(all.walls.size());
  for (const auto& w : all.walls) out.walls.push_back(transformWall(w, inv));
  out.wall_points = transformCloud(all.wall_points, inv);
  return out;
}

void LocalMap::clear() {
  window_.clear();
  walls_window_.clear();
  hash_grid_.clear();
}

int LocalMap::size() const {
  if (params_.storage == "voxel_hash") {
    // "Window size" doesn't quite apply; report keyframe count via walls window.
    return static_cast<int>(walls_window_.size());
  }
  return static_cast<int>(window_.size());
}

}  // namespace lio_odom
