#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <deque>
#include <unordered_map>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// Sliding-window store of WallObservations in world frame.
/// Two storage modes (selectable via params):
///   "deque"     — concatenate per-keyframe clouds, drop oldest after window_size.
///                 Simple but accumulates drift contamination over many frames.
///   "voxel_hash"— KISS-ICP-style spatial hash. Each cell holds at most N recent
///                 points; older points evicted as new arrive. Naturally bounds
///                 size and limits drift contamination.
class LocalMap {
 public:
  struct Params {
    int window_size{10};                  // for deque mode
    double query_voxel_size{0.10};        // post-merge downsample (deque mode only)
    std::string storage{"voxel_hash"};    // "deque" | "voxel_hash"
    double hash_cell_size{0.20};          // voxel hash cell size (m)
    int hash_max_points_per_cell{10};      // FIFO eviction once a cell is full
  };

  explicit LocalMap(const Params& p);

  void addObservation(const WallObservation& obs, const Pose2D& pose);
  WallObservation queryAll() const;
  WallObservation queryInFrame(const Pose2D& frame_pose) const;

  void clear();
  int size() const;

 private:
  Params params_;

  // Deque storage (legacy).
  struct Frame {
    WallObservation obs_world;
    Pose2D pose;
  };
  std::deque<Frame> window_;

  // Voxel-hash storage (KISS-ICP-style).
  using Voxel = std::tuple<int, int, int>;
  struct VoxelHasher {
    std::size_t operator()(const Voxel& v) const noexcept {
      // Cantor-style mixing — collision-free for typical room-scale grids.
      const auto& [a, b, c] = v;
      std::size_t h = static_cast<std::size_t>(a * 73856093) ^
                      static_cast<std::size_t>(b * 19349669) ^
                      static_cast<std::size_t>(c * 83492791);
      return h;
    }
  };
  std::unordered_map<Voxel, std::deque<pcl::PointXYZ>, VoxelHasher> hash_grid_;
  // Sliding window of walls (summaries; tiny so still kept as deque).
  std::deque<std::vector<Wall>> walls_window_;
};

}  // namespace lio_odom
