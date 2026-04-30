#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <memory>
#include <string>
#include <vector>

#include "lio_odom/types.hpp"

namespace rerun {
class RecordingStream;
}  // namespace rerun

namespace lio_odom {

/// Thin wrapper around rerun::RecordingStream. Holds the recording state and
/// exposes domain-specific log_* helpers so the node doesn't need to know
/// Rerun internals.
class Viz {
 public:
  /// `mode` is one of:
  ///   "spawn"   — spawn a local viewer process (needs a display; bad in Docker).
  ///   "connect" — connect to an already-running viewer at the default address
  ///               (TCP 9876 on localhost; works with docker network_mode=host).
  ///   "save"    — write a .rrd file at `save_path`, view offline.
  ///   "off"     — disabled; logging is a no-op.
  Viz(const std::string& app_id,
      const std::string& mode = "connect",
      const std::string& save_path = "");
  ~Viz();

  Viz(const Viz&) = delete;
  Viz& operator=(const Viz&) = delete;

  /// Set the timeline cursor (seconds).
  void setTime(double t);

  void logPointCloud(const std::string& path,
                     const pcl::PointCloud<pcl::PointXYZ>& cloud);
  void logImu(double gyro_z, double accel_x, double accel_y);
  void logWalls(const std::string& path, const std::vector<Wall>& walls);
  void logPose(const std::string& path, const Pose2D& pose);
  void logTrajectory(const std::string& path, const std::vector<Pose2D>& traj);

 private:
  std::unique_ptr<rerun::RecordingStream> rec_;
};

}  // namespace lio_odom
