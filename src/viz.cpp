#include "lio_odom/viz.hpp"

#include <rerun.hpp>

namespace lio_odom {

Viz::Viz(const std::string& app_id,
         const std::string& mode,
         const std::string& save_path)
    : rec_(std::make_unique<rerun::RecordingStream>(app_id)) {
  if (mode == "spawn") {
    rec_->spawn().exit_on_failure();
  } else if (mode == "connect") {
    rec_->connect_grpc().exit_on_failure();
  } else if (mode == "save") {
    rec_->save(save_path).exit_on_failure();
  }
  // "off" — leave the stream unconnected; log calls become no-ops.
}

Viz::~Viz() = default;

void Viz::setTime(double t) {
  rec_->set_time_timestamp_secs_since_epoch("ros_time", t);
}

void Viz::logPointCloud(const std::string& path,
                        const pcl::PointCloud<pcl::PointXYZ>& cloud) {
  std::vector<rerun::Position3D> pts;
  pts.reserve(cloud.size());
  for (const auto& p : cloud.points) {
    pts.emplace_back(p.x, p.y, p.z);
  }
  rec_->log(path, rerun::Points3D(pts));
}

void Viz::logImu(double gyro_z, double accel_x, double accel_y) {
  rec_->log("imu/gyro_z",  rerun::Scalars(gyro_z));
  rec_->log("imu/accel_x", rerun::Scalars(accel_x));
  rec_->log("imu/accel_y", rerun::Scalars(accel_y));
}

void Viz::logWalls(const std::string& path, const std::vector<Wall>& walls) {
  std::vector<rerun::components::LineStrip2D> strips;
  strips.reserve(walls.size());
  for (const auto& w : walls) {
    strips.emplace_back(rerun::components::LineStrip2D(
        {{static_cast<float>(w.p_start.x()), static_cast<float>(w.p_start.y())},
         {static_cast<float>(w.p_end.x()),   static_cast<float>(w.p_end.y())}}));
  }
  rec_->log(path, rerun::LineStrips2D(strips));
}

void Viz::logPose(const std::string& path, const Pose2D& pose) {
  rec_->log(path,
            rerun::Points2D({{static_cast<float>(pose.x),
                              static_cast<float>(pose.y)}}));
}

void Viz::logTrajectory(const std::string& path,
                        const std::vector<Pose2D>& traj) {
  std::vector<rerun::components::Position2D> pts;
  pts.reserve(traj.size());
  for (const auto& p : traj) {
    pts.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
  }
  rec_->log(path, rerun::Points2D(pts));
}

}  // namespace lio_odom
