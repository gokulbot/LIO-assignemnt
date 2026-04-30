// odometry_node.cpp
//
// rclcpp lives only in this file. Algorithm modules in lio_odom_lib are
// rclcpp-free and take plain types (Eigen / PCL).
//
// Pipeline per LiDAR scan:
//   raw cloud → deskew (IMU) → preprocess → wall extract → wall match
//                                                          ↓
//                              estimator update ← relative pose + cov
//                                                          ↓
//                              CSV log + Rerun viz + (optional) /odom_est publish

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "lio_odom/csv_writer.hpp"
#include "lio_odom/deskewer.hpp"
#include "lio_odom/ekf_estimator.hpp"
#include "lio_odom/estimator_base.hpp"
#include "lio_odom/factor_graph_estimator.hpp"
#include "lio_odom/local_map.hpp"
#include "lio_odom/preprocessor.hpp"
#include "lio_odom/types.hpp"
#include "lio_odom/viz.hpp"
#include "lio_odom/wall_extractor.hpp"
#include "lio_odom/wall_matcher.hpp"

namespace lio_odom {

namespace {

double stampToSeconds(const builtin_interfaces::msg::Time& s) {
  return static_cast<double>(s.sec) + static_cast<double>(s.nanosec) * 1e-9;
}

struct StageStats {
  std::vector<double> samples;   // milliseconds
  void add(double ms) { samples.push_back(ms); }
  double mean() const {
    if (samples.empty()) return 0.0;
    double s = 0; for (double v : samples) s += v;
    return s / static_cast<double>(samples.size());
  }
  double percentile(double p) const {
    if (samples.empty()) return 0.0;
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t idx = std::min<size_t>(sorted.size() - 1,
        static_cast<size_t>(p * (sorted.size() - 1)));
    return sorted[idx];
  }
  double max() const {
    if (samples.empty()) return 0.0;
    return *std::max_element(samples.begin(), samples.end());
  }
};

}  // namespace

class OdometryNode : public rclcpp::Node {
 public:
  OdometryNode() : Node("odom_node") {
    declareParams();
    buildModules();
    createIO();
    RCLCPP_INFO(get_logger(),
                "lio_odom up | estimator=%s | csv=%s | rerun=%s",
                estimator_type_.c_str(), csv_path_.c_str(),
                rerun_enabled_ ? "on" : "off");
  }

  ~OdometryNode() override {
    if (stage_stats_.empty()) return;
    RCLCPP_INFO(get_logger(),
                "Runtime summary (per-scan, %zu scans processed):",
                stage_stats_.count("TOTAL") ? stage_stats_["TOTAL"].samples.size() : 0);
    RCLCPP_INFO(get_logger(),
                "%-20s %10s %10s %10s %10s",
                "stage", "mean(ms)", "p50(ms)", "p95(ms)", "max(ms)");
    // Print TOTAL last for visibility.
    std::vector<std::string> order;
    for (auto& kv : stage_stats_) {
      if (kv.first != "TOTAL") order.push_back(kv.first);
    }
    if (stage_stats_.count("TOTAL")) order.push_back("TOTAL");
    for (const auto& key : order) {
      auto& s = stage_stats_[key];
      RCLCPP_INFO(get_logger(),
                  "%-20s %10.3f %10.3f %10.3f %10.3f",
                  key.c_str(), s.mean(), s.percentile(0.50),
                  s.percentile(0.95), s.max());
    }
    if (stage_stats_.count("TOTAL")) {
      const double mean_ms = stage_stats_["TOTAL"].mean();
      if (mean_ms > 0.0) {
        RCLCPP_INFO(get_logger(),
                    "Effective throughput: %.1f Hz (mean) | %.1f Hz (p95)",
                    1000.0 / mean_ms,
                    1000.0 / std::max(1e-6, stage_stats_["TOTAL"].percentile(0.95)));
      }
    }
  }

 private:
  // -------------------- params --------------------
  std::string lidar_topic_;
  std::string imu_topic_;
  std::string gt_topic_;
  std::string odom_topic_;
  std::string csv_path_;
  std::string estimator_type_;
  bool publish_odom_{true};
  bool rerun_enabled_{true};
  std::string rerun_mode_{"connect"};
  std::string rerun_save_path_{};
  bool plumbing_mode_{false};   // Day-0 throwaway: dense ICP, bypass wall pipeline.
  bool use_local_map_{false};   // Scan-to-local-map matching (vs frame-to-frame).
  std::string wall_mode_{"3d"}; // "2d" | "3d"

  void declareParams() {
    lidar_topic_   = declare_parameter<std::string>("lidar_topic", "/livox/amr/lidar");
    imu_topic_     = declare_parameter<std::string>("imu_topic",   "/livox/amr/imu");
    gt_topic_      = declare_parameter<std::string>("gt_topic",    "/odom_sim");
    odom_topic_    = declare_parameter<std::string>("odom_topic",  "/odom_est");
    csv_path_      = declare_parameter<std::string>("csv_path",    "trajectory.csv");
    estimator_type_= declare_parameter<std::string>("estimator_type", "ekf");
    publish_odom_  = declare_parameter<bool>("publish_odom", true);
    rerun_enabled_   = declare_parameter<bool>("rerun.enabled", true);
    rerun_mode_      = declare_parameter<std::string>("rerun.mode", "connect");
    rerun_save_path_ = declare_parameter<std::string>("rerun.save_path", "");
    plumbing_mode_   = declare_parameter<bool>("plumbing_mode", false);
    use_local_map_   = declare_parameter<bool>("use_local_map", false);
    wall_mode_       = declare_parameter<std::string>("wall_mode", "3d");
    runtime_stats_path_ = declare_parameter<std::string>(
        "runtime_stats_path", "runtime_stats.csv");
  }

  // -------------------- modules --------------------
  std::shared_ptr<Deskewer> deskewer_;
  std::shared_ptr<Preprocessor> preprocessor_;
  std::shared_ptr<IWallExtractor> wall_extractor_;
  std::shared_ptr<IWallMatcher> wall_matcher_;
  std::shared_ptr<LocalMap> local_map_;
  std::unique_ptr<EstimatorBase> estimator_;
  std::unique_ptr<CsvWriter> csv_;
  std::unique_ptr<Viz> viz_;

  // pipeline state
  std::optional<WallObservation> prev_obs_;            // last frame's walls/points (sensor)
  pcl::PointCloud<pcl::PointXYZ>::Ptr prev_cloud_;     // for plumbing mode
  Pose2D plumbing_pose_{};

  // diagnostics
  size_t lidar_count_{0};
  size_t imu_count_{0};
  size_t gt_count_{0};
  rclcpp::Time t_last_log_;

  // runtime profiling (per-stage)
  std::map<std::string, StageStats> stage_stats_;
  size_t total_lidar_seen_{0};
  bool stats_dumped_{false};
  std::string runtime_stats_path_;

  void buildModules() {
    Deskewer::Params dp;
    dp.sweep_duration   = declare_parameter<double>("deskewer.sweep_duration", 0.04);
    dp.imu_buffer_size  = declare_parameter<int>("deskewer.imu_buffer_size", 500);
    deskewer_ = std::make_shared<Deskewer>(dp);

    Preprocessor::Params pp;
    pp.voxel_size = declare_parameter<double>("preprocessor.voxel_size", 0.10);
    pp.z_min      = declare_parameter<double>("preprocessor.z_min", -0.30);
    pp.z_max      = declare_parameter<double>("preprocessor.z_max",  1.80);
    preprocessor_ = std::make_shared<Preprocessor>(pp);

    if (wall_mode_ == "2d") {
      WallExtractor2D::Params wep;
      wep.dist_threshold = declare_parameter<double>("wall_extractor.dist_threshold", 0.05);
      wep.min_inliers    = declare_parameter<int>("wall_extractor.min_inliers", 30);
      wep.max_walls      = declare_parameter<int>("wall_extractor.max_walls", 10);
      wep.max_iter       = declare_parameter<int>("wall_extractor.max_iter", 200);
      wall_extractor_ = std::make_shared<WallExtractor2D>(wep);

      WallMatcher2D::Params wmp;
      wmp.angle_gate_rad      = declare_parameter<double>("wall_matcher.angle_gate_rad", 0.17);
      wmp.dist_gate_m         = declare_parameter<double>("wall_matcher.dist_gate_m", 0.30);
      wmp.min_correspondences = declare_parameter<int>("wall_matcher.min_correspondences", 2);
      wall_matcher_ = std::make_shared<WallMatcher2D>(wmp);
    } else {
      WallExtractor3D::Params wep;
      wep.dist_threshold = declare_parameter<double>("wall_extractor.dist_threshold", 0.05);
      wep.min_inliers    = declare_parameter<int>("wall_extractor.min_inliers", 50);
      wep.max_walls      = declare_parameter<int>("wall_extractor.max_walls", 10);
      wep.max_iter       = declare_parameter<int>("wall_extractor.max_iter", 200);
      wep.max_normal_z   = declare_parameter<double>("wall_extractor.max_normal_z", 0.30);
      wall_extractor_ = std::make_shared<WallExtractor3D>(wep);

      WallMatcher3D::Params wmp;
      wmp.max_correspondence_dist  = declare_parameter<double>("wall_matcher.max_correspondence_dist", 0.5);
      wmp.max_iterations           = declare_parameter<int>("wall_matcher.max_iterations", 20);
      wmp.transformation_epsilon   = declare_parameter<double>("wall_matcher.transformation_epsilon", 1e-6);
      wmp.sigma_meas_floor_trans   = declare_parameter<double>("wall_matcher.sigma_meas_floor_trans", 0.01);
      wmp.sigma_meas_floor_yaw_deg = declare_parameter<double>("wall_matcher.sigma_meas_floor_yaw_deg", 0.5);
      wmp.normal_search_radius     = declare_parameter<double>("wall_matcher.normal_search_radius", 0.3);
      wmp.adaptive_threshold       = declare_parameter<bool>("wall_matcher.adaptive_threshold", true);
      wmp.initial_sigma_icp        = declare_parameter<double>("wall_matcher.initial_sigma_icp", 0.10);
      wmp.sigma_ewma_alpha         = declare_parameter<double>("wall_matcher.sigma_ewma_alpha", 0.3);
      wmp.adaptive_k               = declare_parameter<double>("wall_matcher.adaptive_k", 3.0);
      wmp.adaptive_floor           = declare_parameter<double>("wall_matcher.adaptive_floor", 0.05);
      wmp.adaptive_ceil            = declare_parameter<double>("wall_matcher.adaptive_ceil", 1.0);
      wall_matcher_ = std::make_shared<WallMatcher3D>(wmp);
    }

    LocalMap::Params lmp;
    lmp.window_size              = declare_parameter<int>("local_map.window_size", 10);
    lmp.query_voxel_size         = declare_parameter<double>("local_map.query_voxel_size", 0.10);
    lmp.storage                  = declare_parameter<std::string>("local_map.storage", "voxel_hash");
    lmp.hash_cell_size           = declare_parameter<double>("local_map.hash_cell_size", 0.20);
    lmp.hash_max_points_per_cell = declare_parameter<int>("local_map.hash_max_points_per_cell", 10);
    local_map_ = std::make_shared<LocalMap>(lmp);

    if (estimator_type_ == "factor_graph") {
      FactorGraphEstimator::Params p;
      p.window_size                  = declare_parameter<int>("factor_graph.window_size", 10);
      p.sigma_gyro                   = declare_parameter<double>("factor_graph.sigma_gyro", 0.005);
      p.imu_xy_loose_sigma           = declare_parameter<double>("factor_graph.imu_xy_loose_sigma", 100.0);
      p.sigma_bias_prior             = declare_parameter<double>("factor_graph.sigma_bias_prior", 1e-3);
      p.bias_init_keyframes          = declare_parameter<int>("factor_graph.bias_init_keyframes", 20);
      p.use_wall_landmarks           = declare_parameter<bool>("factor_graph.use_wall_landmarks", false);
      p.wall_assoc_angle_gate_rad    = declare_parameter<double>("factor_graph.wall_assoc_angle_gate_rad", 0.17);
      p.wall_assoc_dist_gate_m       = declare_parameter<double>("factor_graph.wall_assoc_dist_gate_m", 0.30);
      p.sigma_wall_obs_yaw_rad       = declare_parameter<double>("factor_graph.sigma_wall_obs_yaw_rad", 0.02);
      p.sigma_wall_obs_d_m           = declare_parameter<double>("factor_graph.sigma_wall_obs_d_m", 0.05);
      p.sigma_wall_prior_yaw_rad     = declare_parameter<double>("factor_graph.sigma_wall_prior_yaw_rad", 1.0);
      p.sigma_wall_prior_d_m         = declare_parameter<double>("factor_graph.sigma_wall_prior_d_m", 10.0);
      estimator_ = std::make_unique<FactorGraphEstimator>(p);
    } else {
      EkfEstimator::Params p;
      p.sigma_gyro          = declare_parameter<double>("ekf.sigma_gyro", 0.005);
      p.sigma_gyro_bias     = declare_parameter<double>("ekf.sigma_gyro_bias", 1e-5);
      p.sigma_xy_process    = declare_parameter<double>("ekf.sigma_xy_process", 0.05);
      p.initial_bias_var    = declare_parameter<double>("ekf.initial_bias_var", 1e-4);
      p.imu_trust_threshold = declare_parameter<double>("ekf.imu_trust_threshold", 0.17);
      p.imu_trust_max       = declare_parameter<double>("ekf.imu_trust_max", 0.7);
      estimator_ = std::make_unique<EkfEstimator>(p);
    }

    csv_ = std::make_unique<CsvWriter>(csv_path_);

    if (rerun_enabled_) {
      const std::string app_id =
          declare_parameter<std::string>("rerun.app_id", "lio_odom");
      viz_ = std::make_unique<Viz>(app_id, rerun_mode_, rerun_save_path_);
    }
  }

  // -------------------- IO --------------------
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gt_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::TimerBase::SharedPtr diag_timer_;

  void createIO() {
    auto qos = rclcpp::SensorDataQoS();

    lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        lidar_topic_, qos,
        [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
          onLidar(msg);
        });
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, qos,
        [this](const sensor_msgs::msg::Imu::SharedPtr msg) { onImu(msg); });
    gt_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        gt_topic_, qos,
        [this](const nav_msgs::msg::Odometry::SharedPtr msg) { onGt(msg); });

    if (publish_odom_) {
      odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic_, 10);
    }

    diag_timer_ = create_wall_timer(
        std::chrono::seconds(2), [this]() { logRates(); });
    t_last_log_ = now();
  }

  // -------------------- callbacks --------------------
  void onImu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    ++imu_count_;
    ImuSample s;
    s.t = stampToSeconds(msg->header.stamp);
    s.gyro  = {msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z};
    s.accel = {msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z};
    deskewer_->pushImu(s);
    estimator_->integrateImu(s);
    // IMU traces commented out for Rerun back-pressure relief.
    // if (viz_) {
    //   viz_->setTime(s.t);
    //   viz_->logImu(s.gyro.z(), s.accel.x(), s.accel.y());
    // }
  }

  void onLidar(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    ++lidar_count_;
    const double t = stampToSeconds(msg->header.stamp);

    using clk = std::chrono::steady_clock;
    auto t_start = clk::now();
    auto stamp = t_start;
    auto since_last = [&](const std::string& name) {
      const auto now = clk::now();
      stage_stats_[name].add(
          std::chrono::duration<double, std::milli>(now - stamp).count());
      stamp = now;
    };

    // Convert to PCL.
    auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    pcl::fromROSMsg(*msg, *cloud);
    since_last("convert_pcl");

    // Pipeline (most modules are stubs on Day 0; will produce real numbers as
    // they get filled in over Days 1–3).
    auto deskewed   = deskewer_->deskew(cloud, t);
    since_last("deskew");
    auto cloud_2d   = preprocessor_->process(deskewed);
    since_last("preprocess");

    Pose2D pose;
    std::vector<Wall> walls_curr;

    if (plumbing_mode_) {
      // Day-0 throwaway: dense ICP frame-to-frame against previous cloud.
      // Purpose is to confirm the full pipeline produces a non-zero trajectory,
      // not to be a real submitted baseline.
      if (prev_cloud_ && !prev_cloud_->empty() && !cloud_2d->empty()) {
        pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
        icp.setInputSource(prev_cloud_);
        icp.setInputTarget(cloud_2d);
        icp.setMaxCorrespondenceDistance(1.0);
        icp.setMaximumIterations(20);
        icp.setTransformationEpsilon(1e-6);
        pcl::PointCloud<pcl::PointXYZ> aligned;
        icp.align(aligned);
        if (icp.hasConverged()) {
          const Eigen::Matrix4f T = icp.getFinalTransformation();
          Pose2D delta;
          delta.x   = T(0, 3);
          delta.y   = T(1, 3);
          delta.yaw = std::atan2(T(1, 0), T(0, 0));
          plumbing_pose_ = plumbing_pose_ * delta;
        }
      }
      prev_cloud_ = cloud_2d;
      pose = plumbing_pose_;
    } else {
      const WallObservation obs_curr = wall_extractor_->extract(cloud_2d);
      walls_curr = obs_curr.walls;   // for viz
      since_last("wall_extract");

      Pose2D delta_init = estimator_->predictedDelta();

      // Target — frame-to-frame uses prev_obs_; scan-to-local-map uses local_map.
      // Both branches return a WallObservation; the matcher knows which fields
      // it needs (walls in 2D mode, wall_points in 3D mode).
      const bool use_lm = use_local_map_ && local_map_->size() > 0;
      const WallObservation target_obs =
          use_lm ? local_map_->queryInFrame(estimator_->refPose())
                 : (prev_obs_ ? *prev_obs_ : WallObservation{});

      const bool target_has_walls = !target_obs.walls.empty();
      const bool target_has_points = target_obs.wall_points && !target_obs.wall_points->empty();

      if (target_has_walls || target_has_points) {
        const auto res = wall_matcher_->match(obs_curr, target_obs, delta_init);
        since_last("wall_match");
        if (res.ok) {
          estimator_->updateWallMatch(res.delta, res.covariance, t);
        }
      }
      // Walls-as-landmarks: ingest the per-scan wall summaries as observations.
      // No-op for EKF; the FactorGraphEstimator only acts on this when its
      // use_wall_landmarks param is true.
      estimator_->addWallObservations(walls_curr, t);
      since_last("estimator_update");

      prev_obs_ = obs_curr;
      local_map_->addObservation(obs_curr, estimator_->currentPose());
      pose = estimator_->currentPose();
    }

    csv_->write(t, pose);
    publishOdom(pose, msg->header.stamp);
    since_last("csv_publish");
    if (viz_) {
      viz_->setTime(t);
      // Trimmed for Rerun back-pressure: only preprocessed cloud + walls.
      // viz_->logPointCloud("scan/raw", *cloud);
      viz_->logPointCloud("scan/preprocessed", *cloud_2d);
      viz_->logWalls("walls/current", walls_curr);
      // viz_->logPose("pose/estimate", pose);
      since_last("viz");
    }

    // Total per-scan time.
    stage_stats_["TOTAL"].add(
        std::chrono::duration<double, std::milli>(clk::now() - t_start).count());
  }

  void onGt(const nav_msgs::msg::Odometry::SharedPtr msg) {
    ++gt_count_;
    // GT pose viz commented out for Rerun back-pressure relief.
    // if (!viz_) return;
    // Pose2D p;
    // p.x = msg->pose.pose.position.x;
    // p.y = msg->pose.pose.position.y;
    // p.yaw = quatToYaw(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
    //                   msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
    // viz_->setTime(stampToSeconds(msg->header.stamp));
    // viz_->logPose("pose/groundtruth", p);
    (void)msg;
  }

  void publishOdom(const Pose2D& pose, const builtin_interfaces::msg::Time& stamp) {
    if (!odom_pub_) return;
    nav_msgs::msg::Odometry m;
    m.header.stamp = stamp;
    m.header.frame_id = "odom";
    m.child_frame_id = "base_link";
    m.pose.pose.position.x = pose.x;
    m.pose.pose.position.y = pose.y;
    const double half = 0.5 * pose.yaw;
    m.pose.pose.orientation.z = std::sin(half);
    m.pose.pose.orientation.w = std::cos(half);
    odom_pub_->publish(m);
  }

  void logRates() {
    const auto t = now();
    const double dt = (t - t_last_log_).seconds();
    if (dt <= 0.0) return;
    const double lidar_rate = lidar_count_ / dt;
    RCLCPP_INFO(get_logger(),
                "rates | lidar=%.1f Hz | imu=%.1f Hz | gt=%.1f Hz",
                lidar_rate, imu_count_ / dt, gt_count_ / dt);
    total_lidar_seen_ += lidar_count_;
    lidar_count_ = imu_count_ = gt_count_ = 0;
    t_last_log_ = t;

    // End-of-bag detection: lidar dropped to 0 Hz after we had been receiving
    // scans → bag finished playing. Dump runtime stats while the node is still
    // alive (more reliable than relying on destructor flush during SIGINT).
    if (!stats_dumped_ && total_lidar_seen_ > 100 && lidar_rate < 0.5) {
      dumpRuntimeStats();
      stats_dumped_ = true;
    }
  }

  void dumpRuntimeStats() {
    if (stage_stats_.empty()) return;
    RCLCPP_INFO(get_logger(),
                "==== Runtime summary (%zu scans) ====", total_lidar_seen_);
    RCLCPP_INFO(get_logger(),
                "%-20s %10s %10s %10s %10s",
                "stage", "mean(ms)", "p50(ms)", "p95(ms)", "max(ms)");
    std::vector<std::string> order;
    for (auto& kv : stage_stats_) {
      if (kv.first != "TOTAL") order.push_back(kv.first);
    }
    if (stage_stats_.count("TOTAL")) order.push_back("TOTAL");
    for (const auto& key : order) {
      auto& s = stage_stats_[key];
      RCLCPP_INFO(get_logger(),
                  "%-20s %10.3f %10.3f %10.3f %10.3f",
                  key.c_str(), s.mean(), s.percentile(0.50),
                  s.percentile(0.95), s.max());
    }
    if (stage_stats_.count("TOTAL")) {
      const double mean_ms = stage_stats_["TOTAL"].mean();
      const double p95_ms = stage_stats_["TOTAL"].percentile(0.95);
      if (mean_ms > 0.0) {
        RCLCPP_INFO(get_logger(),
                    "Effective throughput: %.1f Hz (mean) | %.1f Hz (p95)",
                    1000.0 / mean_ms, 1000.0 / std::max(1e-6, p95_ms));
      }
    }
    // Also write to CSV file (persists across container shutdown).
    std::ofstream f(runtime_stats_path_);
    if (f) {
      f << "stage,n,mean_ms,p50_ms,p95_ms,max_ms\n";
      for (const auto& key : order) {
        const auto& s = stage_stats_[key];
        f << key << "," << s.samples.size() << ","
          << s.mean() << "," << s.percentile(0.50) << ","
          << s.percentile(0.95) << "," << s.max() << "\n";
      }
      RCLCPP_INFO(get_logger(),
                  "Runtime stats written to %s", runtime_stats_path_.c_str());
    }
  }
};

}  // namespace lio_odom

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<lio_odom::OdometryNode>());
  rclcpp::shutdown();
  return 0;
}
