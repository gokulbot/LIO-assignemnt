#include "lio_odom/csv_writer.hpp"

#include <iomanip>

namespace lio_odom {

CsvWriter::CsvWriter(const std::string& path) : out_(path) {
  if (out_) {
    out_ << "t,x,y,yaw\n";
    out_ << std::fixed << std::setprecision(9);
  }
}

CsvWriter::~CsvWriter() = default;

void CsvWriter::write(double t, const Pose2D& pose) {
  if (!out_) return;
  out_ << t << "," << pose.x << "," << pose.y << "," << pose.yaw << "\n";
  out_.flush();
}

}  // namespace lio_odom
