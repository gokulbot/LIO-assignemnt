#pragma once

#include <fstream>
#include <string>

#include "lio_odom/types.hpp"

namespace lio_odom {

/// Append-only CSV writer. Header: t,x,y,yaw
class CsvWriter {
 public:
  explicit CsvWriter(const std::string& path);
  ~CsvWriter();

  CsvWriter(const CsvWriter&) = delete;
  CsvWriter& operator=(const CsvWriter&) = delete;

  void write(double t, const Pose2D& pose);

 private:
  std::ofstream out_;
};

}  // namespace lio_odom
