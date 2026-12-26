#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace tienkung_policy_runner {

class OnnxPolicy {
public:
  OnnxPolicy(const std::string & policy_path, const std::string & device);
  ~OnnxPolicy();
  OnnxPolicy(OnnxPolicy &&) noexcept;
  OnnxPolicy & operator=(OnnxPolicy &&) noexcept;
  OnnxPolicy(const OnnxPolicy &) = delete;
  OnnxPolicy & operator=(const OnnxPolicy &) = delete;

  Eigen::VectorXf infer(const Eigen::VectorXf & observation);
  const std::vector<int64_t> & input_shape() const noexcept;
  const std::vector<int64_t> & output_shape() const noexcept;
  std::optional<std::string> custom_metadata(const std::string & key) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tienkung_policy_runner