#ifndef RL_DEPLOY_MLP_POLICY_HPP
#define RL_DEPLOY_MLP_POLICY_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rl_deploy {

/// Raised when policy bytes or files are malformed or cannot be read.
class PolicyError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Deterministic inference for a fully connected MLP policy.
///
/// Loads the ``RLP1`` binary format produced by
/// ``rl_lab.deploy.export_policy``. The runtime has no third-party dependencies
/// and performs single-precision inference on flat observation vectors.
///
/// ``forward`` is const and uses only local scratch buffers, so concurrent calls
/// on a fully loaded policy are safe.
class MLPPolicy {
public:
    enum class Activation : std::uint32_t {
        Identity = 0,
        ReLU = 1,
        Tanh = 2,
    };

    struct Layer {
        std::uint32_t in_dim = 0;
        std::uint32_t out_dim = 0;
        Activation activation = Activation::Identity;
        /// Row-major weights with shape [out_dim][in_dim].
        std::vector<float> weights;
        std::vector<float> bias;
    };

    /// Load a policy from an in-memory ``RLP1`` blob (e.g. a generated header).
    ///
    /// Throws PolicyError if the blob is truncated, has a bad magic/version,
    /// contains unknown activations or non-finite parameters, or has trailing bytes.
    static MLPPolicy from_bytes(const std::uint8_t* data, std::size_t size);

    /// Load a policy from a file produced by ``export_policy``.
    static MLPPolicy from_file(const std::string& path);

    /// Run one forward pass. Throws std::invalid_argument on a dimension mismatch.
    std::vector<float> forward(const std::vector<float>& observation) const;

    /// Pointer overload for callers that already own a contiguous float buffer.
    std::vector<float> forward(const float* observation, std::size_t size) const;

    std::uint32_t input_dim() const noexcept { return input_dim_; }
    std::uint32_t output_dim() const noexcept { return output_dim_; }
    std::size_t num_layers() const noexcept { return layers_.size(); }
    std::size_t parameter_count() const noexcept { return parameter_count_; }

private:
    std::vector<Layer> layers_;
    std::uint32_t input_dim_ = 0;
    std::uint32_t output_dim_ = 0;
    std::size_t parameter_count_ = 0;
};

}  // namespace rl_deploy

#endif  // RL_DEPLOY_MLP_POLICY_HPP
