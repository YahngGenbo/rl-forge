#include "rl_deploy/mlp_policy.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rl_deploy {
namespace {

constexpr std::uint32_t kFormatVersion = 1U;
constexpr std::uint32_t kMaxLayers = 64U;
constexpr std::uint8_t kMagic[4] = {0x52, 0x4C, 0x50, 0x31};  // "RLP1"

class Reader {
public:
    Reader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    std::size_t remaining() const noexcept { return size_ - position_; }

    std::uint32_t read_u32() {
        ensure(4U);
        const std::uint8_t* p = data_ + position_;
        position_ += 4U;
        return static_cast<std::uint32_t>(p[0]) |
               (static_cast<std::uint32_t>(p[1]) << 8U) |
               (static_cast<std::uint32_t>(p[2]) << 16U) |
               (static_cast<std::uint32_t>(p[3]) << 24U);
    }

    float read_f32() {
        static_assert(sizeof(float) == sizeof(std::uint32_t), "RLP1 requires 32-bit float");
        const std::uint32_t bits = read_u32();
        float value = 0.0F;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

private:
    void ensure(std::size_t count) const {
        if (count > remaining()) {
            throw PolicyError("Policy data is truncated");
        }
    }

    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t position_ = 0;
};

std::string layer_prefix(std::size_t index) {
    return "Layer " + std::to_string(index) + ": ";
}

}  // namespace

MLPPolicy MLPPolicy::from_bytes(const std::uint8_t* data, std::size_t size) {
    if (data == nullptr || size == 0U) {
        throw PolicyError("Policy data is empty");
    }
    if (size < sizeof(kMagic)) {
        throw PolicyError("Policy data is truncated: missing magic");
    }
    if (std::memcmp(data, kMagic, sizeof(kMagic)) != 0) {
        throw PolicyError("Invalid policy magic: expected 'RLP1'");
    }

    Reader reader(data + sizeof(kMagic), size - sizeof(kMagic));
    const std::uint32_t version = reader.read_u32();
    if (version != kFormatVersion) {
        throw PolicyError("Unsupported policy format version: " + std::to_string(version));
    }

    MLPPolicy policy;
    policy.input_dim_ = reader.read_u32();
    policy.output_dim_ = reader.read_u32();
    const std::uint32_t num_layers = reader.read_u32();

    if (num_layers == 0U || num_layers > kMaxLayers) {
        throw PolicyError(
            "Number of layers must be between 1 and " + std::to_string(kMaxLayers) +
            ", got " + std::to_string(num_layers));
    }
    if (policy.input_dim_ == 0U || policy.output_dim_ == 0U) {
        throw PolicyError("Policy input and output dimensions must be positive");
    }

    policy.layers_.reserve(num_layers);
    std::uint32_t previous_out = policy.input_dim_;
    for (std::uint32_t index = 0U; index < num_layers; ++index) {
        Layer layer;
        layer.in_dim = reader.read_u32();
        layer.out_dim = reader.read_u32();
        const std::uint32_t activation_id = reader.read_u32();

        if (layer.in_dim == 0U || layer.out_dim == 0U) {
            throw PolicyError(layer_prefix(index) + "dimensions must be positive");
        }
        if (layer.in_dim != previous_out) {
            throw PolicyError(
                layer_prefix(index) + "expected " + std::to_string(previous_out) +
                " inputs, got " + std::to_string(layer.in_dim));
        }
        if (activation_id > static_cast<std::uint32_t>(Activation::Tanh)) {
            throw PolicyError(
                layer_prefix(index) + "unknown activation id " +
                std::to_string(activation_id));
        }
        layer.activation = static_cast<Activation>(activation_id);

        const std::uint64_t weight_count =
            static_cast<std::uint64_t>(layer.in_dim) * static_cast<std::uint64_t>(layer.out_dim);
        const std::uint64_t float_count = weight_count + static_cast<std::uint64_t>(layer.out_dim);
        if (float_count > static_cast<std::uint64_t>(reader.remaining() / sizeof(float))) {
            throw PolicyError(layer_prefix(index) + "policy data is truncated");
        }

        layer.weights.resize(static_cast<std::size_t>(weight_count));
        for (float& weight : layer.weights) {
            weight = reader.read_f32();
            if (!std::isfinite(weight)) {
                throw PolicyError(layer_prefix(index) + "weights contain a non-finite value");
            }
        }
        layer.bias.resize(static_cast<std::size_t>(layer.out_dim));
        for (float& bias_value : layer.bias) {
            bias_value = reader.read_f32();
            if (!std::isfinite(bias_value)) {
                throw PolicyError(layer_prefix(index) + "bias contains a non-finite value");
            }
        }

        policy.parameter_count_ += layer.weights.size() + layer.bias.size();
        previous_out = layer.out_dim;
        policy.layers_.push_back(std::move(layer));
    }

    if (previous_out != policy.output_dim_) {
        throw PolicyError(
            "Last layer outputs " + std::to_string(previous_out) +
            " values but header declares " + std::to_string(policy.output_dim_));
    }
    if (reader.remaining() != 0U) {
        throw PolicyError(
            "Policy data contains " + std::to_string(reader.remaining()) + " trailing bytes");
    }
    return policy;
}

MLPPolicy MLPPolicy::from_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw PolicyError("Cannot open policy file: " + path);
    }
    const std::streampos end_position = file.tellg();
    if (end_position < 0) {
        throw PolicyError("Cannot determine policy file size: " + path);
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(end_position);
    if (file_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw PolicyError("Policy file is too large for this platform: " + path);
    }

    std::vector<std::uint8_t> buffer(static_cast<std::size_t>(file_size));
    file.seekg(0, std::ios::beg);
    if (!buffer.empty()) {
        file.read(
            reinterpret_cast<char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size()));
        if (!file) {
            throw PolicyError("Failed to read policy file: " + path);
        }
    }
    return from_bytes(buffer.data(), buffer.size());
}

std::vector<float> MLPPolicy::forward(const std::vector<float>& observation) const {
    return forward(observation.data(), observation.size());
}

std::vector<float> MLPPolicy::forward(const float* observation, std::size_t size) const {
    if (layers_.empty()) {
        throw PolicyError("Cannot run inference with an uninitialized policy");
    }
    if (size != static_cast<std::size_t>(input_dim_)) {
        throw std::invalid_argument(
            "Observation dimension mismatch: expected " + std::to_string(input_dim_) +
            ", got " + std::to_string(size));
    }
    if (observation == nullptr) {
        throw std::invalid_argument("Observation pointer must not be null");
    }

    std::vector<float> current(observation, observation + size);
    std::vector<float> next;
    for (const Layer& layer : layers_) {
        next.assign(static_cast<std::size_t>(layer.out_dim), 0.0F);
        for (std::uint32_t out_index = 0U; out_index < layer.out_dim; ++out_index) {
            const std::size_t row_offset =
                static_cast<std::size_t>(out_index) * static_cast<std::size_t>(layer.in_dim);
            const float* row = layer.weights.data() + row_offset;
            float accumulator = layer.bias[out_index];
            for (std::uint32_t in_index = 0U; in_index < layer.in_dim; ++in_index) {
                accumulator += row[in_index] * current[in_index];
            }
            switch (layer.activation) {
                case Activation::Identity:
                    break;
                case Activation::ReLU:
                    accumulator = accumulator > 0.0F ? accumulator : 0.0F;
                    break;
                case Activation::Tanh:
                    accumulator = std::tanh(accumulator);
                    break;
            }
            next[out_index] = accumulator;
        }
        current.swap(next);
    }
    return current;
}

}  // namespace rl_deploy
