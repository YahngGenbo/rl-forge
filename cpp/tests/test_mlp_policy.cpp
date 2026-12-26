#include "rl_deploy/mlp_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                               \
    do {                                                                               \
        if (!(condition)) {                                                            \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " #condition "\n"; \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

#define CHECK_NEAR(actual, expected, tolerance)                                        \
    do {                                                                               \
        const double actual_value = static_cast<double>(actual);                       \
        const double expected_value = static_cast<double>(expected);                   \
        if (!(std::fabs(actual_value - expected_value) <= (tolerance))) {              \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " #actual " = "  \
                      << actual_value << ", expected " << expected_value << '\n';      \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

#define CHECK_THROWS(expression, exception_type)                                       \
    do {                                                                               \
        bool caught = false;                                                           \
        try {                                                                          \
            (void)(expression);                                                        \
        } catch (const exception_type&) {                                              \
            caught = true;                                                             \
        } catch (const std::exception& error) {                                        \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " #expression    \
                      << " threw unexpected std::exception: " << error.what() << '\n'; \
            ++g_failures;                                                              \
            break;                                                                     \
        }                                                                              \
        if (!caught) {                                                                 \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " #expression    \
                      << " did not throw " #exception_type "\n";                       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

class BytesBuilder {
public:
    void magic() {
        bytes_.push_back(static_cast<std::uint8_t>('R'));
        bytes_.push_back(static_cast<std::uint8_t>('L'));
        bytes_.push_back(static_cast<std::uint8_t>('P'));
        bytes_.push_back(static_cast<std::uint8_t>('1'));
    }

    void u32(std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) {
            bytes_.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
        }
    }

    void f32(float value) {
        static_assert(sizeof(float) == sizeof(std::uint32_t), "requires 32-bit float");
        std::uint32_t bits = 0U;
        std::memcpy(&bits, &value, sizeof(bits));
        u32(bits);
    }

    std::vector<std::uint8_t>& data() { return bytes_; }
    const std::vector<std::uint8_t>& data() const { return bytes_; }

private:
    std::vector<std::uint8_t> bytes_;
};

rl_deploy::MLPPolicy load(const std::vector<std::uint8_t>& bytes) {
    return rl_deploy::MLPPolicy::from_bytes(bytes.data(), bytes.size());
}

// 2 -> 2 (tanh) -> 1 (identity)
BytesBuilder make_tiny_policy() {
    BytesBuilder builder;
    builder.magic();
    builder.u32(1U);  // version
    builder.u32(2U);  // input dim
    builder.u32(1U);  // output dim
    builder.u32(2U);  // layer count

    builder.u32(2U);
    builder.u32(2U);
    builder.u32(2U);  // tanh
    for (float value : {1.0F, -2.0F, 0.5F, 3.0F}) {
        builder.f32(value);
    }
    builder.f32(0.25F);
    builder.f32(-0.5F);

    builder.u32(2U);
    builder.u32(1U);
    builder.u32(0U);  // identity
    for (float value : {2.0F, -1.0F}) {
        builder.f32(value);
    }
    builder.f32(0.1F);
    return builder;
}

// 2 -> 3 (relu)
BytesBuilder make_relu_policy() {
    BytesBuilder builder;
    builder.magic();
    builder.u32(1U);
    builder.u32(2U);
    builder.u32(3U);
    builder.u32(1U);

    builder.u32(2U);
    builder.u32(3U);
    builder.u32(1U);  // relu
    for (float value : {1.0F, -2.0F, 0.5F, 3.0F, -1.0F, -1.0F}) {
        builder.f32(value);
    }
    for (float value : {0.25F, -0.5F, 2.0F}) {
        builder.f32(value);
    }
    return builder;
}

void test_metadata_and_tanh_identity_forward() {
    const auto policy = load(make_tiny_policy().data());
    CHECK(policy.input_dim() == 2U);
    CHECK(policy.output_dim() == 1U);
    CHECK(policy.num_layers() == 2U);
    CHECK(policy.parameter_count() == 9U);

    const auto out_a = policy.forward(std::vector<float>{0.5F, -1.5F});
    CHECK(out_a.size() == 1U);
    CHECK_NEAR(out_a[0], 3.0976390838623047, 1e-6);

    const float observation_b[2] = {1.0F, 2.0F};
    const auto out_b = policy.forward(observation_b, 2U);
    CHECK_NEAR(out_b[0], -2.883707284927368, 1e-6);

    const auto out_c = policy.forward(std::vector<float>{0.0F, 0.0F});
    CHECK_NEAR(out_c[0], 1.0519545078277588, 1e-6);
}

void test_relu_forward() {
    const auto policy = load(make_relu_policy().data());
    CHECK(policy.output_dim() == 3U);

    const auto out_a = policy.forward(std::vector<float>{0.5F, -1.5F});
    CHECK(out_a.size() == 3U);
    CHECK_NEAR(out_a[0], 3.75, 1e-6);
    CHECK_NEAR(out_a[1], 0.0, 1e-6);
    CHECK_NEAR(out_a[2], 3.0, 1e-6);

    const auto out_b = policy.forward(std::vector<float>{1.0F, 2.0F});
    CHECK_NEAR(out_b[0], 0.0, 1e-6);
    CHECK_NEAR(out_b[1], 6.0, 1e-6);
    CHECK_NEAR(out_b[2], 0.0, 1e-6);
}

void test_file_loading_roundtrip() {
    const auto bytes = make_tiny_policy().data();
    const std::string path = "rl_deploy_test_policy.tmp.rlp";
    {
        std::ofstream file(path, std::ios::binary);
        file.write(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
        CHECK(file.good());
    }

    const auto policy = rl_deploy::MLPPolicy::from_file(path);
    CHECK(policy.num_layers() == 2U);
    const auto output = policy.forward(std::vector<float>{0.5F, -1.5F});
    CHECK_NEAR(output[0], 3.0976390838623047, 1e-6);

    std::remove(path.c_str());
    CHECK_THROWS(
        rl_deploy::MLPPolicy::from_file("rl_deploy_missing_policy_file.rlp"),
        rl_deploy::PolicyError);
}

void test_corrupt_data_is_rejected() {
    const auto valid = make_tiny_policy().data();
    const std::uint8_t empty = 0U;
    CHECK_THROWS(rl_deploy::MLPPolicy::from_bytes(nullptr, 0U), rl_deploy::PolicyError);
    CHECK_THROWS(rl_deploy::MLPPolicy::from_bytes(&empty, 1U), rl_deploy::PolicyError);

    auto bad_magic = valid;
    bad_magic[0] = static_cast<std::uint8_t>('X');
    CHECK_THROWS(load(bad_magic), rl_deploy::PolicyError);

    auto bad_version = valid;
    bad_version[4] = 2U;
    CHECK_THROWS(load(bad_version), rl_deploy::PolicyError);

    auto trailing = valid;
    trailing.push_back(0U);
    CHECK_THROWS(load(trailing), rl_deploy::PolicyError);

    for (const std::size_t size : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{4},
                                   std::size_t{19}, std::size_t{20}, std::size_t{32},
                                   valid.size() - 1U}) {
        CHECK_THROWS(
            rl_deploy::MLPPolicy::from_bytes(valid.data(), size), rl_deploy::PolicyError);
    }
}

void test_invalid_headers_and_layers_are_rejected() {
    auto unknown_activation = make_tiny_policy().data();
    unknown_activation[28] = 99U;
    CHECK_THROWS(load(unknown_activation), rl_deploy::PolicyError);

    auto non_finite_weight = make_tiny_policy().data();
    non_finite_weight[32] = 0x00U;
    non_finite_weight[33] = 0x00U;
    non_finite_weight[34] = 0xC0U;
    non_finite_weight[35] = 0x7FU;  // quiet NaN
    CHECK_THROWS(load(non_finite_weight), rl_deploy::PolicyError);

    BytesBuilder zero_layers;
    zero_layers.magic();
    zero_layers.u32(1U);
    zero_layers.u32(2U);
    zero_layers.u32(1U);
    zero_layers.u32(0U);
    CHECK_THROWS(load(zero_layers.data()), rl_deploy::PolicyError);

    BytesBuilder too_many_layers;
    too_many_layers.magic();
    too_many_layers.u32(1U);
    too_many_layers.u32(2U);
    too_many_layers.u32(1U);
    too_many_layers.u32(65U);
    CHECK_THROWS(load(too_many_layers.data()), rl_deploy::PolicyError);

    BytesBuilder zero_input_dim;
    zero_input_dim.magic();
    zero_input_dim.u32(1U);
    zero_input_dim.u32(0U);
    zero_input_dim.u32(1U);
    zero_input_dim.u32(1U);
    CHECK_THROWS(load(zero_input_dim.data()), rl_deploy::PolicyError);

    BytesBuilder zero_layer_dim;
    zero_layer_dim.magic();
    zero_layer_dim.u32(1U);
    zero_layer_dim.u32(2U);
    zero_layer_dim.u32(1U);
    zero_layer_dim.u32(1U);
    zero_layer_dim.u32(2U);
    zero_layer_dim.u32(0U);
    zero_layer_dim.u32(0U);
    CHECK_THROWS(load(zero_layer_dim.data()), rl_deploy::PolicyError);

    BytesBuilder mismatched_chain;
    mismatched_chain.magic();
    mismatched_chain.u32(1U);
    mismatched_chain.u32(2U);
    mismatched_chain.u32(1U);
    mismatched_chain.u32(2U);
    mismatched_chain.u32(2U);
    mismatched_chain.u32(2U);
    mismatched_chain.u32(0U);
    for (int index = 0; index < 6; ++index) {
        mismatched_chain.f32(0.0F);
    }
    mismatched_chain.u32(3U);
    mismatched_chain.u32(1U);
    mismatched_chain.u32(0U);
    for (int index = 0; index < 4; ++index) {
        mismatched_chain.f32(0.0F);
    }
    CHECK_THROWS(load(mismatched_chain.data()), rl_deploy::PolicyError);

    auto output_dim_mismatch = make_relu_policy().data();
    output_dim_mismatch[12] = 2U;  // header declares output_dim = 2, layer outputs 3
    CHECK_THROWS(load(output_dim_mismatch), rl_deploy::PolicyError);

    BytesBuilder huge_truncated;
    huge_truncated.magic();
    huge_truncated.u32(1U);
    huge_truncated.u32(0xFFFFFFFFU);
    huge_truncated.u32(1U);
    huge_truncated.u32(1U);
    huge_truncated.u32(0xFFFFFFFFU);
    huge_truncated.u32(1U);
    huge_truncated.u32(0U);
    CHECK_THROWS(load(huge_truncated.data()), rl_deploy::PolicyError);
}

void test_forward_rejects_wrong_input() {
    const auto policy = load(make_tiny_policy().data());
    CHECK_THROWS(policy.forward(std::vector<float>{1.0F}), std::invalid_argument);
    CHECK_THROWS(
        policy.forward(std::vector<float>{1.0F, 2.0F, 3.0F}), std::invalid_argument);
    CHECK_THROWS(policy.forward(nullptr, 2U), std::invalid_argument);

    const rl_deploy::MLPPolicy empty_policy;
    CHECK_THROWS(empty_policy.forward(std::vector<float>{}), rl_deploy::PolicyError);
}

}  // namespace

int main() {
    test_metadata_and_tanh_identity_forward();
    test_relu_forward();
    test_file_loading_roundtrip();
    test_corrupt_data_is_rejected();
    test_invalid_headers_and_layers_are_rejected();
    test_forward_rejects_wrong_input();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All rl_deploy C++ tests passed\n";
    return 0;
}
