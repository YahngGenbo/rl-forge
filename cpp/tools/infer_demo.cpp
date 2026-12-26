#include "rl_deploy/mlp_policy.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: rl_deploy_infer <policy.rlp> <obs_0> ... <obs_N>\n";
        return 2;
    }

    try {
        const rl_deploy::MLPPolicy policy = rl_deploy::MLPPolicy::from_file(argv[1]);
        std::vector<float> observation;
        observation.reserve(static_cast<std::size_t>(argc - 2));
        for (int index = 2; index < argc; ++index) {
            const std::string token(argv[index]);
            std::size_t consumed = 0U;
            const float value = std::stof(token, &consumed);
            if (consumed != token.size() || !std::isfinite(value)) {
                throw std::invalid_argument("invalid observation value: " + token);
            }
            observation.push_back(value);
        }

        const std::vector<float> action = policy.forward(observation);
        std::cout << std::setprecision(9);
        for (std::size_t index = 0U; index < action.size(); ++index) {
            if (index != 0U) {
                std::cout << ' ';
            }
            std::cout << action[index];
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
