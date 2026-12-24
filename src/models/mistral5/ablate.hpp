#pragma once

#include <array>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Edit {
    std::vector<float> basis;  // [rank, 3072]
    std::vector<float> strengths;
};

std::array<Edit, 40> load_edits(const std::string& path);

}  // namespace basalt::models::mistral5
