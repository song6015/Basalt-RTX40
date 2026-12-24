#include "models/mistral5/ablate.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using basalt::models::mistral5::load_edits;

int main(int argc, char** argv) {
    if (argc == 2) {
        const auto edits = load_edits(argv[1]);
        for (size_t i = 0; i < edits.size(); ++i)
            if (edits[i].strengths.size() != (i >= 8 && i <= 35 ? 3u : 0u)) return 1;
        std::puts("28 paired rank-3 blocks, 8..35");
        return 0;
    }
    const char* path = "mistral5_ablate_test.safetensors";
    const auto accepts = [&](int width, float norm, bool pair, float strength) {
        std::string h = R"({"B.8":{"dtype":"F32","shape":[)" + std::to_string(width) +
                        R"(,3],"data_offsets":[0,36864]})";
        if (pair) h += R"(,"s.8":{"dtype":"F32","shape":[3],"data_offsets":[36864,36876]})";
        h += "}";
        uint64_t n = h.size();
        std::vector<float> data(9216 + (pair ? 3 : 0));
        data[0] = norm;
        data[4] = data[8] = 1;
        if (pair) data.back() = strength;
        std::ofstream f(path, std::ios::binary);
        f.write((char*) &n, 8).write(h.data(), n).write((char*) data.data(), data.size() * 4);
        f.close();
        try {
            const auto edits = load_edits(path);
            if (edits[8].basis.at(3073) != 1 || edits[8].strengths.at(2) != strength) throw std::logic_error("transpose");
            return true;
        } catch (const std::runtime_error&) { return false; }
    };
    const bool ok = accepts(3072, 1, true, -1) && !accepts(3071, 1, true, 1) &&
                    !accepts(3072, 2, true, 1) && !accepts(3072, 1, false, 1) && !accepts(3072, 1, true, 11);
    std::remove(path);
    return ok ? 0 : 1;
}
