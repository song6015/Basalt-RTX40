#include "models/mistral5/pack.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

int main() {
    // hybrid_layer_pattern from the Nano Preview params.json.
    const std::string pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<Block> blocks;
    int moe = 0, writers = 0;
    std::string error;
    if (pattern.size() != 72 || !parse_pattern(pattern, blocks, moe, error) || moe != 28 ||
        blocks.back().logical_block != 39) return 1;
    for (const Block& b : blocks)
        if (b.logical_block >= 8 && b.logical_block <= 35) writers += 1 + (b.moe >= 0 ? 2 : 0);
    if (writers != 72) return 1;
    Pack p;
    p.geo.n_moe = 1;
    p.geo.n_expert = 2;
    p.geo.n_latent = 768;
    p.geo.n_ff_exp = 2048;
    auto check = [&](const std::string& text, uint64_t size, bool expected) {
        p.experts_range.bytes = size;
        std::string err;
        if (parse_experts(text, p, err) == expected) return true;
        std::printf("unexpected result for %s (%s)\n", text.c_str(), err.c_str());
        return false;
    };
    const std::string header = "# experts v8: layer gu_type d_type offset slot_bytes up_type\n";
    const std::string layer = header + "0 164 165 0 1584128 164\n";
    const std::string first = "e 0 0 164 165 164 896000\n";
    const std::string second = "e 0 1 168 168 168 1584128\n";
    const auto mixed = layer + second + first;
    const uint64_t size = 896000 + 1584128;
    if (!check(mixed, size, true) || p.experts[0].expert_off[1] != 896000 || p.experts[0].d_type_of(0) != 165 ||
        !check(mixed + first, size, false) || !check(layer + first, size, false) ||
        !check(layer + first + "e 0 1 168 168 168 1\n", size, false) || !check(mixed, size - 1, false) ||
        !check(header + "0 164 165 0 896000 164\n", 1792000, true) ||
        !check(header + "0 164 165 0 896000 165\n", 1792000, false) ||
        !check(header + "0 164 165 0 896000 164\n" + first + second, size, false) ||
        !check("# experts v6: layer gu_type d_type offset blob_bytes\n0 39 39 0 1671168\n", 3342336, true)) return 1;
    p.geo.mtp_layers = 1;
    return check(mixed + "1 39 39 2480128 1671168 39\n", size + 3342336, true) ? 0 : 1;
}
