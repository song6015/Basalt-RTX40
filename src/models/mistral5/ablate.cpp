#include "models/mistral5/ablate.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

constexpr size_t width = 3072;

uint64_t number(const core::Json& j) {
    if (j.type != core::Json::Type::Int || j.neg) throw std::runtime_error("expected unsigned tensor dimension or offset");
    return j.u;
}

void transpose_basis(Edit& edit, const std::vector<float>& data, size_t rank) {
    edit.basis.resize(data.size());
    for (size_t k = 0; k < rank; ++k) {
        float* v = edit.basis.data() + k * width;
        for (size_t i = 0; i < width; ++i) v[i] = data[i * rank + k];
        for (size_t j = 0; j <= k; ++j) {
            double dot = 0;
            for (size_t i = 0; i < width; ++i) dot += (double) v[i] * edit.basis[j * width + i];
            if (std::abs(dot - (j == k ? 1.0 : 0.0)) > 1e-3) throw std::runtime_error("non-orthonormal basis");
        }
    }
}

}  // namespace

std::array<Edit, 40> load_edits(const std::string& path) {
    std::ifstream file(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path);
    const auto size = file.tellg();
    file.seekg(0);
    uint64_t length = 0;
    if (!file.read(reinterpret_cast<char*>(&length), 8) || !length || length > (1u << 20) ||
        size < std::streamoff(8 + length)) throw std::runtime_error("invalid safetensors header length");
    std::string header(length, ' ');
    core::Json root;
    std::string error;
    if (!file.read(header.data(), length) || header.front() != '{' ||
        !core::parse_json(header.data(), header.size(), root, error, true) || !root.is_object())
        throw std::runtime_error("invalid safetensors header: " + error);

    std::array<Edit, 40> edits{};
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    const uint64_t bytes = (uint64_t) size - 8 - length;
    for (const auto& [key, t] : root.members) {
        if (key == "__metadata__") {
            if (!t.is_object()) throw std::runtime_error("invalid metadata");
            for (const auto& field : t.members)
                if (!field.second.is_string()) throw std::runtime_error("invalid metadata value");
            continue;
        }
        if (key.size() < 3 || key.size() > 4 || (key[0] != 'B' && key[0] != 's') || key[1] != '.' ||
            key.find_first_not_of("0123456789", 2) != std::string::npos || (key.size() == 4 && key[2] == '0'))
            throw std::runtime_error("unknown tensor " + key);
        const size_t block = std::stoul(key.substr(2));
        if (block >= edits.size()) throw std::runtime_error("block out of range: " + key);
        const bool basis = key[0] == 'B';
        const auto *dtype = t.get("dtype"), *shape = t.get("shape"), *offsets = t.get("data_offsets");
        if (t.members.size() != 3 || !dtype || dtype->s != "F32" || !shape || !shape->is_array() ||
            shape->count != (basis ? 2u : 1u) || (basis && number(shape->items[0]) != width) ||
            !offsets || !offsets->is_array() || offsets->count != 2)
            throw std::runtime_error("invalid F32 tensor descriptor: " + key);
        const auto rank = number(shape->items.back());
        const auto first = number(offsets->items[0]), last = number(offsets->items[1]);
        if (rank < 1 || rank > 4 || last > bytes || first > last || last - first != rank * (basis ? width : 1) * 4)
            throw std::runtime_error("invalid rank or offsets: " + key);
        ranges.emplace_back(first, last);
        std::vector<float> data((last - first) / 4);
        file.seekg(8 + length + first);
        if (!file.read(reinterpret_cast<char*>(data.data()), last - first)) throw std::runtime_error("truncated " + key);
        for (float v : data)
            if (!std::isfinite(v) || (!basis && std::abs(v) > 10)) throw std::runtime_error("invalid value: " + key);
        if (basis) transpose_basis(edits[block], data, rank);
        else edits[block].strengths = std::move(data);
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t end = 0;
    for (const auto& range : ranges) {
        if (range.first != end) throw std::runtime_error("overlapping or gapped tensors");
        end = range.second;
    }
    if (!end || end != bytes) throw std::runtime_error("empty or incomplete tensor data");
    for (size_t i = 0; i < edits.size(); ++i)
        if (edits[i].basis.size() != width * edits[i].strengths.size())
            throw std::runtime_error("unpaired or mismatched B/s at block " + std::to_string(i));
    return edits;
}

}  // namespace basalt::models::mistral5
