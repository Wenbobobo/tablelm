#include <cstdint>
#include <iostream>
#include <vector>

static inline uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t hash_tuple(uint64_t ch, const std::vector<uint64_t>& vals) {
    uint64_t h = splitmix64(ch + 1ULL);
    for (uint64_t v : vals) {
        h = splitmix64(h ^ (v + 0x9E3779B97F4A7C15ULL));
    }
    return h;
}

int main() {
    uint64_t ch, n;
    while (std::cin >> ch >> n) {
        std::vector<uint64_t> vals(n);
        for (uint64_t i = 0; i < n; ++i) std::cin >> vals[i];
        std::cout << hash_tuple(ch, vals) << "\n";
    }
    return 0;
}
