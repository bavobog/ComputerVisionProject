#include "code/bench/AllocCounter.h"
#include "code/test/check.h"

#include <iostream>
#include <new>
#include <vector>

namespace {

// Stores each pointer where the optimizer must assume it is read, so new/delete pairs are not elided.
void* volatile g_sink = nullptr;

struct alignas(64) Wide {
    char bytes[64];
};

} // namespace

int main() {
    AllocSnapshot before = allocSnapshot();
    int* one = new int(7);
    g_sink = one;
    AllocSnapshot used = allocSnapshot() - before;
    CHECK(used.count == 1 && used.bytes == sizeof(int));
    delete one;

    before = allocSnapshot();
    double* many = new double[100];
    g_sink = many;
    used = allocSnapshot() - before;
    CHECK(used.count == 1 && used.bytes >= 100 * sizeof(double));
    delete[] many;

    before = allocSnapshot();
    Wide* wide = new Wide;
    g_sink = wide;
    used = allocSnapshot() - before;
    CHECK(used.count == 1 && used.bytes == sizeof(Wide));
    CHECK(reinterpret_cast<std::uintptr_t>(wide) % alignof(Wide) == 0);
    delete wide;

    before = allocSnapshot();
    int* quiet = new (std::nothrow) int(3);
    g_sink = quiet;
    used = allocSnapshot() - before;
    CHECK(used.count == 1);
    delete quiet;

    before = allocSnapshot();
    std::vector<float> buffer(1000);
    g_sink = buffer.data();
    used = allocSnapshot() - before;
    CHECK(used.count == kAllocsPerVector && used.bytes >= 1000 * sizeof(float));

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
