// Guard test: kittiLoader's operator new calls do not grow with the scan size, and it does not
// leak a file handle per call.
#include "code/bench/AllocCounter.h"
#include "code/test/check.h"
#include "taskA/PointCloud.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// One reserved points buffer per call. The loader's read buffer and FILE come from malloc,
// which AllocCounter does not see.
constexpr std::uint64_t kMaxAllocsPerCall = kAllocsPerVector;

std::string writeScan(const fs::path& dir, size_t records) {
    std::vector<float> values(records * 4, 1.0f);
    const fs::path path = dir / ("scan_" + std::to_string(records) + ".bin");
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    return path.string();
}

void testAllocationsDoNotGrowWithScanSize(const fs::path& dir) {
    for (size_t records : {1000, 120000}) {
        const std::string path = writeScan(dir, records);
        const AllocSnapshot before = allocSnapshot();
        PointCloud cloud = kittiLoader(path);
        const AllocSnapshot used = allocSnapshot() - before;
        std::cout << records << " records: " << used.count << " operator new calls, " << used.bytes << " bytes\n";
        CHECK(cloud.points.size() == records);
        CHECK(used.count <= kMaxAllocsPerCall);
    }
}

#ifdef __linux__
size_t openFileDescriptors() {
    return static_cast<size_t>(std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator{}));
}

void testNoFileHandleLeak(const fs::path& dir) {
    const std::string path = writeScan(dir, 10);
    const size_t before = openFileDescriptors();
    for (int i = 0; i < 50; ++i) kittiLoader(path);
    const size_t after = openFileDescriptors();
    std::cout << "open file descriptors: " << before << " before 50 loads, " << after << " after\n";
    CHECK(after == before);
}
#endif

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "imls_test_kittiLoaderAllocations";
    fs::create_directories(dir);

    testAllocationsDoNotGrowWithScanSize(dir);
#ifdef __linux__
    testNoFileHandleLeak(dir);
#endif

    fs::remove_all(dir);
    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
