// Characterization test: pins the current behaviour of Task A's kittiLoader.
#include "code/PointCloud.h"
#include "code/test/check.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace {

void writeFloats(const fs::path& path, const std::vector<float>& values, size_t extraBytes = 0) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
    for (size_t i = 0; i < extraBytes; ++i) file.put('\0');
}

bool samePoint(const tPoint& p, float x, float y, float z, float reflectance) {
    return p.x == x && p.y == y && p.z == z && p.reflectance == reflectance;
}

void testRecordsAndReflectance(const fs::path& dir) {
    const fs::path bin = dir / "two.bin";
    writeFloats(bin, {1, 2, 3, 0.5f, -4, 5.5f, -6, 0.1f});

    PointCloud cloud;
    kittiLoader(bin.string(), cloud);
    CHECK(cloud.points.size() == 2);
    if (cloud.points.size() != 2) return;
    CHECK(samePoint(cloud.points[0], 1, 2, 3, 0.5f));
    CHECK(samePoint(cloud.points[1], -4, 5.5f, -6, 0.1f));
}

void testTrailingPartialRecordIsDropped(const fs::path& dir) {
    const fs::path bin = dir / "partial.bin";
    writeFloats(bin, {1, 2, 3, 4, 5, 6, 7}, 2);  // one record, then 3 floats and 2 stray bytes

    PointCloud cloud;
    kittiLoader(bin.string(), cloud);
    CHECK(cloud.points.size() == 1);
    if (!cloud.points.empty()) CHECK(samePoint(cloud.points[0], 1, 2, 3, 4));
}

void testReadsAtMost250kPoints(const fs::path& dir) {
    // The loader reads at most 250,000 records, the 1,000,000 floats its original buffer held.
    const size_t records = 250001;
    std::vector<float> values(records * 4);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 1000);
    const fs::path bin = dir / "large.bin";
    writeFloats(bin, values);

    PointCloud cloud;
    kittiLoader(bin.string(), cloud);
    CHECK(cloud.points.size() == 250000);
}

void testReplacesThePreviousScan(const fs::path& dir) {
    const fs::path first = dir / "three.bin";
    const fs::path second = dir / "one.bin";
    writeFloats(first, {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});
    writeFloats(second, {7, 8, 9, 0.25f});

    PointCloud cloud;
    kittiLoader(first.string(), cloud);
    kittiLoader(second.string(), cloud);
    CHECK(cloud.points.size() == 1);
    if (!cloud.points.empty()) CHECK(samePoint(cloud.points[0], 7, 8, 9, 0.25f));
}

void testMissingFileThrows(const fs::path& dir) {
    bool threw = false;
    try {
        PointCloud cloud;
        kittiLoader((dir / "missing.bin").string(), cloud);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "imls_test_kittiLoader";
    fs::create_directories(dir);

    testRecordsAndReflectance(dir);
    testTrailingPartialRecordIsDropped(dir);
    testReadsAtMost250kPoints(dir);
    testReplacesThePreviousScan(dir);
    testMissingFileThrows(dir);

    fs::remove_all(dir);
    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
