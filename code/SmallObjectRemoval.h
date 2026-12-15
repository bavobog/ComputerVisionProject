#pragma once

#include "GroundDetection.h"
#include "PointCloud.h"
#include "PointCloudAdaptor.h"

#include <cstddef>
#include <vector>

// Clusters stored flat: cluster c is points[offsets[c]] .. points[offsets[c + 1] - 1]
struct Clusters {
    std::vector<size_t> points;
    std::vector<size_t> offsets;

    size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }
};

// Buffers removeSmallObjects reuses from scan to scan, sized once for max_points
struct SmallObjectWorkspace {
    explicit SmallObjectWorkspace(size_t max_points);

    std::vector<GroundDetectionData> data;
    GroundDetectionWorkspace ground;
    std::vector<nanoflann::ResultItem<size_t, float>> matches;
    std::vector<bool> visited;
    Clusters clusters;
};

// What one scan's ground and small-object detection found
struct SmallObjectStats {
    size_t points = 0;          // in the scan before removal
    GroundStats ground;
    size_t clusters = 0;        // clusters of non-ground points
    size_t removed_points = 0;  // points in clusters small enough to be removed
};

// Marks ground points and small-object points in workspace.data, one entry per point of
// point_cloud, without changing the cloud. tree must index point_cloud.
SmallObjectStats detectGroundAndSmallObjects(const PointCloud& point_cloud, const KDTree& tree, SmallObjectWorkspace& workspace);

// Same, then removes the small-object points from point_cloud, keeping the order of the rest.
SmallObjectStats removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectWorkspace& workspace);
