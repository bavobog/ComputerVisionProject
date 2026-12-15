#pragma once

#include "MapManager.h"
#include "Point3D.h"
#include "Transforms.h" // callers of the matcher also get transformScan and predictNextPose

#include <Eigen/Geometry>

#include <cstddef>
#include <optional>
#include <vector>

struct ImlsConfig {
    double h = 0.06;                    // IMLS Gaussian kernel bandwidth (m)
    double r = 0.20;                    // IMLS neighbor search radius (m)
    int max_iterations = 20;            // Maximum ICP iterations
    double rotation_epsilon = 1e-5;     // Early-stop rotation threshold (rad); 0 disables early stop
    double translation_epsilon = 1e-4;  // Early-stop translation threshold (m); 0 disables early stop
    size_t min_correspondences = 6;     // Minimum correspondences required for a 6-DoF step
};

struct SurfaceProjection {
    Eigen::Vector3d point;     // Projected point y = x - I(x) * n on the IMLS surface
    Eigen::Vector3d normal;    // Unit surface normal n at the nearest valid map neighbor
    double distance = 0.0;     // Signed IMLS distance I(x) along normal
};

struct Correspondence {
    Eigen::Vector3d source;    // Transformed sample point x in world frame
    Eigen::Vector3d target;    // Projected point y on the IMLS surface
    Eigen::Vector3d normal;    // Unit surface normal n at target
};

struct MatchResult {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    int iterations = 0;
    size_t correspondences = 0;
    double rms_distance = 0.0;
    bool converged = false;
};

class ImlsMatcher {
public:
    explicit ImlsMatcher(ImlsConfig config = ImlsConfig{});

    const ImlsConfig& config() const { return config_; }

    // Project a single world-frame query point onto the IMLS surface defined by `map`.
    std::optional<SurfaceProjection> projectPoint(
        const MapManager& map,
        const Eigen::Vector3d& query) const;

    // Same, filling a caller-owned neighbor buffer so its capacity is reused across queries.
    // MapManager::queryRadius still allocates its KD-Tree result list on every call.
    std::optional<SurfaceProjection> projectPoint(
        const MapManager& map,
        const Eigen::Vector3d& query,
        std::vector<Point3D>& neighbors_buf) const;

    // Solve one linearized 6-DoF point-to-plane ICP step.
    // Returns an incremental rigid transform dT such that dT * source aligns to (target, normal).
    static Eigen::Isometry3d solvePointToPlaneStep(
        const std::vector<Correspondence>& correspondences);

    // Register sampled scan points against the accumulated map via iterative IMLS point-to-plane ICP.
    // `initial_pose` maps sample coordinates into the map/world frame.
    MatchResult match(
        const MapManager& map,
        const std::vector<Point3D>& samples,
        const Eigen::Isometry3d& initial_pose = Eigen::Isometry3d::Identity()) const;

private:
    ImlsConfig config_;
};
