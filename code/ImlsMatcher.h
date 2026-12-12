#ifndef IMLS_MATCHER_HPP
#define IMLS_MATCHER_HPP

#include "code/MapManager.h"

#include <Eigen/Geometry>

#include <cstddef>
#include <optional>
#include <vector>

struct ImlsConfig {
    double h = 0.06;                    // IMLS Gaussian kernel bandwidth (m)
    double r = 0.20;                    // Neighbor search and outlier radius (m)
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
    // max_samples sizes the correspondence buffers up front; more samples still work but grow them.
    explicit ImlsMatcher(ImlsConfig config = ImlsConfig{}, size_t max_samples = 0);

    const ImlsConfig& config() const { return config_; }

    // Project a single world-frame query point onto the IMLS surface defined by `map`.
    std::optional<SurfaceProjection> projectPoint(
        const MapManager& map,
        const Eigen::Vector3d& query) const;

    // Overload reusing caller-owned scratch buffers to avoid per-query heap allocations.
    std::optional<SurfaceProjection> projectPoint(
        const MapManager& map,
        const Eigen::Vector3d& query,
        std::vector<Point3D>& neighbors_buf,
        MapRadiusResults& indices_dists_buf) const;

    // Solve one linearized 6-DoF point-to-plane ICP step.
    // Returns an incremental rigid transform dT such that dT * source aligns to (target, normal).
    static Eigen::Isometry3d solvePointToPlaneStep(
        const std::vector<Correspondence>& correspondences);

    // Register sampled scan points against the accumulated map via iterative IMLS point-to-plane ICP.
    // `initial_pose` maps sample coordinates into the map/world frame.
    // Reuses the matcher's buffers, so it allocates nothing once they have grown.
    MatchResult match(
        const MapManager& map,
        const std::vector<Point3D>& samples,
        const Eigen::Isometry3d& initial_pose = Eigen::Isometry3d::Identity());

private:
    ImlsConfig config_;

    // Per-thread projectPoint scratch, kept across ICP iterations and match() calls
    struct ThreadScratch {
        std::vector<Point3D> neighbors;
        MapRadiusResults indices_dists;
    };
    std::vector<ThreadScratch> thread_scratch_;
    std::vector<std::optional<Correspondence>> slots_;
    std::vector<Correspondence> correspondences_;
};

// Transform a scan's positions (R * p + t) and normals (R * n) into another frame.
std::vector<Point3D> transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose);

// Same, writing into `out` so a reused buffer does not allocate.
void transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose,
    std::vector<Point3D>& out);

// Constant-velocity pose prediction: T_pred = T_prev * (T_prev_prev^-1 * T_prev).
Eigen::Isometry3d predictNextPose(
    const Eigen::Isometry3d& prev_prev_pose,
    const Eigen::Isometry3d& prev_pose);

#endif // IMLS_MATCHER_HPP
