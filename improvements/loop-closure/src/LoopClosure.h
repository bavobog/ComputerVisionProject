#pragma once

#include <Eigen/Geometry>

#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Offline loop closure over a finished trajectory: find frames j that come back near an earlier
// frame i, measure T_i^-1 T_j from the scans alone, and keep only matches that pass every check.
struct LoopConfig {
    // Detection: a query every query_spacing m of path, paired with the nearest earlier frame at
    // least min_path m and min_frames frames back whose estimated position is inside the window.
    double min_path = 150;
    int min_frames = 300;
    double query_spacing = 10;
    // Search window, as drift grows with the path between i and j: xy radius in m, yaw half-width in deg
    double window_base = 5, window_per_m = 0.01, window_max = 45;
    double yaw_base = 3, yaw_per_m = 0.003, yaw_max = 15;
    // Local maps, in m of path: the target map around i, the bird's-eye source around j
    double target_half_path = 25, source_half_path = 8, submap_step = 1.5;
    // Acceptance
    double max_peak_ratio = 0.95;  // second-best over best bird's-eye score, distinct peaks; flat along a straight street, so the 3D checks decide
    double min_overlap = 0.5;      // structure points of scan j within 0.3 m of the target map
    double min_constraint = 0.02;  // smallest eigenvalue of mean(n n^T) over inlier matcher samples
    double max_refine_shift = 1.0; // m between the bird's-eye pose and the 3D refinement
    double max_refine_turn = 2.0;  // deg, same, tilt left by the ground fit included
    double max_settle = 0.02;      // m a further matcher run still moves the pose
    int min_support = 2;           // other accepted matches nearby whose loop cycles close with this one
};

struct LoopCandidate {
    int i = 0, j = 0; // i < j
    double path = 0;  // m driven between them
};

struct LoopMatch {
    LoopCandidate candidate;
    Eigen::Isometry3d relative = Eigen::Isometry3d::Identity(); // measured T_i^-1 T_j
    double peak_ratio = 1, overlap = 0, constraint = 0, refine_shift = 0, refine_turn = 0, settle = 0;
    int support = 0;
    const char* reject = nullptr; // the first check it failed (one word), null when accepted
};

// Velodyne scans of one sequence, each raised by the elevation correction (rad) slam used, the most
// recent capacity kept
class ScanStore {
public:
    ScanStore(std::string sequence_dir, double elevation, size_t capacity);
    std::shared_ptr<const std::vector<Eigen::Vector3d>> get(int frame);

private:
    using Scan = std::shared_ptr<const std::vector<Eigen::Vector3d>>;
    std::string dir_;
    double elevation_;
    size_t capacity_;
    std::list<int> recent_; // most recent first
    std::unordered_map<int, std::pair<Scan, std::list<int>::iterator>> cache_;
};

// Distance driven from frame 0 to each frame
std::vector<double> pathLengths(const std::vector<Eigen::Isometry3d>& poses);

std::vector<LoopCandidate> findCandidates(const std::vector<Eigen::Isometry3d>& poses, const std::vector<double>& path,
                                          const LoopConfig& config);

// Bird's-eye correlative search over x, y, yaw, ground fit for z and tilt, then IMLS refinement
LoopMatch matchCandidate(const LoopCandidate& candidate, const std::vector<Eigen::Isometry3d>& poses,
                         const std::vector<double>& path, ScanStore& scans, const LoopConfig& config);

// Rejects accepted matches whose loop cycle closes with fewer than min_support other accepted
// matches nearby: a false match rarely agrees with its neighbours.
void requireSupport(std::vector<LoopMatch>& matches, const std::vector<Eigen::Isometry3d>& poses,
                    const std::vector<double>& path, const LoopConfig& config);
