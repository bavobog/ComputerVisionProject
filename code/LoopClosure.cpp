#include "LoopClosure.h"

#include "FeatureExtractor.h"
#include "ImlsMatcher.h"
#include "KittiLoader.h"
#include "MapManager.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <optional>
#include <unordered_set>

namespace {

// Candidates: one query every kQuerySpacing m of path, paired with the nearest earlier frame at least kMinPath m
// and kMinFrames frames back whose estimated position lies within the search window
constexpr double kMinPath = 150, kQuerySpacing = 10;
constexpr int kMinFrames = 300;
// Search window, as drift grows with the path between i and j: xy radius in m, yaw half-width in deg
constexpr double kWindowBase = 5, kWindowPerM = 0.01, kWindowMax = 45;
constexpr double kYawBase = 3, kYawPerM = 0.003, kYawMax = 15;
// Local maps, in m of path: the target map around i, the bird's-eye source around j, one scan every kSubmapStep
constexpr double kTargetHalfPath = 25, kSourceHalfPath = 8, kSubmapStep = 1.5;
// Acceptance. The peak ratio is the second-best over the best bird's-eye score of distinct peaks; it is near 1
// along a straight street, where the 3D checks decide.
constexpr double kMaxPeakRatio = 0.95;
constexpr double kMinOverlap = 0.5;     // structure points of scan j within 0.3 m of the target map
constexpr double kMinConstraint = 0.02; // smallest eigenvalue of mean(n n^T) over inlier matcher samples
constexpr double kMaxRefineShift = 1.0; // m between the bird's-eye pose and the 3D refinement
constexpr double kMaxRefineTurn = 2.0;  // deg, same, tilt left by the ground fit included
constexpr double kMaxSettle = 0.02;     // m a further matcher run still moves the pose
constexpr int kMinSupport = 2;          // other loops nearby whose loop cycles close with this one

constexpr double kDeg = M_PI / 180.0;
constexpr double kScanRange = 50;          // m, scan points farther than this are left out of local maps
constexpr double kSourceRange = 40;        // m, bird's-eye source extent around j
constexpr double kOverlapRange = 25;       // m, scan j points the overlap check uses
constexpr double kStructureSpan = 0.8;     // m of vertical extent that makes a 0.5 m column structure
constexpr double kGroundSpan = 0.2;        // m of vertical extent below which a 1 m column is ground
constexpr double kCoarseSigma = 1.0, kCoarseRes = 0.5, kCoarseStep = 1.0, kCoarseYawStep = 1.0;
constexpr double kFineSigma = 0.3, kFineRes = 0.15, kFineHalf = 1.5, kFineStep = 0.25, kFineYawHalf = 1.5, kFineYawStep = 0.25;
constexpr int kPeaks = 5;
constexpr double kDistinctShift = 3.0, kDistinctTurn = 3.0; // m, deg between distinct peaks

Eigen::Matrix3d rotZ(double yaw) { return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix(); }
double yawOf(const Eigen::Matrix3d& R) { return std::atan2(R(1, 0), R(0, 0)); }
double angleOf(const Eigen::Matrix3d& R) { return Eigen::AngleAxisd(R).angle(); }
double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

double windowRadius(double path) { return std::min(kWindowBase + kWindowPerM * path, kWindowMax); }
double windowYaw(double path) { return std::min(kYawBase + kYawPerM * path, kYawMax) * kDeg; }

std::vector<Eigen::Vector3d> loadScan(const std::string& sequenceDir, int frame) {
    std::vector<Point3D> points;
    loadKittiScan(sequenceDir, frame, points);
    std::vector<Eigen::Vector3d> scan;
    scan.reserve(points.size());
    for (const Point3D& p : points) scan.push_back(p.position);
    return scan;
}

// One scan every step m of path within half m of path of the anchor, the anchor included
std::vector<int> submapFrames(const std::vector<double>& path, int anchor, double half, double step) {
    std::vector<int> frames{anchor};
    double last = path[anchor];
    for (int k = anchor + 1; k < static_cast<int>(path.size()) && path[k] - path[anchor] <= half; ++k) {
        if (path[k] - last >= step) frames.push_back(k), last = path[k];
    }
    last = path[anchor];
    for (int k = anchor - 1; k >= 0 && path[anchor] - path[k] <= half; --k) {
        if (last - path[k] >= step) frames.push_back(k), last = path[k];
    }
    return frames;
}

// The frames' points within kScanRange of their own sensor, in the anchor's frame
std::vector<Eigen::Vector3d> localMap(const std::vector<int>& frames, int anchor, const std::vector<Eigen::Isometry3d>& poses,
                                      const std::string& sequenceDir) {
    std::vector<Eigen::Vector3d> out;
    for (const int k : frames) {
        const Eigen::Isometry3d rel = poses[anchor].inverse() * poses[k];
        for (const Eigen::Vector3d& p : loadScan(sequenceDir, k)) {
            if (p.head<2>().squaredNorm() < kScanRange * kScanRange) out.push_back(rel * p);
        }
    }
    return out;
}

// Lowest and highest z and point count of each res x res column over [-half, half)^2
struct ColumnGrid {
    double res, half;
    int n;
    std::vector<float> zmin, zmax;
    std::vector<int> count;

    ColumnGrid(const std::vector<Eigen::Vector3d>& points, double res_, double half_)
        : res(res_), half(half_), n(static_cast<int>(std::ceil(2 * half_ / res_))),
          zmin(n * n, 1e9f), zmax(n * n, -1e9f), count(n * n, 0) {
        for (const Eigen::Vector3d& p : points) {
            const int c = index(p.x(), p.y());
            if (c < 0) continue;
            zmin[c] = std::min(zmin[c], float(p.z()));
            zmax[c] = std::max(zmax[c], float(p.z()));
            ++count[c];
        }
    }
    int index(double x, double y) const {
        const int ix = static_cast<int>(std::floor((x + half) / res)), iy = static_cast<int>(std::floor((y + half) / res));
        return ix < 0 || iy < 0 || ix >= n || iy >= n ? -1 : iy * n + ix;
    }
    Eigen::Vector2d center(int c) const { return {(c % n + 0.5) * res - half, (c / n + 0.5) * res - half}; }
    bool structure(int c) const { return count[c] >= 3 && zmax[c] - zmin[c] > kStructureSpan; }
    bool ground(int c) const { return count[c] >= 3 && zmax[c] - zmin[c] < kGroundSpan; }
};

std::vector<Eigen::Vector2d> structureCells(const ColumnGrid& grid, double range) {
    std::vector<Eigen::Vector2d> out;
    for (int c = 0; c < grid.n * grid.n; ++c) {
        if (grid.structure(c) && grid.center(c).norm() < range) out.push_back(grid.center(c));
    }
    return out;
}

// One point per coarser cell, for the coarse search
std::vector<Eigen::Vector2d> thin(const std::vector<Eigen::Vector2d>& points, double res) {
    std::unordered_set<int64_t> seen;
    std::vector<Eigen::Vector2d> out;
    for (const Eigen::Vector2d& p : points) {
        const int64_t key = (static_cast<int64_t>(std::floor(p.x() / res)) << 32) ^ static_cast<int64_t>(std::floor(p.y() / res) + (1 << 30));
        if (seen.insert(key).second) out.push_back(p);
    }
    return out;
}

// exp(-d^2 / 2 sigma^2) to the nearest structure cell, over [-half, half)^2
struct LikelihoodField {
    double res, half;
    int n;
    std::vector<float> v;

    LikelihoodField(const std::vector<Eigen::Vector2d>& points, double sigma, double res_, double half_)
        : res(res_), half(half_), n(static_cast<int>(std::ceil(2 * half_ / res_))), v(n * n, 0.f) {
        const int reach = static_cast<int>(std::ceil(3 * sigma / res));
        for (const Eigen::Vector2d& p : points) {
            const int cx = static_cast<int>(std::floor((p.x() + half) / res)), cy = static_cast<int>(std::floor((p.y() + half) / res));
            for (int y = std::max(cy - reach, 0); y <= std::min(cy + reach, n - 1); ++y) {
                for (int x = std::max(cx - reach, 0); x <= std::min(cx + reach, n - 1); ++x) {
                    const double dx = (x + 0.5) * res - half - p.x(), dy = (y + 0.5) * res - half - p.y();
                    const float value = float(std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)));
                    v[y * n + x] = std::max(v[y * n + x], value);
                }
            }
        }
    }
    float at(double x, double y) const {
        const int ix = static_cast<int>(std::floor((x + half) / res)), iy = static_cast<int>(std::floor((y + half) / res));
        return ix < 0 || iy < 0 || ix >= n || iy >= n ? 0.f : v[iy * n + ix];
    }
};

struct Pose2 {
    double x = 0, y = 0, yaw = 0, score = 0;
};

// Best score on the grid center +- half_xy (step) x yaw +- half_yaw (yaw_step), every pose scored
std::vector<Pose2> scoreGrid(const LikelihoodField& field, const std::vector<Eigen::Vector2d>& points, const Pose2& center,
                             double half_xy, double step, double half_yaw, double yaw_step) {
    const int nxy = static_cast<int>(std::floor(half_xy / step)), nyaw = static_cast<int>(std::floor(half_yaw / yaw_step));
    const int side = 2 * nxy + 1;
    std::vector<Pose2> out(static_cast<size_t>(2 * nyaw + 1) * side * side);
    #pragma omp parallel for schedule(dynamic)
    for (int a = -nyaw; a <= nyaw; ++a) {
        const double yaw = center.yaw + a * yaw_step, c = std::cos(yaw), s = std::sin(yaw);
        std::vector<Eigen::Vector2d> rotated;
        rotated.reserve(points.size());
        for (const Eigen::Vector2d& p : points) rotated.emplace_back(c * p.x() - s * p.y(), s * p.x() + c * p.y());
        for (int bx = -nxy; bx <= nxy; ++bx) {
            for (int by = -nxy; by <= nxy; ++by) {
                const double x = center.x + bx * step, y = center.y + by * step;
                double sum = 0;
                for (const Eigen::Vector2d& p : rotated) sum += field.at(p.x() + x, p.y() + y);
                out[(static_cast<size_t>(a + nyaw) * side + (bx + nxy)) * side + (by + nxy)] = {x, y, yaw, sum / points.size()};
            }
        }
    }
    return out;
}

bool distinct(const Pose2& a, const Pose2& b, double shift, double turn) {
    return std::hypot(a.x - b.x, a.y - b.y) > shift || std::abs(wrap(a.yaw - b.yaw)) > turn * kDeg;
}

// Up to count highest poses, each distinct from the ones before it
std::vector<Pose2> peaks(std::vector<Pose2> poses, int count) {
    std::sort(poses.begin(), poses.end(), [](const Pose2& a, const Pose2& b) { return a.score > b.score; });
    std::vector<Pose2> out;
    for (const Pose2& p : poses) {
        if (static_cast<int>(out.size()) == count) break;
        if (std::all_of(out.begin(), out.end(), [&](const Pose2& q) { return distinct(p, q, kDistinctShift, kDistinctTurn); })) out.push_back(p);
    }
    return out;
}

// Fits dz = a + b (x - ox) + c (y - oy) to the target ground minus the moved source ground, Huber
// weights; returns the correction that moves the source onto the target ground. False when too few
// ground cells overlap.
bool groundCorrection(const ColumnGrid& target, const ColumnGrid& source, const Eigen::Isometry3d& guess, Eigen::Isometry3d& correction) {
    std::vector<Eigen::Vector3d> rows; // (x - ox, y - oy, dz)
    const Eigen::Vector3d origin = guess.translation();
    for (int c = 0; c < source.n * source.n; ++c) {
        if (!source.ground(c) || source.center(c).norm() > 30) continue;
        const Eigen::Vector3d p = guess * Eigen::Vector3d(source.center(c).x(), source.center(c).y(), source.zmin[c]);
        const int t = target.index(p.x(), p.y());
        if (t < 0 || !target.ground(t)) continue;
        rows.emplace_back(p.x() - origin.x(), p.y() - origin.y(), target.zmin[t] - p.z());
    }
    if (rows.size() < 30) return false;
    std::vector<double> dz;
    for (const Eigen::Vector3d& r : rows) dz.push_back(r.z());
    std::nth_element(dz.begin(), dz.begin() + dz.size() / 2, dz.end());
    Eigen::Vector3d abc(dz[dz.size() / 2], 0, 0);
    for (int it = 0; it < 10; ++it) {
        Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
        Eigen::Vector3d b = Eigen::Vector3d::Zero();
        for (const Eigen::Vector3d& r : rows) {
            const Eigen::Vector3d a(1, r.x(), r.y());
            const double e = r.z() - a.dot(abc), w = std::abs(e) < 0.1 ? 1 : 0.1 / std::abs(e);
            A += w * a * a.transpose();
            b += w * a * r.z();
        }
        abc = A.ldlt().solve(b);
    }
    // z + b x + c y is a rotation by (c, -b, 0) about the origin, to first order
    const Eigen::Vector3d w(abc.z(), -abc.y(), 0);
    Eigen::Isometry3d tilt = Eigen::Isometry3d::Identity();
    if (w.norm() > 0) tilt.linear() = Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
    tilt.translation() = origin - tilt.linear() * origin + Eigen::Vector3d(0, 0, abc.x());
    correction = tilt;
    return true;
}

// Structure points of the scan within kOverlapRange, one per 0.3 m voxel
std::vector<Eigen::Vector3d> structurePoints(const std::vector<Eigen::Vector3d>& scan) {
    const ColumnGrid grid(scan, 0.5, kOverlapRange);
    std::unordered_set<int64_t> seen;
    std::vector<Eigen::Vector3d> out;
    for (const Eigen::Vector3d& p : scan) {
        const int c = grid.index(p.x(), p.y());
        if (c < 0 || !grid.structure(c) || p.z() < grid.zmin[c] + 0.3 || p.head<2>().norm() > kOverlapRange) continue;
        const int64_t key = ((static_cast<int64_t>(std::floor(p.x() / 0.3)) + 4096) << 26) ^
                            ((static_cast<int64_t>(std::floor(p.y() / 0.3)) + 4096) << 13) ^
                            (static_cast<int64_t>(std::floor(p.z() / 0.3)) + 4096);
        if (seen.insert(key).second) out.push_back(p);
    }
    return out;
}

struct Candidate {
    int i = 0, j = 0; // i < j
    double path = 0;  // m driven between them
};

std::vector<Candidate> findCandidates(const std::vector<Eigen::Isometry3d>& poses, const std::vector<double>& path) {
    std::vector<Candidate> out;
    double last_query = -1e9;
    for (int j = 0; j < static_cast<int>(poses.size()); ++j) {
        if (path[j] - last_query < kQuerySpacing) continue;
        int best = -1;
        double best_distance = 1e18;
        for (int i = 0; i + kMinFrames <= j && path[j] - path[i] >= kMinPath; ++i) {
            const double d = (poses[i].translation() - poses[j].translation()).head<2>().norm();
            if (d < windowRadius(path[j] - path[i]) && d < best_distance) best = i, best_distance = d;
        }
        if (best < 0) continue;
        last_query = path[j];
        out.push_back({best, j, path[j] - path[best]});
    }
    return out;
}

// T_i^-1 T_j from a bird's-eye correlative search over x, y and yaw, a ground fit for z and tilt, then IMLS
// refinement; nothing if any check fails
std::optional<Eigen::Isometry3d> measureLoop(const Candidate& candidate, const std::vector<Eigen::Isometry3d>& poses,
                                             const std::vector<double>& path, const std::string& sequenceDir) {
    const int i = candidate.i, j = candidate.j;
    const Eigen::Isometry3d prior = poses[i].inverse() * poses[j];
    const double prior_yaw = yawOf(prior.linear());
    const Eigen::Matrix3d tilt = rotZ(-prior_yaw) * prior.linear(); // the prior's roll and pitch
    const double radius = windowRadius(candidate.path), yaw_half = windowYaw(candidate.path);
    const double extent = radius + kSourceRange + 5;

    // Bird's-eye x, y, yaw of the levelled source (around j) on the target (around i)
    const std::vector<Eigen::Vector3d> target = localMap(submapFrames(path, i, kTargetHalfPath, kSubmapStep), i, poses, sequenceDir);
    std::vector<Eigen::Vector3d> source = localMap(submapFrames(path, j, kSourceHalfPath, kSubmapStep), j, poses, sequenceDir);
    for (Eigen::Vector3d& p : source) p = tilt * p;
    const ColumnGrid target_columns(target, 0.5, extent), source_columns(source, 0.5, kSourceRange);
    const std::vector<Eigen::Vector2d> target_structure = structureCells(target_columns, extent);
    const std::vector<Eigen::Vector2d> source_structure = structureCells(source_columns, kSourceRange);
    if (source_structure.size() < 100 || target_structure.size() < 100) return std::nullopt;
    const std::vector<Eigen::Vector2d> source_coarse = thin(source_structure, 1.0);
    const LikelihoodField coarse(target_structure, kCoarseSigma, kCoarseRes, extent);
    const LikelihoodField fine(target_structure, kFineSigma, kFineRes, extent);
    const Pose2 center{prior.translation().x(), prior.translation().y(), prior_yaw, 0};
    std::vector<Pose2> refined;
    for (const Pose2& peak : peaks(scoreGrid(coarse, source_coarse, center, radius, kCoarseStep, yaw_half, kCoarseYawStep * kDeg), kPeaks)) {
        refined.push_back(peaks(scoreGrid(fine, source_structure, peak, kFineHalf, kFineStep, kFineYawHalf * kDeg, kFineYawStep * kDeg), 1)[0]);
    }
    std::sort(refined.begin(), refined.end(), [](const Pose2& a, const Pose2& b) { return a.score > b.score; });
    const Pose2 best = refined[0];
    for (size_t k = 1; k < refined.size(); ++k) {
        if (distinct(best, refined[k], 2.0, 2.0) && refined[k].score / best.score > kMaxPeakRatio) return std::nullopt;
    }

    // z, roll and pitch from the ground both sides see
    Eigen::Isometry3d guess = Eigen::Isometry3d::Identity();
    guess.linear() = rotZ(best.yaw) * tilt;
    guess.translation() = Eigen::Vector3d(best.x, best.y, prior.translation().z());
    {
        std::vector<Eigen::Vector3d> source_raw = source;
        for (Eigen::Vector3d& p : source_raw) p = tilt.transpose() * p; // back to frame j
        const ColumnGrid target_ground(target, 1.0, extent), source_ground(source_raw, 1.0, kSourceRange);
        Eigen::Isometry3d correction;
        if (!groundCorrection(target_ground, source_ground, guess, correction)) return std::nullopt;
        guess = correction * guess;
    }

    // IMLS point-to-plane refinement of scan j on the target map, wide radius first
    MapManager map(1);
    map.addScan(target);
    const std::vector<Eigen::Vector3d> scan_j = loadScan(sequenceDir, j);
    std::vector<Point3D> scan;
    for (const Eigen::Vector3d& p : scan_j) scan.push_back(Point3D{p});
    computeNormalsAndPlanarity(scan);
    Eigen::Isometry3d pose = guess;
    std::vector<Point3D> samples;
    for (const ImlsConfig& stage : {ImlsConfig{0.3, 1.0, 20, 6}, ImlsConfig{0.15, 0.5, 20, 6}, ImlsConfig{0.06, 0.2, 20, 6}}) {
        samples = selectObservabilitySamples(scan, map, pose, 100, stage.r);
        pose = ImlsMatcher(stage).match(map, samples, pose);
    }
    const ImlsMatcher matcher;
    const Eigen::Isometry3d again = matcher.match(map, selectObservabilitySamples(scan, map, pose, 100, 0.2), pose);
    if ((again.translation() - pose.translation()).norm() > kMaxSettle) return std::nullopt;
    const Eigen::Isometry3d moved = guess.inverse() * pose;
    if (moved.translation().norm() > kMaxRefineShift || angleOf(moved.linear()) / kDeg > kMaxRefineTurn) return std::nullopt;

    // How much of scan j's structure lies on the target map, and whether the inlier samples pin all three axes
    const std::vector<Eigen::Vector3d> check = structurePoints(scan_j);
    int hits = 0;
    for (const Eigen::Vector3d& p : check) hits += map.hasCloseNeighbor(pose * p, 0.3);
    if ((check.empty() ? 0 : double(hits) / check.size()) < kMinOverlap) return std::nullopt;
    Eigen::Matrix3d normals = Eigen::Matrix3d::Zero();
    int inliers = 0;
    for (const Point3D& s : samples) {
        const auto c = matcher.projectPoint(map, pose * s.position);
        if (!c || std::abs(c->normal.dot(c->target - c->source)) > 0.1) continue;
        normals += c->normal * c->normal.transpose();
        ++inliers;
    }
    if ((inliers ? Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(normals / inliers).eigenvalues()(0) : 0) < kMinConstraint) return std::nullopt;
    return pose;
}

// Keeps the loops whose loop cycle closes with at least kMinSupport other loops nearby: a false match rarely
// agrees with its neighbours
std::vector<LoopEdge> supported(const std::vector<LoopEdge>& loops, const std::vector<Eigen::Isometry3d>& poses,
                                const std::vector<double>& path) {
    std::vector<int> support(loops.size(), 0);
    for (size_t a = 0; a < loops.size(); ++a) {
        for (size_t b = a + 1; b < loops.size(); ++b) {
            const LoopEdge &A = loops[a], &B = loops[b];
            if (std::abs(A.j - B.j) > kMinFrames) continue;
            // i_a -> j_a by loop A, j_a -> j_b by odometry, back to i_b by loop B, i_b -> i_a by odometry
            const Eigen::Isometry3d cycle = A.relative * (poses[A.j].inverse() * poses[B.j]) * B.relative.inverse() * (poses[B.i].inverse() * poses[A.i]);
            const double odometry = std::abs(path[A.j] - path[B.j]) + std::abs(path[A.i] - path[B.i]);
            if (cycle.translation().norm() < 0.3 + 0.02 * odometry && angleOf(cycle.linear()) < (0.5 + 0.005 * odometry) * kDeg) {
                ++support[a];
                ++support[b];
            }
        }
    }
    std::vector<LoopEdge> out;
    for (size_t a = 0; a < loops.size(); ++a) {
        if (support[a] >= kMinSupport) out.push_back(loops[a]);
    }
    return out;
}

} // namespace

std::vector<LoopEdge> findLoops(const std::string& sequenceDir, const std::vector<Eigen::Isometry3d>& poses) {
    std::vector<double> path(poses.size(), 0.0); // m driven from frame 0
    for (size_t k = 1; k < poses.size(); ++k) path[k] = path[k - 1] + (poses[k].translation() - poses[k - 1].translation()).norm();
    std::vector<LoopEdge> loops;
    for (const Candidate& c : findCandidates(poses, path)) {
        if (const std::optional<Eigen::Isometry3d> relative = measureLoop(c, poses, path, sequenceDir)) loops.push_back({c.i, c.j, *relative});
    }
    return supported(loops, poses, path);
}
