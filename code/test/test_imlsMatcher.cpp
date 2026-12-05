#include "code/FeatureExtractor.h"
#include "code/ImlsMatcher.h"
#include "code/MapManager.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL: " #cond << std::endl;   \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

void addPlanePoints(
    std::vector<Point3D>& pts,
    const Eigen::Vector3d& origin,
    const Eigen::Vector3d& u,
    const Eigen::Vector3d& v,
    int steps_u,
    int steps_v,
    bool set_normals = true)
{
    Eigen::Vector3d n = u.cross(v).normalized();
    for (int i = 0; i <= steps_u; ++i) {
        for (int j = 0; j <= steps_v; ++j) {
            Point3D pt;
            pt.position = origin
                + u * (static_cast<double>(i) / steps_u)
                + v * (static_cast<double>(j) / steps_v);
            pt.normal = set_normals ? n : Eigen::Vector3d::Zero();
            pt.a2d = 1.0;
            pts.push_back(pt);
        }
    }
}

void addCorrespondencePlane(
    std::vector<Correspondence>& c,
    const Eigen::Vector3d& origin,
    const Eigen::Vector3d& u,
    const Eigen::Vector3d& v)
{
    Eigen::Vector3d n = u.cross(v).normalized();
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            Eigen::Vector3d q = origin + u * (i / 20.0) + v * (j / 20.0);
            c.push_back({q, q, n});
        }
    }
}

void testImlsProjection() {
    std::cout << "[1] Testing IMLS surface projection..." << std::endl;

    // 1a. Empty map returns nullopt.
    MapManager empty_map(10);
    ImlsMatcher matcher(ImlsConfig{0.06, 0.20, 20, 1e-5, 1e-4, 6});
    CHECK(!matcher.projectPoint(empty_map, Eigen::Vector3d::Zero()).has_value());

    // 1b. Flat plane projection & out-of-radius rejection.
    std::vector<Point3D> plane;
    for (int i = -20; i <= 20; ++i) {
        for (int j = -20; j <= 20; ++j) {
            Point3D pt;
            pt.position = Eigen::Vector3d(i * 0.05, j * 0.05, 0.0);
            pt.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
            plane.push_back(pt);
        }
    }
    MapManager flat_map(10);
    flat_map.addScan(plane);

    auto proj = matcher.projectPoint(flat_map, Eigen::Vector3d(0.31, 0.22, 0.04));
    CHECK(proj.has_value());
    if (proj) {
        CHECK((proj->point - Eigen::Vector3d(0.31, 0.22, 0.0)).norm() < 1e-6);
        CHECK(std::abs(proj->normal.dot(Eigen::Vector3d(0.0, 0.0, 1.0)) - 1.0) < 1e-9);
    }
    CHECK(!matcher.projectPoint(flat_map, Eigen::Vector3d(0.0, 0.0, 1.0)).has_value());

    // 1c. Unoriented (checkerboard-flipped) normals must still project identically.
    std::vector<Point3D> flipped_plane = plane;
    for (size_t i = 0; i < flipped_plane.size(); ++i) {
        if ((i % 2) == 0) flipped_plane[i].normal = -flipped_plane[i].normal;
    }
    MapManager flipped_map(10);
    flipped_map.addScan(flipped_plane);

    auto flipped_proj = matcher.projectPoint(flipped_map, Eigen::Vector3d(0.31, 0.22, 0.04));
    CHECK(flipped_proj.has_value());
    if (flipped_proj) {
        CHECK((flipped_proj->point - Eigen::Vector3d(0.31, 0.22, 0.0)).norm() < 1e-6);
    }

    // 1d. Degenerate (zero) normals return nullopt.
    std::vector<Point3D> zero_normals = plane;
    for (Point3D& pt : zero_normals) pt.normal = Eigen::Vector3d::Zero();
    MapManager zero_map(10);
    zero_map.addScan(zero_normals);
    CHECK(!matcher.projectPoint(zero_map, Eigen::Vector3d(0.0, 0.0, 0.01)).has_value());

    // 1e. Curved surface: Fibonacci sphere of radius 5 m.
    std::vector<Point3D> sphere;
    constexpr int kN = 40000;
    constexpr double kPi = 3.14159265358979323846;
    sphere.reserve(kN);
    for (int i = 0; i < kN; ++i) {
        double z = 1.0 - 2.0 * (i + 0.5) / kN;
        double rad = std::sqrt(1.0 - z * z);
        double phi = i * kPi * (3.0 - std::sqrt(5.0));
        Eigen::Vector3d u(rad * std::cos(phi), rad * std::sin(phi), z);
        sphere.push_back(Point3D{5.0 * u, -u, 1.0});
    }
    MapManager sphere_map(10);
    sphere_map.addScan(sphere);
    ImlsMatcher sphere_matcher(ImlsConfig{0.10, 0.30, 20, 1e-5, 1e-4, 6});

    double worst_err = 0.0;
    for (int i = 0; i < 100; ++i) {
        Eigen::Vector3d u = Eigen::Vector3d(std::cos(i), std::sin(i), 0.3 * std::sin(3 * i)).normalized();
        auto s = sphere_matcher.projectPoint(sphere_map, (5.0 + 0.1 * std::sin(7 * i)) * u);
        CHECK(s.has_value());
        if (s) worst_err = std::max(worst_err, std::abs(s->point.norm() - 5.0));
    }
    CHECK(worst_err < 0.01);
}

void testPointToPlaneStep() {
    std::cout << "[2] Testing point-to-plane step (well-conditioned, far-from-origin, degenerate)..."
              << std::endl;

    // 2a. Standard 3-plane room corner at origin.
    std::vector<Correspondence> room;
    addCorrespondencePlane(room, {0, 0, 0}, {5, 0, 0}, {0, 5, 0});
    addCorrespondencePlane(room, {5, 0, 0}, {0, 5, 0}, {0, 0, 3});
    addCorrespondencePlane(room, {0, 5, 0}, {0, 0, 3}, {5, 0, 0});

    Eigen::Isometry3d motion = Eigen::Isometry3d::Identity();
    motion.linear() = Eigen::AngleAxisd(0.03, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
    motion.translation() << 0.05, -0.04, 0.02;

    Eigen::Isometry3d estimate = Eigen::Isometry3d::Identity();
    for (int it = 0; it < 5; ++it) {
        std::vector<Correspondence> c = room;
        for (Correspondence& k : c) k.source = estimate * motion * k.target;
        estimate = ImlsMatcher::solvePointToPlaneStep(c) * estimate;
    }
    Eigen::Isometry3d err = estimate * motion;
    CHECK(Eigen::AngleAxisd(err.linear()).angle() < 1e-9);
    CHECK(err.translation().norm() < 1e-9);

    // 2b. Far-from-origin conditioning (5+ km from world origin).
    const Eigen::Vector3d shift(5000.0, -3000.0, 120.0);
    std::vector<Correspondence> far_room;
    addCorrespondencePlane(far_room, shift + Eigen::Vector3d(0, 0, 0), {5, 0, 0}, {0, 5, 0});
    addCorrespondencePlane(far_room, shift + Eigen::Vector3d(5, 0, 0), {0, 5, 0}, {0, 0, 3});
    addCorrespondencePlane(far_room, shift + Eigen::Vector3d(0, 5, 0), {0, 0, 3}, {5, 0, 0});

    Eigen::Isometry3d far_motion = Eigen::Isometry3d::Identity();
    far_motion.linear() =
        Eigen::AngleAxisd(0.03, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
    // Apply rotation around `shift` + local translation so the room stays in place up to small motion.
    far_motion.translation() =
        shift + Eigen::Vector3d(0.05, -0.04, 0.02) - far_motion.linear() * shift;

    Eigen::Isometry3d far_est = Eigen::Isometry3d::Identity();
    for (int it = 0; it < 5; ++it) {
        std::vector<Correspondence> c = far_room;
        for (Correspondence& k : c) k.source = far_est * far_motion * k.target;
        far_est = ImlsMatcher::solvePointToPlaneStep(c) * far_est;
    }
    Eigen::Isometry3d far_err = far_est * far_motion;
    Eigen::Vector3d point_err = (far_err * shift) - shift;
    CHECK(Eigen::AngleAxisd(far_err.linear()).angle() < 1e-9);
    CHECK(point_err.norm() < 1e-9);

    // 2c. Rank-deficient corridor (Y translation unobservable) must not blow up and must
    // introduce zero spurious motion along the unobservable Y axis at the corridor centroid.
    std::vector<Correspondence> corridor;
    addCorrespondencePlane(corridor, {-4, 0, 0}, {8, 0, 0}, {0, 10, 0}); // Floor (Z=0)
    addCorrespondencePlane(corridor, {-4, 0, 0}, {0, 10, 0}, {0, 0, 3}); // Left wall (X=-4)
    addCorrespondencePlane(corridor, {4, 0, 0}, {0, 10, 0}, {0, 0, 3});  // Right wall (X=4)

    Eigen::Vector3d corr_centroid = Eigen::Vector3d::Zero();
    for (const Correspondence& k : corridor) corr_centroid += k.target;
    corr_centroid /= static_cast<double>(corridor.size());

    // Apply small rotation around the corridor centroid + observable X, Z translation (zero Y shift).
    Eigen::Isometry3d corridor_offset = Eigen::Isometry3d::Identity();
    corridor_offset.linear() =
        Eigen::AngleAxisd(0.02, Eigen::Vector3d(0.5, 1.0, -0.5).normalized()).toRotationMatrix();
    corridor_offset.translation() =
        corr_centroid + Eigen::Vector3d(0.06, 0.0, -0.05) - corridor_offset.linear() * corr_centroid;

    Eigen::Isometry3d corr_est = Eigen::Isometry3d::Identity();
    for (int it = 0; it < 5; ++it) {
        std::vector<Correspondence> c = corridor;
        for (Correspondence& k : c) k.source = corr_est * corridor_offset * k.target;
        corr_est = ImlsMatcher::solvePointToPlaneStep(c) * corr_est;
    }
    Eigen::Isometry3d corr_err = corr_est * corridor_offset;
    Eigen::Vector3d centroid_residual = (corr_err * corr_centroid) - corr_centroid;
    CHECK(std::isfinite(centroid_residual.y()));
    CHECK(Eigen::AngleAxisd(corr_err.linear()).angle() < 1e-9);
    CHECK(std::abs(centroid_residual.x()) < 1e-9);
    CHECK(std::abs(centroid_residual.z()) < 1e-9);
    CHECK(std::abs(centroid_residual.y()) < 1e-9);

    // 2d. Underdetermined (< 6 correspondences) returns identity.
    std::vector<Correspondence> tiny(room.begin(), room.begin() + 3);
    Eigen::Isometry3d id = ImlsMatcher::solvePointToPlaneStep(tiny);
    CHECK(id.isApprox(Eigen::Isometry3d::Identity()));
}

void testIcpRegistration() {
    std::cout << "[3] Testing IMLS ICP scan-to-model registration..." << std::endl;

    std::vector<Point3D> room;
    addPlanePoints(room, {0, 0, 0}, {5, 0, 0}, {0, 5, 0}, 80, 80);
    addPlanePoints(room, {5, 0, 0}, {0, 5, 0}, {0, 0, 3}, 80, 50);
    addPlanePoints(room, {0, 5, 0}, {0, 0, 3}, {5, 0, 0}, 50, 80);

    MapManager map(10);
    map.addScan(room);

    Eigen::Isometry3d true_pose = Eigen::Isometry3d::Identity();
    true_pose.linear() = Eigen::AngleAxisd(0.02, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
    true_pose.translation() << 0.06, -0.05, 0.03;

    // Sample points in the sensor frame (true_pose^-1 * world).
    std::vector<Point3D> samples;
    Eigen::Isometry3d inv_pose = true_pose.inverse();
    for (size_t i = 0; i < room.size(); i += 29) {
        Point3D s;
        s.position = inv_pose * room[i].position;
        s.normal = inv_pose.linear() * room[i].normal;
        s.a2d = 1.0;
        samples.push_back(s);
    }

    ImlsMatcher matcher(ImlsConfig{0.06, 0.20, 20, 1e-5, 1e-4, 6});
    MatchResult res = matcher.match(map, samples, Eigen::Isometry3d::Identity());

    Eigen::Isometry3d pose_err = res.pose.inverse() * true_pose;
    std::cout << "    ICP iterations = " << res.iterations
              << ", correspondences = " << res.correspondences
              << ", rms = " << res.rms_distance << " m"
              << ", trans_err = " << pose_err.translation().norm() << " m"
              << ", rot_err = " << Eigen::AngleAxisd(pose_err.linear()).angle() << " rad"
              << std::endl;
    CHECK(res.iterations > 0);
    CHECK(res.correspondences >= 500);
    CHECK(res.rms_distance < 1e-2);
    CHECK(Eigen::AngleAxisd(pose_err.linear()).angle() < 1e-3);
    CHECK(pose_err.translation().norm() < 2e-3);
}

// Generate an L-shaped 3D room visible from `sensor_pose` (ground + 3 non-parallel walls so all 6 DoF
// are observable), returned in the sensor's local frame without precomputed normals.
std::vector<Point3D> generateRoomScanInSensorFrame(const Eigen::Isometry3d& sensor_pose) {
    std::vector<Point3D> world_pts;
    addPlanePoints(world_pts, {-4, -2, 0}, {8, 0, 0}, {0, 12, 0}, 40, 60, false); // Floor Z = 0
    addPlanePoints(world_pts, {-4, -2, 0}, {0, 12, 0}, {0, 0, 3}, 60, 18, false); // Left wall X = -4
    addPlanePoints(world_pts, {4, -2, 0}, {0, 12, 0}, {0, 0, 3}, 60, 18, false);  // Right wall X = 4
    addPlanePoints(world_pts, {-4, 10, 0}, {8, 0, 0}, {0, 0, 3}, 40, 18, false);  // End wall Y = 10

    return transformScan(world_pts, sensor_pose.inverse());
}

void testEndToEndWithTaskB() {
    std::cout << "[4] Testing end-to-end Task B (FeatureExtractor + MapManager) + Task C (ImlsMatcher)..."
              << std::endl;

    FeatureExtractor extractor(100 /* s per list */, 0.30 /* r_max */);
    MapManager map(20 /* max scans */);
    ImlsMatcher matcher(ImlsConfig{0.08, 0.30, 20, 1e-5, 1e-4, 6});

    const int num_frames = 8;
    std::vector<Eigen::Isometry3d> gt_poses;
    std::vector<Eigen::Isometry3d> est_poses;

    for (int f = 0; f < num_frames; ++f) {
        Eigen::Isometry3d gt = Eigen::Isometry3d::Identity();
        double yaw = 0.015 * f;
        double pitch = 0.004 * std::sin(0.5 * f);
        gt.linear() = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())
                       * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())).toRotationMatrix();
        gt.translation() << 0.02 * f, 0.12 * f, 0.005 * f;
        gt_poses.push_back(gt);

        // Task A output: raw sensor-frame scan (no normals yet).
        std::vector<Point3D> scan = generateRoomScanInSensorFrame(gt);

        // Task B step 1: PCA normals (unoriented) & planarity a2D.
        FeatureExtractor::computeNormalsAndPlanarity(scan, 10);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (f > 0) {
            Eigen::Isometry3d guess = (f == 1)
                ? est_poses[0]
                : predictNextPose(est_poses[f - 2], est_poses[f - 1]);

            // Transform scan to predicted world pose so Task B's outlier check against `map`
            // operates in the map frame, then refine the residual delta with Task C.
            std::vector<Point3D> predicted_scan = transformScan(scan, guess);
            std::vector<Point3D> samples = extractor.selectObservabilitySamples(predicted_scan, map);
            CHECK(!samples.empty());

            MatchResult res = matcher.match(map, samples, Eigen::Isometry3d::Identity());
            pose = res.pose * guess;
            pose.linear() = Eigen::Quaterniond(pose.linear()).normalized().toRotationMatrix();
        }

        est_poses.push_back(pose);
        map.addScan(transformScan(scan, pose));

        Eigen::Isometry3d err = pose.inverse() * gt;
        double rot_err = Eigen::AngleAxisd(err.linear()).angle();
        double trans_err = err.translation().norm();
        CHECK(rot_err < 5e-3);
        CHECK(trans_err < 1e-2);
    }

    Eigen::Isometry3d final_err = est_poses.back().inverse() * gt_poses.back();
    std::cout << "    Final frame (" << (num_frames - 1) << ") error: "
              << "trans = " << final_err.translation().norm() << " m, "
              << "rot = " << Eigen::AngleAxisd(final_err.linear()).angle() << " rad" << std::endl;
}

} // namespace

int main() {
    std::cout << "===================================================\n";
    std::cout << "   Testing Task C: IMLS Scan-to-Model Matching     \n";
    std::cout << "===================================================\n";

    testImlsProjection();
    testPointToPlaneStep();
    testIcpRegistration();
    testEndToEndWithTaskB();

    if (g_failures == 0) {
        std::cout << "\n===================================================\n";
        std::cout << " >>> ALL TASK C MODULE TESTS PASSED SUCCESSFULLY! <<<\n";
        std::cout << "===================================================\n";
        return 0;
    }

    std::cerr << "\n" << g_failures << " check(s) failed.\n";
    return 1;
}
