#pragma once

#include "Point3D.h"

#include <vector>

// Raises each point by angle (rad) as seen from the sensor, as main.cpp does to every KITTI scan
// (paper section VI-B: 0.22 deg; improvements/elevation: 0.18 deg). A copy, since main keeps its
// own in an anonymous namespace.
void correctVerticalAngle(std::vector<Point3D>& scan, double angle);
