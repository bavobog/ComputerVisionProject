#pragma once

#include "Point3D.h"

#include <string>
#include <vector>

// Replaces points with the scan in filename, at most 250,000 points; drops a trailing partial record
void kittiLoader(const std::string& filename, std::vector<Point3D>& points);

// Replaces points with scan frame of the sequence in sequenceDir (velodyne/<frame>.bin), each point raised by
// the vertical-angle correction KITTI needs (paper, section VI-B)
void loadKittiScan(const std::string& sequenceDir, int frame, std::vector<Point3D>& points);
