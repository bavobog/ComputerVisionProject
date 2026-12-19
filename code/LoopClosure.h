#pragma once

#include "PoseGraph.h"

#include <string>
#include <vector>

// The loops of a finished trajectory, measured from the scans of the sequence in sequenceDir alone. Every 10 m of
// path, frame j is paired with the nearest earlier frame i that it comes back near; matching scan j on the scans
// around i measures T_i^-1 T_j. A loop is kept only if the match passes every check and agrees with the loops
// next to it.
std::vector<LoopEdge> findLoops(const std::string& sequenceDir, const std::vector<Eigen::Isometry3d>& poses);
