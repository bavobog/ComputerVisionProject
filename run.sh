#!/usr/bin/env bash
# Builds IMLS-SLAM, fetches KITTI odometry data into data/, runs slam and scores it into a fresh results/.
#   bash run.sh                                 sequence 00, first 100 frames
#   SEQUENCES="00 05" FRAMES=200 bash run.sh    FRAMES=5000 runs whole sequences
# Needs cmake >= 3.17, a C++17 compiler with OpenMP, and python3 with requirements.txt installed.
# CMake fetches Eigen 3.4 when it is not installed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SEQUENCES=${SEQUENCES:-00}
FRAMES=${FRAMES:-100}

python3 -c 'import numpy, matplotlib' 2>/dev/null || { echo "run.sh: install numpy and matplotlib, e.g. apt install python3-numpy python3-matplotlib, or pip install -r requirements.txt inside a venv" >&2; exit 1; }

cmake -S . -B build/run -DCMAKE_BUILD_TYPE=Release
cmake --build build/run --target slam postprocess --parallel "$(getconf _NPROCESSORS_ONLN)"

rm -rf results && mkdir -p results/poses
{
    echo "date: $(date -u +%FT%TZ)"
    echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'), $(getconf _NPROCESSORS_ONLN) threads"
    echo "ram: $(awk '/MemTotal/ {printf "%.1f GB", $2 / 1048576}' /proc/meminfo)"
    echo "os: $(uname -srm)"
} > results/run_info.txt

for seq in $SEQUENCES; do
    dir=data/kitti/$seq
    python3 tools/fetch_kitti.py --seq "$seq" --frames "0:$FRAMES"
    n=$(find "$dir/velodyne" -name '*.bin' | wc -l)
    ((n < FRAMES)) || n=$FRAMES

    t0=$SECONDS
    build/run/slam "$dir" "$n" "results/poses/$seq.txt"
    echo "sequence $seq: $n frames, slam wall time $((SECONDS - t0)) s" | tee -a results/run_info.txt
    build/run/postprocess "$dir" "results/poses/$seq.txt" "results/poses/$seq.txt"

    python3 tools/plot.py map "$dir" "results/poses/$seq.txt" "results/figures/${seq}_map.png"
    if [[ -f "$dir/poses.txt" ]]; then
        python3 tools/evaluate.py "$dir" "results/poses/$seq.txt"
        python3 tools/plot.py errors "$dir" "results/poses/$seq.txt" "results/figures/${seq}_errors.png"
    fi
done
echo "total wall time (build, download, slam, evaluation): $SECONDS s" | tee -a results/run_info.txt
