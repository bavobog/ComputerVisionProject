#!/usr/bin/env bash
# Builds dist/imls-slam.zip: the committed repo, report.pdf, and a results/ made from our committed poses of
# KITTI 00-10 (kitti-results/fixes/final/, what run.sh makes with FRAMES=5000), scored and plotted as run.sh does.
# Needs all scans and ground truth of 00-10 in data/kitti/ and python3 with requirements.txt installed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
rm -rf dist && mkdir -p dist

git archive --prefix=imls-slam/ HEAD ':!ProjectDetails.pdf' ':!report/main.pdf' | tar -x -C dist
cp report/main.pdf dist/imls-slam/report.pdf

results=dist/imls-slam/results
for seq in 00 01 02 03 04 05 06 07 08 09 10; do
    dir=data/kitti/$seq
    poses=kitti-results/fixes/final/$seq.txt
    python3 tools/evaluate.py "$dir" "$poses" --results "$results"
    python3 tools/plot.py errors "$dir" "$poses" "$results/figures/${seq}_errors.png"
    python3 tools/plot.py map "$dir" "$poses" "$results/figures/${seq}_map.png"
done

for f in algorithm.txt results/metrics.csv results/figures; do
    [[ -e dist/imls-slam/$f ]] || echo "warning: the zip lacks $f" >&2
done
(cd dist && python3 -m zipfile -c imls-slam.zip imls-slam)
echo "wrote dist/imls-slam.zip"
