#!/usr/bin/env bash
# The paper's n, s, object-removal and random-sampling ablations (section VI-B) on KITTI 00-10, 3 slam runs at a time.
# Poses go to kitti-results/ablations/<config>/<seq>.txt. Rerunning skips finished runs.
set -euo pipefail
cd "$(dirname "$0")/.."
configs=("s10 --s 10" "s1000 --s 1000" "n1 --n 1" "n5 --n 5" "n10 --n 10" "noremoval --no-object-removal" "random --random-sampling" "n300 --n 300")
# 9eb89af's wall times, measured 3 at a time; s1000 runs slower than that
awk -F, -v n=${#configs[@]} 'NR > 1 {s += $6} END {printf "about %.1f h for %d configs, from %s\n", s * n / 3 / 3600, n, strftime("%T")}' \
    kitti-results/table1.csv
for config in "${configs[@]}"; do
    for seq in 02 00 08 05 09 10 01 06 07 03 04; do echo "$seq $config"; done
done | xargs -P 3 -L 1 bash -c '
    seq=$0 name=$1; shift
    out=kitti-results/ablations/$name/$seq.txt
    [[ -f $out ]] && exit 0
    mkdir -p "$(dirname "$out")"
    frames=$(ls data/kitti/$seq/velodyne | wc -l)
    OMP_NUM_THREADS=5 build/Release/slam data/kitti/$seq "$frames" "$out.part" "$@" > /dev/null && mv "$out.part" "$out" \
        && echo "$(date +%T) $name $seq done" || echo "$(date +%T) $name $seq FAILED"'
