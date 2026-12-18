#!/usr/bin/env bash
# run.sh <out dir> (SEQS="04 07" runs fewer, DATA=<dir> points at another data/kitti): the combined pipeline on KITTI 00-10, from this branch's root with data in data/kitti/<seq>.
# 1. slam with the elevation patch (3 sequences at once, as kitti-results/ was run)
# 2. yawbias.py with the loop-measured rate of rates.txt   3. loopclose   4. zerocrab.py --whole   5. tools/evaluate.py
set -euo pipefail
out=$(realpath -m "$1"); root=$(git rev-parse --show-toplevel); seqs=${SEQS:-"00 01 02 03 04 05 06 07 08 09 10"}
mkdir -p "$out"/{slam,yb,loops,final}
src=$(mktemp -d); git -C "$root" worktree add -q --detach "$src" HEAD
git -C "$src" apply improvements/elevation/elevation.patch
cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$src/build" --target slam > /dev/null
cmake -S "$root/improvements/loop-closure" -B "$out/build-loopclose" -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$out/build-loopclose" > /dev/null
export OMP_WAIT_POLICY=passive SLAM="$src/build/slam" D="${DATA:-$root/data/kitti}" out
printf '%s\n' $seqs | xargs -P 3 -I{} sh -c '"$SLAM" "$D/{}" $(ls "$D/{}/velodyne" | wc -l) "$out/slam/{}.txt" > /dev/null 2> "$out/slam/{}.err"'
for s in $seqs; do
  rate=$(awk -v s="$s" '$1 == s { print $2 }' "$root/improvements/yaw-bias/rates.txt")
  python3 "$root/improvements/yaw-bias/yawbias.py" "$out/slam/$s.txt" "$out/yb/$s.txt" "$rate"
  "$out/build-loopclose/loopclose" "$D/$s" "$out/yb/$s.txt" "$out/loops/$s.txt" --log "$out/loops/$s.loops" --elevation 0.18 2> "$out/loops/$s.err"
  python3 "$root/improvements/zero-crab/zerocrab.py" --whole "$out/loops/$s.txt" "$out/final/$s.txt"
  python3 "$root/tools/evaluate.py" --results "$out/final" "$D/$s" "$out/final/$s.txt" > /dev/null
done
git -C "$root" worktree remove --force "$src"
cat "$out/final/metrics.csv"
