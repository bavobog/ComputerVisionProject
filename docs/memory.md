# Memory and allocation inventory

This page records where the pipeline allocates memory on KITTI seq 00 at steady state, and which pull request (PR) fixes each hotspot. Every number here is measured. Rerun the commands below to reproduce them.

## How it was measured

- **Counter.** `allocBench` (`code/bench/AllocBench.cpp`) runs the per-frame stages and prints one TSV row per frame and stage: operator new calls, bytes, wall ms and peak RSS. `AllocCounter` replaces the global operator new, so it counts every `new`, including the array, nothrow and aligned forms. Ground-truth velodyne poses replace ICP's result, so the map is identical on every run.
- **heaptrack.** heaptrack records every `malloc`. That covers the paths the counter cannot see: nanoflann's `PooledAllocator`, C stdio, and `kittiLoader`'s read buffer.
- **Setup.** Seq 00, frames 0:120, `--max-scans 100`. "Steady state" means frames 100 to 119, after the map window is full. Release build, 16 OpenMP threads, GCC 15.2, run on 2026-12-12. Another process was using about 6 of the 16 cores during the runs, so the wall times are noisy. The allocation counts are not affected.

```sh
just data 0 0:120
seq=~/.cache/imls-slam/kitti/00   # the justfile's data_dir, plus kitti/00
just build Release
build/Release/allocBench $seq 0:120 --max-scans 100 > run.tsv
just build RelWithDebInfo
heaptrack --record-only build/RelWithDebInfo/allocBench $seq 0:120 --max-scans 100
heaptrack_print -f heaptrack.allocBench.*.zst -a -p
```

## Steady state per frame

The counter numbers come from 3 runs. Each cell shows the median over 60 frame-runs (20 frames in each of 3 runs), with the minimum and maximum in brackets.

| Stage | operator new calls | MB requested | Wall ms |
|---|---|---|---|
| `kittiLoader` | 18 [18–18] | 4.2 | 0.4 [0.3–9.5] |
| convert to `Point3D` (bench glue) | 1 | 6.9 | 0.3 [0.2–0.4] |
| `computeNormalsAndPlanarity` | 245,677 [243,361–246,489] | 15.2 | 33.1 [25.8–44.6] |
| `selectObservabilitySamples` | 11 [11–11] | 17.7 | 98.8 [85.3–114.1] |
| `ImlsMatcher::match` | 155,694 [109,062–168,611] | 460.9 [339.1–745.9] | 175.2 [39.2–229.2] |
| `transformScan` | 1 | 6.9 | 0.4 [0.4–1.0] |
| `MapManager::addScan` | 4 [4–6] | 103.9 [103.9–783.8] | 3,919 [3,334–4,494] |

- **Run-to-run spread.** The allocation counts are deterministic. All 3 runs made exactly 42,515,862 operator new calls and requested 77,135,106,609 bytes over the 120 frames. The mean steady frame took 3,849, 4,498 and 4,268 ms in the three runs. Peak RSS was 1,878 MB in each run.
- **Where the time goes.** `addScan` takes about 93 % of the steady frame time (93.8, 92.9 and 93.4 % in the three runs).

## Cross-check with heaptrack

One heaptrack run of a RelWithDebInfo build of the same code recorded these totals:
- 45,898,719 calls to allocation functions.
- 2.35 GB peak heap.
- 66.45 KB still allocated at exit.

Of those calls, 42,515,860 came through the counter's operator new, against 42,515,862 counted in the Release runs. The per-stage sums of heaptrack's call sites equal the counter's totals exactly. Over 120 frames those are: normals 29,174,312, match 13,281,624, addScan 591, load 2,160, sample 1,320, transform 120.

Do not compare against the counter inside the heaptrack run itself. heaptrack's own C++ bookkeeping calls the replaced operator new, so the counter reads 59,686,502 there.

Allocations the counter misses, from heaptrack:

| Site | Calls (120 frames) | Peak |
|---|---|---|
| nanoflann `PooledAllocator::malloc` (kd-tree nodes) | 3,382,354 | 192.6 MB |
| `kittiLoader` `malloc` read buffer, 4 MB each | 120 | freed every call |
| `fopen` (`__fopen_internal`) | 242 | 55.2 KB, the leaked `FILE`s |

- **PooledAllocator split.** 62,248 of the `PooledAllocator` calls come from the normals tree. The other 3,320,106 come from `divideTree`: half of those stacks show `MapManager::rebuildKDTree` as the caller, and the rest were recursed too deep for heaptrack to record the caller.
- **Eigen.** Eigen's aligned `malloc` made no calls, because the pipeline uses only fixed-size Eigen types.

Peak heap by site:
- `MapManager::addScan`: 2,039 MB. When the window grows, `flat_map_points_.reserve` holds the old and new copies of the map at once (1.36 GB). The `scan_buffer_` deque holds another 646 MB.
- The map tree's pool: 192.6 MB.
- The map tree's index vector: 97.1 MB.

## Hotspots and proposed fixes

Each fix changes allocation behaviour only and stays inside one owner's code. A fix that would change behaviour or an interface is flagged for its owner instead.

| Hotspot (measured, per steady frame) | Proposed fix | Owner | PR |
|---|---|---|---|
| `computeNormalsAndPlanarity`: two vectors per point, about 2N + 1 = 245,677 calls | Per-thread `neighbor_indices` and `out_dists_sq`, giving 2 × threads + 1 calls | bavo | 4b |
| `kittiLoader`: 17 reallocations from unreserved `push_back`, plus a leaked `FILE` per call | Reserve to the record count, and delete the duplicate `fopen` | DikkeTeen | 4a |
| `kittiLoader`: a 4 MB `malloc` read buffer per call | Read records straight into the reserved `points` | DikkeTeen | later, owner to decide |
| `MapManager::queryRadius`: nanoflann's result vector grows per query, 13.1 M calls over 120 frames (about 460 MB per frame), and every neighbour `Point3D` is copied out | Keep the `indices_dists` buffer across queries (one per thread). Returning indices instead of copies changes the interface, so flag that for bavo | bavo | later |
| `MapManager::addScan`: copies the scan into the deque (6.9 MB) and rebuilds the tree index (97 MB) every frame | `std::move` the transformed scan into the window. Re-flattening the whole window (about 690 MB of copying per frame, which reuses capacity at steady state) and rebuilding the tree over 12 M points dominate the frame time. Fixing that changes the data structure, so flag it for bavo | bavo | later |
| `ImlsMatcher::match`: each thread's `neighbors_buf` is recreated every ICP iteration, about 149 k `reserve` calls over 120 frames | Hoist the per-thread buffers out of the iteration loop | sotsukke | later |
| `selectObservabilitySamples`: 9 index arrays and 9 full sorts of N, 11 calls and 99 ms | Reuse one index array across the 9 lists (allocation). The time is in the sorts. `partial_sort` could change how ties are ordered, so flag that for bavo | bavo | later |

## Caveat for allocation tests

An optimizing compiler may remove a `new`/`delete` pair whose memory never escapes. A deliberately seeded `std::vector<double>(1000)` that nobody read did not appear in the count at all. After its pointer escaped, the normals stage rose by exactly 1 call and 8,000 bytes per frame. Guard tests must therefore use the result of every allocation they expect to count.
