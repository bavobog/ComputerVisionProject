set shell := ["bash", "-euo", "pipefail", "-c"]

data_dir := env("IMLS_DATA", env("XDG_CACHE_HOME", env("HOME") / ".cache") / "imls-slam")

default:
    @just --list

build type="Debug":
    cmake -S . -B build/{{type}} -G Ninja -DCMAKE_BUILD_TYPE={{type}}
    cmake --build build/{{type}}

test type="Debug": (build type)
    ctest --test-dir build/{{type}} --output-on-failure

# Fetch KITTI odometry frames into the cache, e.g. `just data 0 0:120`. Reruns skip what is present.
data seq="0" frames=":":
    python3 tools/fetch_kitti.py --root "{{data_dir}}/kitti" --seq {{seq}} --frames {{frames}}

# Top-down plot of one cached scan, e.g. `just plot-scan 0 0`.
plot-scan seq="0" frame="0":
    just data {{seq}} {{frame}}:$(({{frame}} + 1))
    python3 tools/plot.py scan "{{data_dir}}/kitti/$(printf %02d {{seq}})/velodyne/$(printf %06d {{frame}}).bin" \
        "out/scan_$(printf %02d_%06d {{seq}} {{frame}}).png"

clean:
    rm -rf build out
