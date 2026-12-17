#!/usr/bin/env bash
# Builds dist/imls-slam.zip: the committed repo, plus report.pdf and results/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
rm -rf dist && mkdir -p dist

git archive --prefix=imls-slam/ HEAD ':!ProjectDetails.pdf' ':!report/main.pdf' | tar -x -C dist
cp report/main.pdf dist/imls-slam/report.pdf
cp -r results dist/imls-slam/

for f in algorithm.txt results/metrics.csv results/figures; do
    [[ -e dist/imls-slam/$f ]] || echo "warning: the zip lacks $f" >&2
done
(cd dist && python3 -m zipfile -c imls-slam.zip imls-slam)
echo "wrote dist/imls-slam.zip"
