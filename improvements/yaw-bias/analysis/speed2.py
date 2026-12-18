"""GT-free: own crab (lateral angle of straight steps, deg) binned by speed, per run. Static distortion field => crab
independent of speed; uncompensated-translation shear => crab grows with speed."""
import sys
from common import *
bins = [0.3, 0.6, 0.9, 1.2, 1.5, 3.0]
for r in sys.argv[1:]:
    acc = {b: [0, 0, 0] for b in range(len(bins) - 1)}
    for seq in SEQS:
        P = load_poses(r.format(seq=seq))
        for k in range(1, len(P)):
            d = inv(P[k-1]) @ P[k]; l = np.linalg.norm(d[:3, 3])
            if abs(np.arctan2(d[1, 0], d[0, 0])) > np.radians(0.05): continue
            b = np.searchsorted(bins, l) - 1
            if 0 <= b < len(bins) - 1: a = acc[b]; a[0] += d[1, 3]; a[1] += d[0, 3]; a[2] += 1
    print(r[-30:], ' '.join(f"{bins[b]:.1f}-{bins[b+1]:.1f}: {np.degrees(np.arctan2(y, x)):+.3f} (n={n})" for b, (y, x, n) in acc.items() if n))
