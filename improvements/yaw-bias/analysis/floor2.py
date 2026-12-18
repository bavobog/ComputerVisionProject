"""Metric floor (diagnostic, uses GT): keep GT orientation and GT step lengths, move along a body direction that is a
constant mounting offset plus the sideslip of a sensor L m ahead of the rear axle (lateral = L * yaw step), with L and the
offsets least-squares fitted to GT per sequence (generous to GT). Score against GT."""
from common import *
A = []; per = {}
for seq in SEQS:
    tr, gt, est, gv, ev = velo_run(seq, MAIN + f'{seq}.txt')
    n = len(gv); dg = np.array([inv(gv[k-1]) @ gv[k] for k in range(1, n)]); t = dg[:, :3, 3]; l = np.linalg.norm(t, axis=1)
    w = np.array([log(d[:3, :3])[2] for d in dg]); m = l > 0.3
    # lateral component y = a*l + L*w (fit), vertical z = c*l (fit)
    X = np.c_[l[m], w[m]]; (a, L), *_ = np.linalg.lstsq(X, t[m, 1], rcond=None); c = np.sum(t[m, 2] * l[m]) / np.sum(l[m] ** 2)
    P = gv.copy()
    for k in range(1, n):
        y = a * l[k-1] + L * w[k-1]; z = c * l[k-1]; x = np.sqrt(max(l[k-1] ** 2 - y * y - z * z, 0))
        P[k, :3, 3] = P[k - 1, :3, 3] + gv[k - 1, :3, :3] @ np.array([x, y, z])
    e = errs(gt, tr @ P @ inv(tr)); A.append(e); per[seq] = 100 * np.mean([x[1] for x in e])
    print(f"{seq} L {L:+.2f} m  t {per[seq]:.3f}", flush=True)
p = pooled(A); print(f"floor: mean {np.mean(list(per.values())):.3f} pooled {p[0]:.3f}")
