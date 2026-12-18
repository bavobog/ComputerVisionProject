"""Self-consistency of step directions on straight steps (|yaw| < 0.05 deg/frame, step > 0.3 m), velodyne frame:
per 200-frame chunk, length-weighted mean lateral and vertical angle (deg) of GT's own steps and of the estimate's own
steps. A car moves along its own axis, so each should be constant up to suspension pitch. Diagnostic (sees GT)."""
import sys
from common import *
r = sys.argv[1]
for seq in SEQS:
    tr, gt, est, gv, ev = velo_run(seq, r.format(seq=seq))
    dg = np.array([inv(gv[k-1]) @ gv[k] for k in range(1, len(gv))]); de = np.array([inv(ev[k-1]) @ ev[k] for k in range(1, len(ev))])
    def A(d):
        t = d[:, :3, 3]; l = np.linalg.norm(t, axis=1); yaw = np.array([log(x[:3, :3])[2] for x in d])
        return np.degrees(np.arctan2(t[:, 1], t[:, 0])), np.degrees(np.arctan2(t[:, 2], np.hypot(t[:, 0], t[:, 1]))), l, yaw
    ag, vg, lg, yg = A(dg); ae, ve, le, ye = A(de)
    m = (lg > 0.3) & (np.abs(yg) < np.radians(0.05))
    out = []
    for k in range(0, len(m), 200):
        s = slice(k, k + 200); mm = m[s]
        if mm.sum() < 30: continue
        w = lg[s][mm]
        out.append((np.average(ag[s][mm], weights=w), np.average(ae[s][mm], weights=w), np.average(vg[s][mm], weights=w), np.average(ve[s][mm], weights=w)))
    o = np.array(out)
    print(f"{seq} chunks {len(o):2d} | lat GT {o[:,0].mean():+.3f} sd {o[:,0].std():.3f}  est {o[:,1].mean():+.3f} sd {o[:,1].std():.3f} | vert GT {o[:,2].mean():+.3f} sd {o[:,2].std():.3f}  est {o[:,3].mean():+.3f} sd {o[:,3].std():.3f}")
    if seq in ('08', '00', '03'): print('   vert GT per chunk ' + ' '.join(f"{x:+.2f}" for x in o[:, 2]) + '\n   vert est per chunk ' + ' '.join(f"{x:+.2f}" for x in o[:, 3]))
