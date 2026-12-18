"""Which part of GT wanders, heading or position? Per 50-frame block on moving frames: d_psi = GT yaw - est yaw,
d_chi = GT path direction - est path direction (both in the world frame, est aligned at frame 0). Our own chi - psi is
nearly constant, so the GT part that disagrees with its other part shows up in only one of the two. Report the rms of
each after removing a smooth trend (running mean over 9 blocks = our slow drift). Diagnostic (sees GT)."""
import sys
from common import *
r = sys.argv[1]
for seq in SEQS:
    tr, gt, est, gv, ev = velo_run(seq, r.format(seq=seq))
    n = len(gv); B = 50
    def yaw(T): return np.arctan2(T[:, 1, 0], T[:, 0, 0])
    pg, pe = gv[:, :3, 3], ev[:, :3, 3]
    psig, psie = np.unwrap(yaw(gv)), np.unwrap(yaw(ev))
    dp, dc = [], []
    for k in range(0, n - B, B):
        a, b = k, k + B
        vg, ve = pg[b] - pg[a], pe[b] - pe[a]
        if np.linalg.norm(vg) < 15: dp.append(np.nan); dc.append(np.nan); continue
        chig, chie = np.arctan2(vg[1], vg[0]), np.arctan2(ve[1], ve[0])
        dc.append(np.angle(np.exp(1j * (chig - chie))))
        dp.append(np.angle(np.exp(1j * (np.mean(psig[a:b + 1]) - np.mean(psie[a:b + 1])))))
    dp, dc = np.degrees(np.array(dp)), np.degrees(np.array(dc))
    def hp(x):
        y = x.copy(); out = []
        for i in range(len(x)):
            w = x[max(0, i - 4): i + 5]; w = w[~np.isnan(w)]
            if not np.isnan(x[i]) and len(w) >= 5: out.append(x[i] - w.mean())
        return np.sqrt(np.mean(np.square(out))) if out else np.nan
    print(f"{seq} blocks {np.sum(~np.isnan(dp)):3d} | hp rms GT-est heading {hp(dp):.3f} deg | path direction {hp(dc):.3f} deg | (chi-psi) {hp(dc - dp):.3f}")
