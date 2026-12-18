"""Shared helpers: load runs in the velodyne frame, SE(3) log/exp, devkit metric, pooled metric."""
import sys, numpy as np
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from kitti import load_run, load_velo_to_cam, load_poses
from evaluate import kitti_metric, segment_errors, KITTI_LENGTHS
D = os.environ.get('KITTI', os.path.join(ROOT, 'data/kitti')) + '/'
MAIN = os.path.join(ROOT, 'kitti-results/9eb89af/')
SEQS = [f'{i:02d}' for i in range(11)]
PAPER = dict(zip(SEQS, [0.50, 0.82, 0.53, 0.68, 0.33, 0.32, 0.33, 0.33, 0.80, 0.55, 0.53]))
DAY = {'00': 'A', '01': 'A', '02': 'A', '03': 'B', **{s: 'C' for s in SEQS[4:]}}

def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def exp(w):
    a = np.linalg.norm(w)
    if a < 1e-15: return np.eye(3) + hat(w)
    K = hat(w / a); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / 2 if a < 1e-9 else a / (2 * np.sin(a)) * v
def inv(T): return np.linalg.inv(T)

def velo_run(seq, path):
    """(Tr, gt_cam, est_cam, gt_velo, est_velo)"""
    tr = load_velo_to_cam(D + seq + '/calib.txt'); gt, est = load_run(D + seq, path)
    ti = inv(tr)
    return tr, gt, est, ti @ gt @ tr, ti @ est @ tr

def errs(gt, est):
    return segment_errors(gt, est, KITTI_LENGTHS)

def pooled(err_lists):
    e = [x for l in err_lists for x in l]
    return 100 * np.mean([x[1] for x in e]), np.degrees(np.mean([x[2] for x in e]))

def score_dir(path_fmt, seqs=SEQS):
    """per-seq (t, r), mean t, pooled (t, r). path_fmt like '/dir/{seq}.txt'"""
    per, allerr = {}, []
    for s in seqs:
        gt, est = load_run(D + s, path_fmt.format(seq=s))
        e = errs(gt, est); allerr.append(e)
        per[s] = (100 * np.mean([x[1] for x in e]), np.degrees(np.mean([x[2] for x in e])))
    return per, np.mean([per[s][0] for s in seqs]), pooled(allerr)
