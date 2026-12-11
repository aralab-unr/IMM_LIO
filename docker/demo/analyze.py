#!/usr/bin/env python3
"""Summarize one run_one.sh output dir and print the demo verdict.

  analyze.py <out_dir> [--nclt-gt groundtruth_<date>.csv] [--json summary.json] [--ate-max 2.0]

Prints: poses, trajectory length, output latency (receive wall time minus bag time, offset by its minimum:
how far the node falls behind real time), IMM model probabilities mu (order of IMM_lio.cpp: kf_imm, kf_ca, kf_ct; parsed from the node log),
and with --nclt-gt the ATE RMSE vs. NCLT ground truth (evo, SE(3) Umeyama alignment).
PASS: >= 90 % of the expected 10 Hz poses, finite poses, ATE RMSE <= --ate-max (if GT given).
"""
import argparse, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--nclt-gt'); ap.add_argument('--json')
ap.add_argument('--ate-max', type=float, default=2.0)
a = ap.parse_args()
res = {}

tr = np.loadtxt(os.path.join(a.out, 'traj.txt'), ndmin=2)
res['poses'] = int(len(tr))
ok = len(tr) > 10 and bool(np.all(np.isfinite(tr)))
if len(tr) > 1:
    xyz = tr[:, 1:4]
    dur = float(tr[-1, 0] - tr[0, 0])
    res.update(duration_s=dur, length_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
               end_to_end_m=float(np.linalg.norm(xyz[-1] - xyz[0])))
    st = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    res.update(step_p99_m=float(np.percentile(st, 99)), step_max_m=float(st.max()),
               jumps_over_2m=int((st > 2.0).sum()))     # 10 Hz poses: > 2 m per step = > 20 m/s
    res['pose_rate_hz'] = (len(tr) - 1) / dur if dur > 0 else 0.0
    ok = ok and res['pose_rate_hz'] >= 9.0
w = os.path.join(a.out, 'traj.txt.wall')
if os.path.exists(w):
    m = np.loadtxt(w, ndmin=2)
    if len(m) > 1:
        lag = (m[:, 1] - m[:, 0]); lag = (lag - lag.min()) * 1e3
        res.update(lag_median_ms=float(np.median(lag)), lag_p95_ms=float(np.percentile(lag, 95)),
                   lag_final_ms=float(lag[-1]))

mus = []
for lf in glob.glob(os.path.join(a.out, 'laserMapping*.log')) + [os.path.join(a.out, 'launch.log')]:
    if not os.path.exists(lf): continue
    for line in open(lf, errors='replace'):
        mm = re.search(r'mu = \(([-\d.naife]+),([-\d.naife]+),([-\d.naife]+)\)', line)
        if mm:
            mus.append([float(v) for v in mm.groups()])
if mus:
    mu = np.array(mus[1:]) if len(mus) > 1 else np.array(mus)
    res['mu_updates'] = int(len(mu))
    res['mu_mean_kfimm_kfca_kfct'] = [round(float(v), 4) for v in np.nanmean(mu, axis=0)]
    res['mu_dominant_kfimm_kfca_kfct'] = [int(v) for v in np.bincount(np.nanargmax(np.nan_to_num(mu, nan=-1), axis=1), minlength=3)]
    res['mu_finite'] = bool(np.all(np.isfinite(mu)))

if a.nclt_gt and len(tr) > 10:
    from scipy.spatial.transform import Rotation as R
    from evo.core import sync, metrics
    from evo.core.trajectory import PoseTrajectory3D
    g = np.genfromtxt(a.nclt_gt, delimiter=',')
    g = g[np.all(np.isfinite(g), axis=1)]
    g = g[(g[:, 0] * 1e-6 >= tr[0, 0] - 1) & (g[:, 0] * 1e-6 <= tr[-1, 0] + 1)]
    q = R.from_euler('xyz', g[:, 4:7]).as_quat()
    gt = PoseTrajectory3D(positions_xyz=g[:, 1:4], orientations_quat_wxyz=q[:, [3, 0, 1, 2]], timestamps=g[:, 0] * 1e-6)
    qn = tr[:, 4:8] / np.linalg.norm(tr[:, 4:8], axis=1, keepdims=True)   # IMM-blended quaternion is not unit
    est = PoseTrajectory3D(positions_xyz=tr[:, 1:4], orientations_quat_wxyz=qn[:, [3, 0, 1, 2]], timestamps=tr[:, 0])
    gt, est = sync.associate_trajectories(gt, est, max_diff=0.05)
    est.align(gt, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((gt, est))
    s = ape.get_all_statistics()
    res.update(ate_rmse_m=float(s['rmse']), ate_mean_m=float(s['mean']), ate_max_m=float(s['max']),
               gt_matched_poses=int(gt.num_poses),
               gt_length_m=float(np.linalg.norm(np.diff(gt.positions_xyz, axis=0), axis=1).sum()))
    ok = ok and res['ate_rmse_m'] <= a.ate_max

for k, v in res.items():
    print('[demo]   %-28s %s' % (k, ('%.3f' % v) if isinstance(v, float) else v))
if a.json:
    json.dump(res, open(a.json, 'w'), indent=1)
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
