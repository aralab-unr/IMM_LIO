---
venue: IROS
year: 2024
repo: aralab-unr__IMM_LIO
url: https://github.com/aralab-unr/IMM_LIO
commit: b705bcb
paper: A Multi-model Fusion of LiDAR-inertial Odometry via Localization and Mapping
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_nclt.sh, docker/shim/fast_lio/Pose6D.h, docker/demo/ (run_demo.sh, run_one.sh, analyze.py, odom_to_tum.py, imm_nclt.launch, nclt.yaml, nclt_to_bag.py)
base_image: ros:noetic-perception-focal
gpu_required: "no"
data: "downloaded: NCLT 2012-02-02 first 254 s (public S3, ~250 MB gz velodyne prefix + ms25 + GT -> 1.75 GB bag); the authors' UNR sample bags (Google Drive folder) return 404 and the UrbanNav-HK bags are 35 GB each"
demo: headless IMM-LIO (3 ESIKFs + IMM mixing) on the NCLT bag at 1x, /Odometry recorded, ATE vs. NCLT ground truth, jumps, latency and IMM model probabilities, prints PASS/FAIL (ATE RMSE <= 2 m)
run_command: "docker build -t osrr/aralab-unr__imm_lio:demo . && docker run --rm --cpus=4 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/aralab-unr__imm_lio:demo"
result: partial
result_detail: "NCLT 2012-02-02 254 s (HDL-32E + 47 Hz MS25): IMM-LIO runs in real time (2526/2526 poses, output lag median 32 ms), IMM probabilities update (mean 0.33/0.33/0.33, all models dominate at times), but ATE RMSE 3.66 m (2 runs, identical) with 6 persistent jumps up to 10.8 m vs. FAST-LIO2 0.42 m on the same bag; paper's own datasets not obtainable, its accuracy claims not checked"
fixes: shim header docker/shim/fast_lio/Pose6D.h (common_lib.h includes <fast_lio/Pose6D.h> but the package generates imm_lio/Pose6D) via CPLUS_INCLUDE_PATH; build imm_lio_generate_messages_cpp first (no target dependency); create <pkg>/Log (unchecked fopen); headless launch without rviz; NCLT converter/config reused from the FAST-LIO replication; pip scipy 1.10.1 for evo
image_size: 4.6 GB
build_minutes: 3
work_minutes: 50
date: "2026-12-11"
---

## Summary

IMM-LIO builds in a ROS Noetic Docker image (CPU only) after one fix: a header left over from FAST-LIO2. It runs headless on a public dataset with ground truth: the first 254 s of NCLT 2012-02-02 (Velodyne HDL-32E with a 47 Hz Microstrain MS25 IMU). The three filters and the IMM model-probability update run in real time (2526 poses at 10 Hz, median output lag 32 ms). The trajectory is much worse than FAST-LIO2 on the same bag: ATE RMSE 3.66 m against 0.42 m. Six persistent pose jumps (up to 10.8 m, including a 10 m drop in z at t = 140 s) cause most of the error.

The paper's own data could not be used. The UNR campus bags are in a Google Drive folder that now returns 404. The UrbanNav-HK bags are 35 GB each, above the 2 GB limit. So the paper's claim that IMM-LIO is more accurate than FAST-LIO2 on its datasets could not be checked. Result: **partial** (the method runs end to end, but its accuracy is not reproduced on substitute data).

Paper identification: the README links the paper only as a Google Drive PDF, and the index records no title. A web search for IMM-LIO by the README's contacts (An Nguyen, Hung La, UNR) found the NSF PAR record "A Multi-model Fusion of LiDAR-inertial Odometry via Localization and Mapping" (A. D. Nguyen, C. P. Le, P. Walunj, A. Netchaev, T. N. Do, H. M. La; IEEE, ISBN 979-8-3503-7770-5). The record cites github.com/aralab-unr/IMM_LIO as its code and describes the same IMMKF-LIO method. I believe that ISBN belongs to the IROS 2024 proceedings, but the search results did not name the venue, so the IROS 2024 match is likely, not confirmed.

## Repository

- Git remote `https://github.com/aralab-unr/IMM_LIO`, HEAD `b705bcb` ("Update IMU_Processing.hpp").
- One catkin package `imm_lio` with node `immlio_mapping` (`src/IMM_lio.cpp`, `src/IMU_Processing.hpp`, `src/preprocess.cpp`). It is FAST-LIO2 (ikd-Tree, IKFoM) extended to three ESIKFs: `kf_imm`, `kf_ca` and `kf_ct` in `include/IKFoM_toolkit/immform/imm_form.hpp`. Each filter does its own IMU propagation and scan undistortion. The node mixes their position, orientation (a weighted quaternion sum), velocity, biases and covariance with IMM probabilities `mu`, which come from each filter's LiDAR likelihood. The transition matrix `p_ij` is hard-coded.
- Configs: `config/velodyne.yaml` (VLP-16, UrbanNav topics) and `config/ouster64.yaml`, plus launch files with rviz. There is no Dockerfile, test or bundled bag. `PCD/scans.pcd` is just an output map, and `supplement_material.pdf` gives the model transition matrices.
- README dependencies list the ZED SDK and CUDA, but the code uses neither.

## Steps

1. Read the README, CMakeLists and node. Only `sensor_msgs/PointCloud2` with per-point time and ring and `sensor_msgs/Imu` are needed.
2. Data:
   - The authors' sample-data Drive folder `1Bxe2sPL9lQXFsh6_xb5OAr8OxKFyTGON` returns 404 (embedded view and gdown: "Failed to retrieve folder contents ... status code 404").
   - The UrbanNav-HK TST bag (Dropbox) has `content-length: 35244535470` (35 GB).
   - I used the NCLT 2012-02-02 prefix bag and GT that our earlier FAST-LIO2 replication had already made. `docker/fetch_nclt.sh` and `docker/demo/nclt_to_bag.py` (copied from that replication) recreate them from the public NCLT S3 bucket. `nclt.yaml` holds the HDL-32E -> body extrinsic from the NCLT paper with `timestamp_unit: 0`, and uses the same node parameters as `launch/velodyne.launch`.
3. First build: `include/common_lib.h:8:10: fatal error: fast_lio/Pose6D.h: No such file or directory`. The package generates `imm_lio/Pose6D.h`, so the authors must have had FAST-LIO in their workspace. Passing `-DCMAKE_CXX_FLAGS=-I...` did not work because CMakeLists overwrites `CMAKE_CXX_FLAGS`. The fix is a shim header `docker/shim/fast_lio/Pose6D.h` (`typedef imm_lio::Pose6D Pose6D` in namespace `fast_lio`), added through `CPLUS_INCLUDE_PATH`. The build also makes `imm_lio_generate_messages_cpp` first, because the executable declares no dependency on the message target. It also creates `Log/`, since the node `fopen`s `Log/pos_log.txt` without checking the result. The build takes about 1 min after the apt/pip layers.
4. The demo scripts (`run_one.sh`, `odom_to_tum.py`, `analyze.py`) follow the FAST-LIO replication. They start roscore, launch the headless node (no rviz), play the bag at 1x and record `/Odometry` with receive wall times. The analysis reports trajectory length, per-step jumps, output lag, IMM `mu` statistics parsed from the node's ROS_WARN lines, and the evo ATE (SE(3) Umeyama; the IMM-blended quaternion is renormalised, because it is a weighted sum and not a unit quaternion). `runtime_pos_log` is never read from a parameter in this node, so the per-scan time CSV is never written. Real-time behaviour is therefore measured as output lag.
5. Run 1: ATE 3.666 m, FAIL. Run 2, together with FAST-LIO2 (image `osrr/hku-mars__fast_lio:demo` from the earlier replication, same bag, same time, `--cpus=4` each): IMM-LIO ATE 3.664 m, so the result is deterministic. FAST-LIO2 got 0.422 m at 13.8 ms per scan.
6. Jump analysis (run 2): six steps over 2 m at t = 0.2, 8.5, 11.3, 42.7, 140.3 and 171.1 s, for example `[-4.67,-22.39,1.74] -> [-7.53,-23.61,-8.60]` at 140 s. Each is a persistent offset, not a single-pose spike. The node logged only two "No point, skip this scan" warnings (at the start). I did not tune `p_ij`, the covariances or the extrinsics: the replication uses the authors' settings, and the same config gives 0.42 m with FAST-LIO2.

## Result

```
[run] IMM-LIO on nclt_2012-02-02_head.bag (rate 1.0), load: 0.84 0.94 1.60
[run] bag finished after 255 s wall, load: 0.85 0.92 1.43
[run] 2526 odometry poses -> /data/out/run2/traj.txt
[demo]   poses                        2526
[demo]   duration_s                   253.196
[demo]   length_m                     356.041
[demo]   end_to_end_m                 138.039
[demo]   step_p99_m                   0.448
[demo]   step_max_m                   10.800
[demo]   jumps_over_2m                6
[demo]   pose_rate_hz                 9.973
[demo]   lag_median_ms                32.076
[demo]   lag_p95_ms                   65.741
[demo]   mu_updates                   2526
[demo]   mu_mean_kfimm_kfca_kfct      [0.332, 0.3331, 0.3349]
[demo]   mu_dominant_kfimm_kfca_kfct  [919, 538, 1069]
[demo]   mu_finite                    True
[demo]   ate_rmse_m                   3.664
[demo]   ate_mean_m                   3.360
[demo]   ate_max_m                    6.950
[demo]   gt_matched_poses             2522
[demo]   gt_length_m                  248.678
[demo] RESULT: FAIL
```

FAST-LIO2 baseline on the same bag, in the same session: `scans 2526, time_mean_ms 13.845, length_m 254.301, ate_rmse_m 0.422, ate_max_m 1.355`.

| | IMM-LIO (this repo) | FAST-LIO2 (hku-mars HEAD) |
|---|---|---|
| ATE RMSE / max (NCLT 2012-02-02, 254 s, GT 249 m) | 3.66 m / 6.95 m | 0.42 m / 1.36 m |
| Estimated path length | 356 m (jumps) | 254 m |
| Real time at 1x | yes (lag median 32 ms, p95 66 ms) | yes (13.8 ms/scan) |
| Paper claim (UNR / UrbanNav data) | more accurate than FAST-LIO2 | not checkable here |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/aralab-unr__IMM_LIO.git
cd aralab-unr__IMM_LIO
docker build --progress=plain -t osrr/aralab-unr__imm_lio:demo .
docker/fetch_nclt.sh <data>/nclt_raw            # ~250 MB velodyne prefix + ms25 + GT from the NCLT S3 bucket
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/aralab-unr__imm_lio:demo \
  bash -c "source /opt/ros/noetic/setup.bash && mkdir -p /data/nclt && \
    python3 /opt/demo/nclt_to_bag.py /data/nclt_raw /data/nclt/nclt_2012-02-02_head.bag && \
    cp /data/nclt_raw/groundtruth_2012-02-02.csv /data/nclt/"
docker run --rm --cpus=4 --name osrr_immlio -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/aralab-unr__imm_lio:demo
# options: -e BAG=... -e GT=... -e RATE=1.0 -e ATE_MAX=2.0 -e OUT=/data/out/<name>
```

## Limitations / notes

- The demo prints FAIL on purpose. The PASS threshold is ATE RMSE <= 2 m (about 5x the FAST-LIO2 result on the same data), and IMM-LIO reaches 3.66 m. Everything else (build, real-time run, IMM probability updates, finite poses) works.
- NCLT is a substitute dataset: HDL-32E rather than the paper's VLP-16, a 47 Hz MS25 IMU rather than the ZED-M or UrbanNav IMUs, and a Segway. The low IMU rate, or the assumed identity MS25-to-body rotation, may hurt the per-model propagation more than FAST-LIO2's single model. I did not tune anything, so the gap may come partly from the data and not only from the method.
- Code observations (not changed): the IMM mixing writes only `pos`, `bg` and `ba` back into `state_point`. The published orientation is a non-normalised weighted sum of quaternions. `kf_ct` gets its own `P_ct` back rather than the mixed `P_final`. `runtime_pos_log` has no ROS parameter, so the timing CSV is never written. `common_lib.h` includes `fast_lio/Pose6D.h`, which breaks a standalone build.
- The README lists the ZED SDK and CUDA as dependencies, but the code uses neither. No GPU is needed, and the demo is CPU-only.
