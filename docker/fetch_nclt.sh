#!/bin/bash
# Download a prefix of NCLT session 2012-02-02 (public S3 bucket, no sign-up) for the GT evaluation:
#   fetch_nclt.sh <data>/nclt_raw [VEL_MB]
# ground truth CSV, ms25.csv from the sensor tarball, and only the first VEL_MB (default 250) MB of the
# velodyne tarball (velodyne_hits.bin is time ordered, so a prefix is a shorter recording; 250 MB gz -> ~593 MB bin = 254 s).
# Then convert inside the image:
#   docker run --rm -v <data>:/data immlio:demo bash -c "source /opt/ros/noetic/setup.bash; \
#     python3 /opt/demo/nclt_to_bag.py /data/nclt_raw /data/nclt/nclt_2012-02-02_head.bag && \
#     cp /data/nclt_raw/groundtruth_2012-02-02.csv /data/nclt/"
set -euo pipefail
d=${1:?out dir}; VEL_MB=${2:-250}; s=2012-02-02
B=https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu
mkdir -p "$d"
[ -s "$d/groundtruth_$s.csv" ] || curl -sSfL "$B/ground_truth/groundtruth_$s.csv" -o "$d/groundtruth_$s.csv"
[ -s "$d/ms25.csv" ] || curl -sSfL "$B/sensor_data/${s}_sen.tar.gz" | tar xzf - -C "$d" --strip-components=1 --wildcards '*/ms25.csv'
if [ ! -s "$d/velodyne_hits.bin" ]; then
  curl -sSL -r 0-$((VEL_MB*1000000)) "$B/velodyne_data/${s}_vel.tar.gz" | tar xzf - -C "$d" --strip-components=1 2>/dev/null || true
fi
ls -la "$d"
