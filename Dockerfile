# IMM-LIO (IROS 2024, aralab-unr) -- headless ROS 1 Noetic replication image.
#
# Builds this checkout (catkin package imm_lio -> immlio_mapping) in /ws/src/IMM_LIO.
# The authors' sample bags (UNR campus, Google Drive folder) are no longer public and the UrbanNav-HK bags
# used in the paper are 35 GB, so the demo uses a public ground-truth dataset instead:
# the first 254 s of NCLT 2012-02-02 (Velodyne HDL-32E + Microstrain MS25 IMU, ~250 MB download).
#
# Build:
#   docker build --progress=plain -t osrr/aralab-unr__imm_lio:demo .
# Data (on the host, needs curl+tar; then convert inside the image, ~1.75 GB bag):
#   docker/fetch_nclt.sh <data>/nclt_raw
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/aralab-unr__imm_lio:demo \
#     bash -c "source /opt/ros/noetic/setup.bash && mkdir -p /data/nclt && \
#       python3 /opt/demo/nclt_to_bag.py /data/nclt_raw /data/nclt/nclt_2012-02-02_head.bag && \
#       cp /data/nclt_raw/groundtruth_2012-02-02.csv /data/nclt/"
# Demo (IMM-LIO headless on the bag at 1x, trajectory vs. NCLT ground truth, prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --cpus=4 --name osrr_immlio -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/aralab-unr__imm_lio:demo
# Options: -e BAG=/data/... -e GT=/data/....csv -e RATE=1.0 -e ROS_MASTER_URI=http://localhost:<port>
FROM ros:noetic-perception-focal

ENV DEBIAN_FRONTEND=noninteractive OMP_NUM_THREADS=3
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake python3-pip python3-dev python3-numpy libeigen3-dev libpcl-dev \
        ros-noetic-pcl-ros ros-noetic-eigen-conversions ros-noetic-tf procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir evo==1.28.0 scipy==1.10.1

COPY . /ws/src/IMM_LIO
# the node writes its debug logs to <package>/Log (fopen without check)
# include/common_lib.h includes <fast_lio/Pose6D.h> (left over from FAST-LIO2; the package generates
# imm_lio/Pose6D.h), so the build fails without FAST-LIO in the workspace: add a one-line shim header.
# The message target is built first because CMakeLists.txt declares no dependency on it.
RUN mkdir -p /ws/src/IMM_LIO/Log \
    && cd /ws && source /opt/ros/noetic/setup.bash \
    && export CPLUS_INCLUDE_PATH=/ws/src/IMM_LIO/docker/shim \
    && catkin_make -j3 -DCMAKE_BUILD_TYPE=Release imm_lio_generate_messages_cpp && catkin_make -j3

COPY docker/demo /opt/demo
RUN chmod +x /opt/demo/*.sh /opt/demo/*.py
CMD ["/opt/demo/run_demo.sh"]
