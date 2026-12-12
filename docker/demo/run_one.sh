#!/bin/bash
# Run IMM-LIO headless on one bag and record its /Odometry.
#   run_one.sh <bag> <out_dir> [rate]
# Outputs in <out_dir>: traj.txt (TUM), traj.txt.wall (receive times), laserMapping log, launch/play logs.
set -u
BAG=$1; OUT=$2; RATE=${3:-1.0}
mkdir -p "$OUT"
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11311}
export ROS_HOME=$OUT/ros_home OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
PORT=${ROS_MASTER_URI##*:}
source /ws/devel/setup.bash
roscore -p $PORT > $OUT/roscore.log 2>&1 &
RC=$!
for i in $(seq 50); do rosparam list >/dev/null 2>&1 && break; sleep 0.2; done
python3 /opt/demo/odom_to_tum.py /Odometry $OUT/traj.txt > $OUT/recorder.log 2>&1 &
REC=$!
roslaunch /opt/demo/imm_nclt.launch > $OUT/launch.log 2>&1 &
LP=$!
sleep 3
echo "[run] IMM-LIO on $(basename $BAG) (rate $RATE), load: $(cut -d' ' -f1-3 /proc/loadavg)"
T0=$(date +%s)
rosbag play -q -r $RATE $BAG > $OUT/play.log 2>&1
echo "[run] bag finished after $(( $(date +%s) - T0 )) s wall, load: $(cut -d' ' -f1-3 /proc/loadavg)"
sleep 3
kill -INT $LP; wait $LP
kill -INT $REC; wait $REC 2>/dev/null
kill -INT $RC; wait $RC 2>/dev/null
cp $ROS_HOME/log/latest/laserMapping*.log $OUT/ 2>/dev/null
echo "[run] $(wc -l < $OUT/traj.txt) odometry poses -> $OUT/traj.txt"
