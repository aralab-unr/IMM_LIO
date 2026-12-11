#!/usr/bin/env python3
"""Record nav_msgs/Odometry to a TUM file plus a receive log: odom_to_tum.py <topic> <out.txt>
<out.txt>: stamp x y z qx qy qz qw ; <out.txt>.wall: stamp wall_receive_time (for latency)."""
import sys, time, rospy
from nav_msgs.msg import Odometry
topic, out = sys.argv[1], sys.argv[2]
f = open(out, 'w'); fw = open(out + '.wall', 'w')
def cb(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    s = m.header.stamp.to_sec()
    f.write('%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n' % (s, p.x, p.y, p.z, q.x, q.y, q.z, q.w)); f.flush()
    fw.write('%.6f %.6f\n' % (s, time.time())); fw.flush()
rospy.init_node('odom_to_tum', anonymous=True)
rospy.Subscriber(topic, Odometry, cb, queue_size=10000)
rospy.spin()
