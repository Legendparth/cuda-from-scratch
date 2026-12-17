#!/usr/bin/env python3
"""Extracts grayscale frames from a ROS bag into PGM files for ./build/conv2d.

ROS 1 bag: needs `rosbag` and `cv_bridge` (source your ROS setup first).
Usage: python3 scripts/rosbag_to_pgm.py my.bag /camera/image_raw data/frames 10
For ROS 2 bags use the `rosbags` pip package or `ros2 bag` instead; the PGM writing part is the same.
"""
import sys, pathlib
import cv2
import rosbag
from cv_bridge import CvBridge

bag_path, topic, out_dir, every = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), int(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
br = CvBridge()
with rosbag.Bag(bag_path) as bag:
    for i, (_, msg, _) in enumerate(bag.read_messages(topics=[topic])):
        if i % every:
            continue
        img = br.imgmsg_to_cv2(msg, desired_encoding="mono8")
        cv2.imwrite(str(out_dir / f"frame_{i:06d}.pgm"), img)  # binary P5
print("done")
