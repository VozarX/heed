# SO-101 simulation model

Unmodified copy of `Simulation/SO101/so101_new_calib.xml` and the 13 meshes it references from
https://github.com/TheRobotStudio/SO-ARM100 (commit 141aea7bcac2744d92998e30268c413202a56f96),
licensed under Apache-2.0 (see LICENSE in this folder).

"New calibration": each joint's zero is the middle of its range (matches LeRobot's convention).
The gripper is a hinge joint in radians here; LeRobot reports it on a 0-100 scale.
