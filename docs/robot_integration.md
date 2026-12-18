# Robot integration

## Coordinate frames

* **Cube frame:** origin at the cube centre; axes as described in `roboted_aruco/layout.py`.
  Metadata in `models/**/cube-X.json` gives every marker's corners in this frame.
* **Camera frame:** OpenCV convention (x right, y down, z forward). The tracker reports the cube
  origin (`tx_m, ty_m, tz_m`) and orientation (`quaternion_xyzw`, `rotation_matrix`) here.
  Units are metres.
* **Robot frame:** the base frame of your arm (for SO-101, the frame used by LeRobot).

A pose `(R, t)` maps cube points into the camera frame, `p_cam = R @ p_cube + t`. The
camera-to-robot transform `T_robot_camera` (4 x 4) maps camera points into the robot frame.
`roboted_aruco.transforms.cube_pose_in_robot` composes them.

## Camera-to-robot extrinsics

This package does not estimate the camera pose relative to the robot from the tracker itself.
Establish it separately:

1. Fix the camera rigidly.
2. Touch or hold a tool tip at ≥ 6 known robot positions spread across the workspace. Record the
   tip position in the robot frame.
3. Track a cube (or a marker board) at the same points, or detect the tip, and record its camera-frame
   position. Each pair is one row in the two CSV files (columns `x,y,z`, metres).
4. Fit and save the transform:

   ```bash
   roboted-aruco fit-transform --source cam_points.csv --destination robot_points.csv \
       --output calibration/camera_to_robot.json
   ```

5. Check the RMS residual. Then check a **held-out** point that was not used in the fit. The file
   is written with `validated: false`. Change it to `true` only after the held-out check passes.

## Multi-cube tracking

`CubeTracker` takes a list of cube letters and tracks each one. Overlapping cubes are handled
per cube: a cube's pose uses only its own markers. Pass `--cubes A,B,C` on the command line.

## Pick-and-place evaluation

Log one row per attempt in a CSV (see `roboted_aruco/evaluation.py`):

```
trial_id,target_x_m,target_y_m,target_z_m,achieved_x_m,achieved_y_m,achieved_z_m,grasped
```

Targets come from the tracker after transformation to the robot frame. Achieved positions come
from the robot's own reading of the place position, or from a second measurement. Then:

```bash
roboted-aruco evaluate trials.csv --tolerance-mm 10
```

`examples/so101_cube_target.py` turns a recording into a robot-frame target. It does not command
the robot.

## SO-101 and LeRobot

This repository does not include a LeRobot policy, environment or robot driver. The examples
produce robot-frame numbers that you can feed to your own controller. Before commanding motion:

* validate the camera-to-robot transform (section above);
* measure the grasp offset for your gripper (`GRASP_OFFSET_CUBE_M` in the example is a
  placeholder, currently zero);
* keep a hardware emergency stop within reach;
* run the arm slowly in a supervised test first.

## Optional ROS 2

`roboted_aruco/ros2.py` has two parts:

* `pose_stamped_fields` converts a sample into a plain dictionary (tested).
* `CubePosePublisher` publishes `geometry_msgs/PoseStamped` on
  `/roboted_aruco/cube_<X>/pose`. It imports `rclpy` only when constructed. It has not been run in CI.

`examples/ros2_publish_poses.py` shows the intended use.
