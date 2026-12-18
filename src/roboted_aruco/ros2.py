"""Optional ROS 2 adapter. Not required by any other part of the package.

The pure-Python helpers here are tested in CI. :class:`CubePosePublisher` needs
``rclpy`` and ``geometry_msgs`` from a ROS 2 installation (for example Humble or
Jazzy). It has not been run in this repository's CI; see docs/robot_integration.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from roboted_aruco.pose import TrackSample, quaternion_from_matrix


def pose_stamped_fields(sample: TrackSample, frame_id: str = "camera_color_optical_frame") -> dict[str, Any]:
    """Plain-dict version of a geometry_msgs/PoseStamped for one sample (no ROS import)."""
    if sample.translation_m is None or sample.rotation_matrix is None:
        raise ValueError("sample has no pose")
    quat = (
        sample.quaternion_xyzw
        if sample.quaternion_xyzw is not None
        else quaternion_from_matrix(sample.rotation_matrix)
    )
    return {
        "header": {"frame_id": frame_id, "stamp_s": sample.timestamp_s},
        "child_frame_id": f"cube_{sample.cube_id}",
        "position": {
            k: float(v) for k, v in zip("xyz", np.asarray(sample.translation_m, dtype=float), strict=False)
        },
        "orientation": {k: float(v) for k, v in zip("xyzw", np.asarray(quat, dtype=float), strict=False)},
        "status": sample.status,
        "valid": sample.valid,
    }


class CubePosePublisher:  # pragma: no cover - requires a ROS 2 installation
    """Publishes ``geometry_msgs/PoseStamped`` for each valid cube sample."""

    def __init__(self, topic_prefix: str = "/roboted_aruco") -> None:
        try:
            import rclpy  # type: ignore[import-not-found]
            from geometry_msgs.msg import PoseStamped  # type: ignore[import-not-found]
            from rclpy.node import Node  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("ROS 2 (rclpy, geometry_msgs) is not available in this environment") from exc
        rclpy.init()
        self._rclpy = rclpy
        self._PoseStamped = PoseStamped
        self._node = Node("roboted_aruco_cube_pose")
        self._publishers: dict[str, Any] = {}
        self._prefix = topic_prefix

    def publish(self, samples: list[TrackSample]) -> None:
        for sample in samples:
            if not sample.valid:
                continue
            if sample.cube_id not in self._publishers:
                self._publishers[sample.cube_id] = self._node.create_publisher(
                    self._PoseStamped, f"{self._prefix}/cube_{sample.cube_id}/pose", 10
                )
            fields = pose_stamped_fields(sample)
            msg = self._PoseStamped()
            msg.header.frame_id = fields["header"]["frame_id"]
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (
                fields["position"]["x"],
                fields["position"]["y"],
                fields["position"]["z"],
            )
            (
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ) = (
                fields["orientation"]["x"],
                fields["orientation"]["y"],
                fields["orientation"]["z"],
                fields["orientation"]["w"],
            )
            self._publishers[sample.cube_id].publish(msg)

    def close(self) -> None:
        self._node.destroy_node()
        self._rclpy.shutdown()
