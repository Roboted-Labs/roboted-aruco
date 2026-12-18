"""roboted-aruco: parametric ArUco tracking cubes for RobotEd.

The package has four layers that can be used independently:

* ``config`` / ``layout`` / ``markers`` - pure numpy/OpenCV, no CAD kernel needed.
* ``geometry`` / ``export`` / ``batch`` - CAD generation (requires the ``cad`` extra).
* ``calibration`` / ``estimation`` / ``tracker`` / ``recording`` - computer vision.
* ``transforms`` / ``evaluation`` / ``ros2`` - robot integration helpers.

Pose estimates produced by this package are *estimates*. They are not verified
ground truth; see ``docs/hardware_validation.md``.
"""

from roboted_aruco.version import __version__

__all__ = ["__version__"]
