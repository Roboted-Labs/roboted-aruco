"""CAD tests. Skipped automatically when the optional 'cad' extra (CadQuery) is missing."""

import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

pytest.importorskip("cadquery")

from roboted_aruco.batch import generate_models, shelf_pack  # noqa: E402
from roboted_aruco.config import CubeGeometry, ProductRange  # noqa: E402
from roboted_aruco.export import (  # noqa: E402
    edge_report,
    meshes_from_parts,
    signed_volume,
    tessellate,
    write_3mf,
    write_step,
    write_stl,
)
from roboted_aruco.geometry import build_cube_model, footprint_mm  # noqa: E402
from roboted_aruco.metadata import cube_metadata  # noqa: E402

NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


@pytest.fixture(scope="module")
def cube_a():
    return build_cube_model(ProductRange(), "A")


@pytest.fixture(scope="module")
def panel_a():
    return build_cube_model(ProductRange(geometry=CubeGeometry(construction="flat-panel")), "A")


def test_monolithic_cube_is_40mm_and_two_materials(cube_a):
    body, inlay = cube_a.units[0].parts
    assert body.material == "white" and inlay.material == "black"
    bb = body.shape.BoundingBox()
    assert (bb.xlen, bb.ylen, bb.zlen) == pytest.approx((40.0, 40.0, 40.0), abs=1e-6)
    assert body.shape.isValid() and inlay.shape.isValid()


def test_monolithic_cube_is_hollow_and_light(cube_a):
    # 2 mm walls: outer 64000 mm3 minus inner 46656 mm3, minus pockets, plus inlays.
    assert 20.0 <= cube_a.mass_estimate_g() <= 30.0
    assert cube_a.volume_mm3("white") < 64000 - 36**3


def test_inlay_is_flush_and_six_marker_patterns_have_black_area(cube_a):
    inlay = cube_a.units[0].parts[1].shape
    bb = inlay.BoundingBox()
    # Inlays sit against the outer surface: their extent reaches the cube faces.
    assert max(bb.xmax, bb.ymax, bb.zmax) == pytest.approx(20.0, abs=1e-6)
    assert min(bb.xmin, bb.ymin, bb.zmin) == pytest.approx(-20.0, abs=1e-6)
    # Each black cell is 0.6 mm deep; total black volume is 0.6 * black-area over six faces.
    assert 2000 < inlay.Volume() < 3000


def test_bodies_are_closed_with_no_open_edges(cube_a):
    for unit in cube_a.units:
        for part in unit.oriented_parts():
            vertices, triangles = tessellate(part.shape)
            open_edges, _pinch = edge_report(triangles)
            assert open_edges == 0, part.name
            assert signed_volume(vertices, triangles) > 0, "triangles must face outward"


def test_pinch_edges_only_at_diagonal_black_cells(cube_a):
    # Diagonal black-cell contacts create pinch edges. They are expected; the count stays small.
    body = cube_a.units[0].oriented_parts()[0]
    _, triangles = tessellate(body.shape)
    _open, pinch = edge_report(triangles)
    assert pinch <= 20


def test_flat_panels_have_the_documented_outlines(panel_a):
    sizes = {}
    for unit in panel_a.units:
        bb = unit.parts[0].shape.BoundingBox()
        dims = sorted([round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)])
        sizes[unit.name.split("(")[0].strip()] = dims
    assert sizes["Cube A - +Z panel"] == [2.0, 40.0, 40.0]
    assert sizes["Cube A - +X panel"] == [2.0, 36.0, 40.0]
    assert sizes["Cube A - +Y panel"] == [2.0, 36.0, 36.0]


def test_flat_panels_have_same_total_shell_volume_as_monolithic(cube_a, panel_a):
    assert panel_a.volume_mm3("white") == pytest.approx(cube_a.volume_mm3("white"), rel=1e-6)


def test_footprint_matches_bed_orientation(panel_a):
    # A +Z panel lies flat (40 x 40); a +X panel lies on its 40 x 36 edge.
    footprints = {u.name: footprint_mm(u) for u in panel_a.units}
    assert footprints["Cube A - +Z panel (ID 0)"] == pytest.approx((40.0, 40.0))


def test_3mf_has_two_named_materials_and_objects(tmp_path, cube_a):
    meshes = meshes_from_parts(cube_a.units[0].oriented_parts())
    path = write_3mf(tmp_path / "cube.3mf", meshes, "test")
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    materials = [b.attrib["name"] for b in root.findall("m:resources/m:basematerials/m:base", NS)]
    objects = root.findall("m:resources/m:object", NS)
    assert materials == ["White PLA", "Black PLA"]
    assert len(objects) == 2
    for obj in objects:
        triangles = obj.findall("m:mesh/m:triangles/m:triangle", NS)
        vertices = obj.findall("m:mesh/m:vertices/m:vertex", NS)
        assert len(triangles) > 0
        limit = len(vertices)
        for tri in triangles:
            assert all(0 <= int(tri.attrib[k]) < limit for k in ("v1", "v2", "v3"))


def test_stl_is_binary_with_expected_triangle_count(tmp_path, cube_a):
    part = cube_a.units[0].oriented_parts()[0]
    mesh = meshes_from_parts([part])
    path = write_stl(tmp_path / "body.stl", mesh)
    data = path.read_bytes()
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    assert count == len(mesh[0].triangles)
    assert len(data) == 84 + 50 * count


def test_step_export_reimports_with_same_volume(tmp_path, cube_a):
    import cadquery as cq

    parts = cube_a.units[0].oriented_parts()
    path = write_step(tmp_path / "cube.step", parts)
    imported = cq.importers.importStep(str(path))
    total = sum(s.Volume() for s in imported.val().Solids()) if hasattr(imported.val(), "Solids") else 0
    expected = sum(p.shape.Volume() for p in parts)
    assert total == pytest.approx(expected, rel=1e-3)


def test_metadata_corners_are_consistent_with_cube_frame(cube_a):
    data = cube_metadata(ProductRange(), "A", cube_a)
    assert data["cube_id"] == "A"
    assert data["marker_ids"] == [0, 1, 2, 3, 4, 5]
    for face in data["faces"]:
        corners = np.array(face["corners_mm"])
        assert np.allclose(np.array(face["corners_m"]) * 1000, corners, atol=1e-3)
        normal = np.array(face["normal"])
        assert np.allclose(corners @ normal, 20.0, atol=1e-6)
        assert np.allclose(np.cross(face["u_axis"], face["v_axis"]), normal)


def test_shelf_pack_places_items_within_bed_without_overlap():
    footprints = [(40, 40)] * 6
    plates = shelf_pack(footprints, bed_mm=256, gap_mm=10)
    assert len(plates) == 1
    rects = []
    for _index, x, y in plates[0]:
        rects.append((x - 20, y - 20, x + 20, y + 20))
    for r in rects:
        assert 0 <= r[0] and r[2] <= 256 and 0 <= r[1] and r[3] <= 256
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
            assert not overlap


def test_shelf_pack_splits_when_bed_is_full():
    plates = shelf_pack([(120, 120)] * 3, bed_mm=256, gap_mm=10)
    assert len(plates) == 3


def test_generate_single_and_set_outputs(tmp_path):
    written = generate_models(
        ProductRange(), tmp_path, letters=["A", "B", "C"], formats=("3mf", "json"), sets=("three",)
    )
    names = {p.relative_to(tmp_path).as_posix() for p in written}
    assert "single/cube-A.3mf" in names
    assert "single/cube-C.json" in names
    assert "set-three/set-three_ABC.3mf" in names
    assert "set-three/set-three_ABC.json" in names
