import numpy as np
import pytest

from roboted_aruco.config import (
    ConfigError,
    CubeGeometry,
    ProductRange,
    default_marker_ids,
    product_range_from_dict,
)
from roboted_aruco.layout import FACES, cube_corners_mm, cube_layout, full_layout, marker_corners_mm


def test_default_geometry_matches_spec():
    g = CubeGeometry()
    assert g.edge_mm == 40.0
    assert g.marker_mm == 30.0
    assert g.margin_mm == pytest.approx(5.0)
    assert g.cell_mm == pytest.approx(5.0)
    assert g.dictionary == "DICT_4X4_50"
    assert g.construction == "monolithic"


def test_default_marker_ranges_follow_specification():
    assert default_marker_ids("A") == (0, 1, 2, 3, 4, 5)
    assert default_marker_ids("B") == (6, 7, 8, 9, 10, 11)
    assert default_marker_ids("C") == (12, 13, 14, 15, 16, 17)
    assert default_marker_ids("D") == (18, 19, 20, 21, 22, 23)
    assert default_marker_ids("E") == (24, 25, 26, 27, 28, 29)
    assert default_marker_ids("F") == (30, 31, 32, 33, 34, 35)


def test_default_product_range_has_unique_ids_within_dictionary():
    product = ProductRange()
    ids = [i for letter in product.letters() for i in product.ids_for(letter)]
    assert sorted(ids) == list(range(36))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"edge_mm": 0}, "edge_mm"),
        ({"marker_mm": 40.0}, "marker_mm"),
        ({"wall_mm": 25.0}, "wall_mm"),
        ({"inlay_depth_mm": 2.0}, "inlay_depth_mm"),
        ({"dictionary": "DICT_NOPE"}, "dictionary"),
        ({"construction": "sheet"}, "construction"),
    ],
)
def test_invalid_geometry_is_rejected_with_reason(kwargs, message):
    with pytest.raises(ConfigError, match=message):
        CubeGeometry(**kwargs)


def test_flat_panel_marker_must_fit_narrowest_plate():
    with pytest.raises(ConfigError, match="flat-panel"):
        CubeGeometry(construction="flat-panel", marker_mm=36.5)


def test_duplicate_marker_ids_across_cubes_are_rejected():
    with pytest.raises(ConfigError, match="used by cube"):
        ProductRange(cube_marker_ids={"A": (0, 1, 2, 3, 4, 5), "B": (5, 6, 7, 8, 9, 10)})


def test_marker_id_outside_dictionary_is_rejected():
    with pytest.raises(ConfigError, match="outside"):
        ProductRange(cube_marker_ids={"A": (0, 1, 2, 3, 4, 50)})


def test_wrong_number_of_ids_is_rejected():
    with pytest.raises(ConfigError, match="exactly 6"):
        ProductRange(cube_marker_ids={"A": (0, 1, 2)})


def test_json_configuration_round_trip():
    product = product_range_from_dict({"edge_mm": 40, "marker_mm": 30, "cubes": {"A": [0, 1, 2, 3, 4, 5]}})
    assert product.geometry.margin_mm == 5.0
    assert product.ids_for("A") == (0, 1, 2, 3, 4, 5)


def test_unknown_configuration_key_is_reported():
    with pytest.raises(ConfigError, match="unknown configuration keys"):
        product_range_from_dict({"edge_mm": 40, "colour": "red"})


def test_face_basis_is_right_handed_and_outward():
    for face in FACES:
        u, v, n = face.u_arr(), face.v_arr(), face.n_arr()
        assert np.allclose(np.cross(u, v), n), face.name
        assert np.isclose(np.linalg.norm(n), 1.0)


def test_marker_corners_are_upright_as_seen_from_outside():
    # Viewed from outside, TL is up-left, TR up-right, BR down-right, BL down-left.
    for face in FACES:
        c = marker_corners_mm(face, 40.0, 30.0)
        u, v = face.u_arr(), face.v_arr()
        assert np.allclose(c[0], face.n_arr() * 20 - 15 * u + 15 * v)
        assert np.allclose(c[1], face.n_arr() * 20 + 15 * u + 15 * v)
        assert np.allclose(c[2], face.n_arr() * 20 + 15 * u - 15 * v)
        assert np.allclose(c[3], face.n_arr() * 20 - 15 * u - 15 * v)
        # Corners lie on the face plane, 30 mm square.
        assert np.allclose(c @ face.n_arr(), 20.0)
        assert np.allclose(np.linalg.norm(c[1] - c[3]), 30 * np.sqrt(2))


def test_cube_layout_maps_each_face_to_its_marker():
    product = ProductRange()
    placements = cube_layout(product, "B")
    assert [p.marker_id for p in placements] == list(range(6, 12))
    assert [p.face.name for p in placements] == [f.name for f in FACES]


def test_full_layout_covers_all_36_markers_once():
    layout = full_layout(ProductRange())
    assert sorted(layout) == list(range(36))
    assert layout[13].cube_id == "C"


def test_cube_corners_span_the_edge():
    corners = cube_corners_mm(40.0)
    assert corners.shape == (8, 3)
    assert np.allclose(np.abs(corners), 20.0)
