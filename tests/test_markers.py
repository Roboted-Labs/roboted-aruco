import cv2
import numpy as np
import pytest

from roboted_aruco.config import ProductRange
from roboted_aruco.markers import (
    decode_with_margin,
    get_dictionary,
    inner_bits,
    marker_cells,
    minimum_hamming_distance,
    render_marker,
)


@pytest.fixture(scope="module")
def dictionary():
    return get_dictionary("DICT_4X4_50")


def test_all_product_markers_decode_with_opencv(dictionary):
    for letter in ProductRange().letters():
        for marker_id in ProductRange().ids_for(letter):
            assert decode_with_margin(dictionary, marker_id) == [marker_id], marker_id


def test_marker_grid_has_black_border_and_six_cells(dictionary):
    cells = marker_cells(dictionary, 0)
    assert cells.shape == (6, 6)
    assert cells[0, :].all() and cells[-1, :].all()
    assert cells[:, 0].all() and cells[:, -1].all()


def test_inner_bits_are_four_by_four(dictionary):
    assert inner_bits(dictionary, 7).shape == (4, 4)


def test_marker_images_are_genuine_opencv_patterns(dictionary):
    image = render_marker(dictionary, 17, pixels_per_cell=20)
    reference = cv2.aruco.generateImageMarker(dictionary, 17, 120, borderBits=1)
    assert np.array_equal(image, reference)


def test_ids_in_product_have_useful_hamming_separation(dictionary):
    ids = [i for letter in ProductRange().letters() for i in ProductRange().ids_for(letter)]
    distance = minimum_hamming_distance(dictionary, ids)
    assert distance >= 3, "markers must stay distinguishable under bit errors"


def test_hamming_needs_two_ids(dictionary):
    from roboted_aruco.config import ConfigError

    with pytest.raises(ConfigError):
        minimum_hamming_distance(dictionary, [0])
