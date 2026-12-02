import numpy as np

import shapely
from shapely import wkt
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

import geopandas
from geopandas._compat import HAS_PYPROJ
from geopandas._geodesic import geodesic_area, geodesic_length
from geopandas.array import from_shapely

import pytest
from numpy.testing import assert_allclose

pytestmark = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not available")

pyproj = pytest.importorskip("pyproj")


def _geod(crs):
    return pyproj.CRS(crs).get_geod()


@pytest.fixture
def geod():
    return _geod(4326)


point = Point(5, 5)
point_empty = wkt.loads("POINT EMPTY")
line1 = LineString([(0, 0), (0, 1), (1, 1)])
line2 = LineString([(0, 0), (1, 0), (1, 1), (0, 1)])
multi_line = MultiLineString([line1, line2])
triangle = Polygon([(2, 0), (3, 0), (3, 1)])
square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
inner_square = Polygon([(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)])
nested_squares = Polygon(square.boundary, [inner_square.boundary])


def _reference_geodesic_area(geom, geod):
    """Geodesic area computed ring by ring with pyproj (orientation independent)."""
    if geom is None:
        return np.nan
    total = 0.0
    for part in shapely.get_parts(geom):
        if part.geom_type.startswith("Multi"):
            total += _reference_geodesic_area(part, geod)
        if part.geom_type == "Polygon" and not part.is_empty:
            total += abs(geod.geometry_area_perimeter(part.exterior)[0])
            for hole in part.interiors:
                total -= abs(geod.geometry_area_perimeter(hole)[0])
    return total


def _reference_geodesic_length(geom, geod):
    """Geodesic length computed curve by curve with pyproj (holes included)."""
    if geom is None:
        return np.nan
    total = 0.0
    for part in shapely.get_parts(geom):
        if part.is_empty:
            continue
        if part.geom_type.startswith("Multi"):
            total += _reference_geodesic_length(part, geod)
        if part.geom_type == "Polygon":
            rings = [part.exterior, *part.interiors]
            total += sum(geod.geometry_length(ring) for ring in rings)
        elif part.geom_type in ("LineString", "LinearRing"):
            total += geod.geometry_length(part)
    return total


def test_area(geod):
    multi = MultiPolygon([square, triangle])
    arr = from_shapely(
        [
            square,
            nested_squares,
            triangle,
            multi,
            point,
            GeometryCollection([square, point, multi]),
        ],
        crs=4326,
    )
    expected = np.array([_reference_geodesic_area(g, geod) for g in arr])

    result = geodesic_area(arr)

    assert_allclose(result, expected)
    assert result.dtype == "float64"
    assert result[0] == pytest.approx(12308778361.47, rel=1e-6)
    assert result[1] < result[0]
    assert result[3] == result[0] + result[2]
    assert result[4] == 0
    assert result[5] == result[0] + result[3]


def test_area_hole_orientation(geod):
    shell = [(0, 0), (1, 0), (1, 1), (0, 1)]
    hole = [(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)]
    arr = from_shapely(
        [
            Polygon(shell, [hole]),
            Polygon(shell, [hole[::-1]]),
            Polygon(shell[::-1], [hole]),
            Polygon(shell[::-1], [hole[::-1]]),
            Polygon(shell),
        ],
        crs=4326,
    )
    result = geodesic_area(arr)
    assert result[0] == result[1]
    assert result[0] == result[2]
    assert result[0] == result[3]
    assert result[0] == pytest.approx(_reference_geodesic_area(arr[0], geod))
    assert result[0] < result[4]


def test_length(geod):
    arr = from_shapely(
        [
            line1,
            multi_line,
            square,
            triangle,
            MultiPolygon([square, triangle]),
            GeometryCollection([square, line1]),
            square.exterior,
        ],
        crs=4326,
    )
    expected = np.array([_reference_geodesic_length(g, geod) for g in arr])
    result = geodesic_length(arr)

    assert_allclose(result, expected)
    assert result[2] == pytest.approx(443770.917, rel=1e-6)
    assert result[2] == result[6]
    assert result[4] == result[2] + result[3]
    assert result[5] == result[2] + result[0]


def test_length_includes_interior_rings(geod):
    multi = MultiPolygon([nested_squares, triangle])
    arr = from_shapely([nested_squares, multi], crs=4326)
    exterior = geod.geometry_length(nested_squares.exterior)
    interior = geod.geometry_length(nested_squares.interiors[0])
    t3_len = geod.geometry_length(triangle.exterior)

    result = geodesic_length(arr)

    assert result[0] == pytest.approx(exterior + interior)
    assert result[1] == pytest.approx(exterior + interior + t3_len)


@pytest.mark.parametrize("attr", ["area", "length"])
@pytest.mark.parametrize(
    "geoms",
    [
        [box(0, 0, 1, 1), None],
        [None, box(0, 0, 1, 1)],
        [None, None],
        [None, box(0, 0, 1, 1), None, box(0, 0, 1, 1)],
    ],
)
def test_are_length_missing_is_nan(attr, geoms):
    method = geodesic_area if attr == "area" else geodesic_length
    value = method(from_shapely([box(0, 0, 1, 1)], crs=4326))[0]
    expected = np.array([np.nan if g is None else value for g in geoms])

    arr = from_shapely(geoms, crs=4326)
    result = method(arr)

    assert_allclose(result, expected)


@pytest.mark.parametrize("attr", ["area", "length"])
def test_area_length_empty_and_non_polygonal(attr):
    arr = from_shapely(
        [
            square,
            point,
            point_empty,
            LineString(),
            MultiLineString(),
            Polygon(),
            MultiPolygon(),
            GeometryCollection(),
            GeometryCollection([Polygon()]),
        ],
        crs=4326,
    )

    method = geodesic_area if attr == "area" else geodesic_length
    result = method(arr)
    assert (result[1:] == 0.0).all()

    empty = method(from_shapely([], crs=4326))
    assert len(empty) == 0
    assert empty.dtype == "float64"


def test_area_length_geometry_collection(geod):
    flat = GeometryCollection([square, line1, point])
    nested = GeometryCollection([MultiPolygon([square, triangle]), line1])
    arr = from_shapely([flat, nested, square], crs=4326)
    sq_area = _reference_geodesic_area(square, geod)
    t3_area = _reference_geodesic_area(triangle, geod)
    sq_len = _reference_geodesic_length(square, geod)
    t3_len = _reference_geodesic_length(triangle, geod)
    l1_len = _reference_geodesic_length(line1, geod)

    area = geodesic_area(arr)
    length = geodesic_length(arr)

    assert_allclose(area, np.array([sq_area, sq_area + t3_area, sq_area]))
    assert_allclose(
        length, np.array([sq_len + l1_len, sq_len + t3_len + l1_len, sq_len])
    )


@pytest.mark.parametrize("attr", ["area", "length"])
def test_area_length_ignores_third_dimension(attr):
    poly_2d = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    poly_3d = Polygon([(0, 0, 1), (1, 0, 2), (1, 1, 3), (0, 1, 4)])
    line_2d = LineString([(0, 0), (1, 0), (1, 1)])
    line_3d = LineString([(0, 0, 1), (1, 0, 2), (1, 1, 3)])

    # mixed array of 2D and 3D geometries
    arr = from_shapely([poly_2d, poly_3d, line_2d, line_3d], crs=4326)

    if attr == "area":
        result = geodesic_area(arr)
    else:
        result = geodesic_length(arr)

    assert result[0] == result[1]
    assert result[2] == result[3]

    # array of only 3D geometries
    arr = from_shapely([poly_2d, line_2d], crs=4326)
    arr_3d = from_shapely([poly_3d, line_3d], crs=4326)
    if attr == "area":
        result_3d = geodesic_area(arr_3d)
        expected = geodesic_area(arr)
    else:
        result_3d = geodesic_length(arr_3d)
        expected = geodesic_length(arr)
    assert_allclose(result_3d, expected)


@pytest.mark.parametrize("attr", ["area", "length"])
def test_area_length_uses_ellipsoid_of_crs(attr):
    method = geodesic_area if attr == "area" else geodesic_length
    reference = (
        _reference_geodesic_area if attr == "area" else _reference_geodesic_length
    )

    wgs84 = method(from_shapely([square], crs=4326))[0]
    sphere = method(from_shapely([square], crs=4047))[0]

    assert wgs84 == pytest.approx(reference(square, _geod(4326)))
    assert sphere == pytest.approx(reference(square, _geod(4047)))
    assert wgs84 != sphere


def test_area_length_naturalearth(naturalearth_lowres):
    world = geopandas.read_file(naturalearth_lowres)
    arr = world.geometry.array
    geod = arr.crs.get_geod()

    area = geodesic_area(arr)
    length = geodesic_length(arr)

    assert np.isfinite(area).all()
    assert (area > 0).all()
    expected_area = [_reference_geodesic_area(g, geod) for g in world.geometry]
    np.testing.assert_allclose(area, expected_area, rtol=1e-9)
    expected_length = [_reference_geodesic_length(g, geod) for g in world.geometry]
    np.testing.assert_allclose(length, expected_length, rtol=1e-9)
    brazil_km2 = area[world["name"] == "Brazil"].item() / 1e6
    assert 8.4e6 < brazil_km2 < 8.6e6
