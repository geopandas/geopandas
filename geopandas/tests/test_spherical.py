import shapely

import geopandas
from geopandas import GeoSeries
from geopandas._array_spherical import GeographyArray, from_spherely
from geopandas.array import GeometryDtype

import pytest
from geopandas.testing import assert_geodataframe_equal, assert_geoseries_equal

spherely = pytest.importorskip("spherely")


def test_array_constructor():
    points = [spherely.create_point(0, 0), spherely.create_point(1, 1)]
    arr = from_spherely(points)
    assert isinstance(arr, GeographyArray)
    # TODO should we use a default CRS here?
    assert arr.crs == "EPSG:4326"
    assert len(arr) == 2
    assert arr[0] == spherely.create_point(0, 0)
    assert arr[1] == spherely.create_point(1, 1)

    arr = from_spherely(points, crs=4258)
    assert arr.crs == "EPSG:4258"

    # TODO raise for non-geographic CRS?


# def test_geoseries_constructor():
#     # TODO implement support in GeoSeries.__init__


def test_astype():
    # cast between shapely <-> spherely

    # TODO add missing value here once supported
    ser = GeoSeries([shapely.Point(0, 0), shapely.Point(1, 1)], crs=4326)
    ser_spherical = ser.astype("geometry[spherical]")
    expected = GeoSeries(
        from_spherely(
            [spherely.create_point(0, 0), spherely.create_point(1, 1)], crs=4326
        )
    )
    assert_geoseries_equal(ser_spherical, expected)

    ser_spherical = ser.astype(GeometryDtype("spherical"))
    assert_geoseries_equal(ser_spherical, expected)

    gdf = geopandas.GeoDataFrame({"col": [1, 2], "geometry": ser})
    gdf_spherical = gdf.astype({"geometry": "geometry[spherical]"})
    expected = geopandas.GeoDataFrame({"col": [1, 2], "geometry": expected})
    assert_geodataframe_equal(gdf_spherical, expected)
