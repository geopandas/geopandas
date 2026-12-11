from __future__ import annotations

import itertools
import typing

import numpy as np

import shapely

if typing.TYPE_CHECKING:
    from geopandas.array import GeometryArray


def _get_single_parts(data: GeometryArray) -> tuple[np.ndarray, np.ndarray]:
    """Explode (nested) multi-part geometries and collections into single parts.

    Returns the single-part geometries and, for each of them, the index of the
    geometry in ``data`` it belongs to. Missing geometries contribute no parts.
    """
    parts, index = shapely.get_parts(data, return_index=True)
    is_multi = shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT
    while is_multi.any():
        sub_parts, sub_index = shapely.get_parts(parts[is_multi], return_index=True)
        parts = np.concatenate([parts[~is_multi], sub_parts])
        index = np.concatenate([index[~is_multi], index[is_multi][sub_index]])
        is_multi = shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT
    return parts, index


def geodesic_area(arr: GeometryArray) -> np.ndarray:
    geod = arr.crs.get_geod()

    parts, index = _get_single_parts(arr._data)
    is_polygon = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    polygon_index = index[is_polygon]
    rings, ring_polygon = shapely.get_rings(parts[is_polygon], return_index=True)
    coords, ring_coords = shapely.get_coordinates(rings, return_index=True)

    ring_start = np.r_[0, np.cumsum(np.bincount(ring_coords, minlength=len(rings)))]
    ring_area = np.zeros(len(rings), dtype="float64")
    for i, (start, end) in enumerate(itertools.pairwise(ring_start)):
        lons, lats = coords[start:end, 0], coords[start:end, 1]
        ring_area[i] = abs(geod.polygon_area_perimeter(lons, lats)[0])
    is_exterior = np.ones(len(rings), dtype=bool)
    is_exterior[1:] = ring_polygon[1:] != ring_polygon[:-1]
    polygon_area = np.bincount(
        ring_polygon,
        weights=np.where(is_exterior, ring_area, -ring_area),
        minlength=len(polygon_index),
    )

    area = np.bincount(polygon_index, weights=polygon_area, minlength=len(arr)).astype(
        "float64", copy=False
    )
    area[shapely.is_missing(arr._data)] = np.nan
    return area


def geodesic_length(arr: GeometryArray) -> np.ndarray:
    geod = arr.crs.get_geod()

    parts, index = _get_single_parts(arr._data)
    is_polygon = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    rings, ring_polygon = shapely.get_rings(parts[is_polygon], return_index=True)
    curves = np.concatenate([parts[~is_polygon], rings])
    curve_index = np.concatenate([index[~is_polygon], index[is_polygon][ring_polygon]])
    coords, coord_curve = shapely.get_coordinates(curves, return_index=True)

    same_curve = coord_curve[:-1] == coord_curve[1:]
    start, end = coords[:-1][same_curve], coords[1:][same_curve]
    _, _, distance = geod.inv(start[:, 0], start[:, 1], end[:, 0], end[:, 1])
    segment_index = curve_index[coord_curve[:-1][same_curve]]

    length = np.bincount(segment_index, weights=distance, minlength=len(arr)).astype(
        "float64", copy=False
    )
    length[shapely.is_missing(arr._data)] = np.nan
    return length
