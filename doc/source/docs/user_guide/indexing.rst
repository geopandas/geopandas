.. currentmodule:: geopandas

.. ipython:: python
   :suppress:

   import geopandas


Indexing and selecting data
===========================

GeoPandas inherits the standard pandas_ methods for indexing and selecting
data. This includes label based indexing with :attr:`~pandas.DataFrame.loc`
and integer position based indexing with :attr:`~pandas.DataFrame.iloc`, which
apply to both :class:`GeoSeries` and :class:`GeoDataFrame`. For more
information, see the pandas_ documentation.

.. _pandas: http://pandas.pydata.org/pandas-docs/stable/indexing.html

The examples below use the ``geoda.chile_labor`` dataset.

.. ipython:: python

   import geodatasets

   chile = geopandas.read_file(geodatasets.get_path("geoda.chile_labor"))


Selecting columns
-----------------

The return type depends on the dtypes of the selected columns. In this
dataset, ``geometry`` has a geometry dtype, while the other columns shown
below do not:

.. ipython:: python

   chile.dtypes[["mun", "area_km2", "geometry"]]

Selecting a single geometry column returns a :class:`GeoSeries`, selecting
a non-geometry column returns a pandas :class:`~pandas.Series`:

.. ipython:: python

   type(chile["geometry"])
   type(chile["mun"])

Selecting multiple columns returns a :class:`GeoDataFrame` when a geometry
column is included, or a pandas :class:`~pandas.DataFrame` otherwise:

.. ipython:: python

   type(chile[["mun", "geometry"]])
   type(chile[["mun", "area_km2"]])


Selecting rows
--------------

A row of a :class:`GeoDataFrame` can contain both geometry and non-geometry
values. Selecting one row returns a pandas :class:`~pandas.Series`, while
selecting a list of rows retains a :class:`GeoDataFrame`:

.. ipython:: python

   type(chile.iloc[0])
   type(chile.iloc[[0]])

The retained :class:`GeoDataFrame` still has geographic properties and
methods:

.. ipython:: python

   chile.iloc[[0]].bounds

Selecting one item from the geometry column returns a Shapely geometry.
Selecting a list of items retains a :class:`GeoSeries`:

.. ipython:: python

   type(chile.geometry.iloc[0])
   type(chile.geometry.iloc[[0]])


Coordinate based indexing
-------------------------

GeoPandas also provides the :attr:`~GeoDataFrame.cx` indexer, which selects
geometries that intersect a bounding box. For example, start with the full
Chile dataset:

.. ipython:: python

   @savefig chile.png
   chile.plot(figsize=(8, 8));

Then select the parts whose boundaries extend south of -50 degrees latitude:

.. ipython:: python

   southern_chile = chile.cx[:, :-50]
   @savefig chile_southern.png
   southern_chile.plot(figsize=(8, 8));