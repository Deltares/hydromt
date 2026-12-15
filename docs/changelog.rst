.. _changelog:

==========
What's new
==========
All notable changes to this project will be documented in this page.

The format is based on `Keep a Changelog`_, and this project adheres to
`Semantic Versioning`_.

Unreleased
==========

New
---
- ``readers.open_vector``, ``readers.open_vector_from_table``, ``readers.open_timeseries_from_table``, ``readers.open_mfcsv``, ``readers.open_zarrs``, ``readers.open_mfdataset`` and ``readers.open_raster_from_tindex`` now accept an fsspec ``filesystem``, so any reader can read from a remote store. ``filesystem=None`` means the local filesystem and passes paths straight through to the underlying library.

Changed
-------
- The readers take an fsspec ``AbstractFileSystem`` plus plain string URIs; the driver resolves user-set ``storage_options`` once, via ``FSSpecFileSystem.get_fs(storage_options)``. ``FSSpecFileSystem.get_fsmap`` and ``FSSpecFileSystem.open_if_remote`` are removed: the readers now decide which form (path, handle, bytes or mapper) their library needs. For a local filesystem, paths and ``storage_options`` are passed straight through to the underlying library as before.
- ``PyogrioDriver`` reads through ``readers.open_vector`` instead of duplicating the pyogrio logic, and now uses the catalog ``crs`` metadata for sources without a native CRS.
- Local-only readers give a clear error for remote paths: ``readers.open_nc``, ``readers.open_geodataset`` and ``GeoDatasetVectorDriver`` now raise "does not support remote paths" instead of a "file not found".
- Reading a multi-file vector format (e.g. ESRI Shapefile) from a remote filesystem now raises a clear error explaining that the sidecar files cannot be read, instead of an opaque GDAL "not recognized as being in a supported file format".
- Credential errors raised by the storage backends (e.g. missing or expired AWS or Azure credentials) are normalized to ``PermissionError`` by all readers, alongside the existing 401/403 handling.

Fixed
-----
- Named ``index_col`` values are now preserved when selecting variables from CSV and Excel files with the pandas driver, allowing date parsing and time slicing to work (`PR #1548 <https://github.com/Deltares/hydromt/pull/1548>`_).
- ``GeoDataFrameSource.read_data`` now passes ``self.metadata.crs`` to ``_parse_geom_bbox_buffer``, and ``get_basin_geometry`` now preserves/reprojects the geometry and ``xy`` mask CRS to match ``ds.raster.crs`` so basin GeoJSON files in non-EPSG:4326 projections work properly. (#1563)
- Fractions not more than 1 in ``raster.rasterize_geometry`` output.
- Format flag for cli command ``check`` now correctly accepts strings instead of enum members.
- ``readers.open_raster`` no longer returns a DataArray backed by a closed file handle when reading from a remote filesystem. The handle stays open for as long as the DataArray lives and is closed when the DataArray - or the Dataset returned by ``readers.open_mfraster`` and ``readers.open_raster_from_tindex`` - is closed. Remote rasters are still read lazily.
- ``readers.open_mfraster`` now closes the file handles it already opened when reading a later file fails, instead of leaking them.
- ``readers.open_raster_from_tindex`` no longer silently drops tiles whose location in the tile index is an absolute path, and reads the tile index itself through the given filesystem.
- ``writers.write_nc`` with ``gdal_compliant=True`` no longer raises a ``KeyError`` for rotated grids. (#1564)
- ``read_workflow_yaml`` only makes values that look like a path (with a directory part or a file extension) absolute, so a data catalog source with the same name as a file or folder next to the workflow file is no longer read as that path.
- ``ModelRoot`` pointing to a file (e.g. a model config file) no longer raises ``NotADirectoryError`` when the root is changed with ``set`` or when the object is garbage collected. Cleanup now only removes empty directories. (#1400)
- Writing, building, or updating into an existing non-empty model root in write-only mode (``mode="w"`` or ``forceful_overwrite=False``) now raises ``IOError`` instead of silently overwriting existing model files; overwriting requires ``mode="w+"`` or ``mode="r+"`` (or ``forceful_overwrite=True``). (#1451)
- A per-variable ``nodata`` mapping in a RasterDataset catalog entry is now applied to each variable, instead of being skipped as a non-numeric nodata value.
- The workaround for the recursive ``sys.excepthook`` bug now only applies to rasterio 1.5.0, which is the only affected version.
- Upgrading a v0 data catalog renames the ``fn_data`` option of GeoDataset vector sources to ``data_path``, so the upgraded source still reads its time series file (#1558).


v1.4.1 (2026-08-06)
===================

Changed
-------
- ``resample_time`` now requires uniform time steps by default when resampling. Irregular time coordinates that were previously resampled based on their mean timestep now raise a ``ValueError`` unless ``require_uniform_spacing=False`` is passed.
- Xarray-based drivers now reject ``parallel=True`` with ``lock=False`` when the active Dask scheduler is threaded, instead of forwarding an unsafe keyword-argument combination to ``xarray.open_mfdataset``.
- Multi-file ``Dataset``, ``GeoDataset`` and ``RasterDataset`` sources with ``{year}`` or ``{month}`` URI placeholders now check that all resolved periods are present in the opened data, including when local path separators differ between platforms.

Fixed
-----
- ``SlippyTileDriver`` no longer crashes when an AWS credential provider raises while resolving (e.g. an expired SSO token); it now falls back to anonymous access, so public buckets remain reachable.
- ``readers.open_mfraster`` now uses the numeric basename as the concatenation index for files matched by a bare wildcard (e.g. ``*.tif`` matching ``1.tif`` .. ``12.tif``) instead of the file-order fallback, and sorts the matched files so the concat order and variable name no longer depend on the filesystem glob order. (#1465)
- ``preprocessing.harmonise_dims`` no longer applies 0-360 to -180-180 longitude normalisation to projected datasets (x in metres, all > 180), which silently shifted the grid by -360. Normalisation is now only applied for geographic CRS; datasets without a CRS are left unchanged with a warning. (#1476)
- ``RasterDatasetAdapter`` now respects ``handle_nodata`` when requested ``variables`` are missing from the source: ``NoDataStrategy.WARN`` and ``NoDataStrategy.IGNORE`` return ``None`` (and warn) instead of always raising ``NoDataException``. (#1407)
- A ``DataFrame`` source without an explicit driver now defaults to the ``pandas`` driver instead of incorrectly inferring ``geodataframe_table`` (which also claims ``.csv``/``.parquet``) and failing validation. (#1403)


v1.4.0 (2026-06-02)
===================

New
---
- Added earthdatahub_data predefined catalog for accessing ERA5_land, ERA5_land_hourly, ERA5_ocean (#1357, #1471).
- Added ``precision`` parameter to ``GeomsComponent.write`` to set the number of decimals used when writing (#1415).
- More informative error messages when calling ``test_equal`` on ConfigComponent (#1430).
- Added ``SlippyTileDriver`` for reading XYZ/slippy map tiles stored in ``{zoom}/{x}/{y}.png`` (#1417).
- Added ``MeshComponent.is_empty`` to check for existing data correctly. (#1437)
- Added support for Microsoft Azure data stores. (#1406)
- Optional inclusive time slicing for retrieving data from the data catalog. (#1460)

Changed
-------
- GeoTransform attribute is not written by default anymore when calling `RasterDataArray.gdal_compliant`, as this can lead to unexpected behaviour. Use `write_transform` argument to toggle this (#1454).
- ``log.initialize_logging()`` is no longer called when hydromt is imported. It is now the users responsibility to configure logging at the start of their scripts (#1399).

Fixed
-----
- Properly log unhandled errors to ``hydromt.log`` (#1399).
- ``gis.vector_utils.nearest_merge`` now correctly respects ``max_dist`` filtering and ``overwrite`` flag when merging columns (#1414).
- Normalize geometries before comparing them in ``test_equal`` for ``SpatialModelComponent``, ``GeomsComponent`` and ``VectorComponent`` (#1415).
- ``pet_debruin`` now keeps all inputs lazy-loaded instead of reading in the entire array. (#1439)
- The functions ``_strip_scheme`` and ``_strip_vsi`` in ``hydromt._utils.uris`` no longer use ``lstrip`` to remove leading characters, but now remove only the exact prefix. (#1438)
- ``Datacatalog.export_data`` no longer applies unit conversion twice. (#1459)
- ``RasterioDriver.write`` now always produces filenames that are parseable by ``readers.open_mfraster`` when provided with a pattern with no prefix e.g. ``*.tif``. (#1459)

Deprecated
----------

Removed
-------

v1.3.1 (2026-03-03)
===================

New
---
- Added ``raster.sample_geoms`` as a faster alternative to ``raster.zonal_stats`` meant for the case when ``geometry size << raster resolution``.
- Added support for Python 3.14

Changed
-------
- ``open_ncs`` returns either ``dict[Path, xr.Dataset]`` or ``dict[str, xr.Dataset]``. When the uri contains no ``{name}`` placeholder, the full paths are used as keys. If there is a placehodler the key is the value of the ``{name}`` placeholder.
-  Instead of skipping the ``global`` section by default, ``read_workflow_yaml`` now tries to convert all strings in all sections into absolute paths by default, by checking if the absolute path exists.

Fixed
-----
- ``ext_override`` option for Xarray Drivers is now properly used to filter uri's with a different extension.
- The ``data_libs`` section in workflow yaml files is now correctly converted to an absolute path using the workflo yaml's parent directory as the base.

Deprecated
----------

Removed
-------
- Support for Python 3.11


v1.3.0 (2025-12-18)
===================

ModelComponent API now contains functions for `ModelComponent.cleanup` and `ModelComponent.finish_write` that are called by the build and update functions. This stabilizes the write functionality and makes sure that netCDF files can be overwritten when the source and destination are the same. (#778)

New
---
- Added ``ExampleModel`` class and ``example_model`` entrypoint for demonstration purposes.
- Added option for delayed compute in writing netcdf files
- Added option to specify a 'fill_value' in `gis.raster_utils.full`, `full_from_transform` and `full_like`. (#1321)
- Set compression in `write_nc`
- Allow masking in `GridComponent.set`. (#1229)
- Default driver is now inferred from file extension for RasterDataset, GeoDataFrame, and GeoDataset sources. (#1267)
- `_io.readers.open_nc` and `_io.readers.open_ncs` always return an `xr.Dataset`. This Dataset is the one that needs to be closed before overwriting on disk.
- All `ModelComponent.write` calls return an optional `DeferredFileClose` that can be called after the open ``xr.Dataset`` objects are closed.
- `_io.writers.write_nc` writes to a temporary file inside of the working folder of the caller, not to a temporary directory. Changed, because hydromt cannot know how much space is required. The caller should handle their workspaces well.
- `hydromt check` accepts a `--format` flag to check either v1 or v0 data catalogs (#1265)
- `hydromt check` accepts a `--upgrade` flag to upgrade v0 datacatalogs to the new v1 format (#1265)
- `Model` can now be used as a context manager. This ensures that all open files are closed when exiting the context. (#1272)
- `RasterioDriver` now supports writing tif files. (#1332)

Changed
-------
- `hydromt.io` and its functions are now public (underscore removed). (#1271)
- Reading the hydromt workflow yaml is now done with `hydromt.io.read_workflow_yaml`. (#1271)
- Important GIS methods are now public in `hydromt.gis.gis_utils`, `hydromt.gis.raster_utils` and `hydromt.gis.vector_utils`. (#1271)
- HydroMT raster utilities such as `full`, `full_from_transform`, `full_like` and `merge` have been moved to `hydromt.gis.raster_utils`. (#1271)
- `DataCatalog.driver.preprocessing` and its functions are now public (underscore removed). (#1271)
- ``NoDataStrategy`` is now part of of ``hydromt.error`` and thus public (#1277)
- ``hydromt.typing`` and its functions are now public (underscore removed). (#1286)
- remove ``io`` submodule and move ``readers`` and ``writers`` to the root module (#1308)
- `write_nc` function no longer accepts kwargs, instead a dict `to_netcdf_kwargs` is used to pass arguments to `xarray.to_netcdf`. The function raises an error when "compute" is one of the arguments.
- Function signatures of `DataCatalog` functions `get_rasterdataset`, `get_geodataframe`, `get_geodataset`, `get_dataset` and `get_dataframe` now have: ``source_kwargs`` (passed to `DataSource.__init__`) instead of just ``kwargs``, and ``time_tuple`` was renamed to ``time_range``. (#1291)
- `DataCatalog` argument fallback_lib has been removed. Users now have to specify the name of the data catalog they want to use, even if it is artifact_data (#1069).
- `GeomsComponent.region` now returns the geometric union of all polygonal features in the component instead of a bounding box. Only geometries with area (Polygons and MultiPolygons) contribute to the union; Points, LineStrings, and MultiLineStrings are excluded and assumed to lie within the polygon-defined area. (#1334)
- When writing zarr files, by default write with ``zarr_format=2``. Can be overwritten with the ``write_kwargs`` argument.

Fixed
-----
- Actually having 'nan' values in a lazy DataArray from `gis.raster_utils.full`. (#1321)
- CLI update command was not working. (#1244)
- Allow models to not have a spatial component (allows updating if region is None). (#1244)
- CF compliant dimensions in netcdf files
- `buffer` argument in `DataCatalog.get_rasterdataset` now is an integer expressed in resolution multiplicity instead of in meters. (#1245)
- Improved logging information for build and update functions. (#1237)
- Better documentation of drivers and their options. (#1271)
- Passing options to ``geodataframe_table`` driver now works. (#1271)
- Relative path in the workflow yaml were not correctly resolved. (#1304)
- Fix pydantic for V1 catalog for nodata and fix the catalog upgrade to convert nodata and extra metadata arguments. (#1304)
- Fix pydantic for V1 catalog for attrs and fix the catalog upgrade to convert attrs arguments.
- Do not pass metadata "extent" from catalog in xarray objects to avoid issues when writing to netcdf. (#1304)
- Build and update functions call `ModelComponent.cleanup` and `ModelComponent.finish_write`. Stabilizing the write functionality and making sure that netCDF files can be overwritten when the source and destination are the same. (#778)
- `hydromt check` has been updated to validate v1 data catalogs (#1265)
- All handling of log files is now done with the context manager `hydromt._utils.log.to_file`. This means that they are always closed by the the function that opened them. (#1272)
- `DataCatalog.export_data` now correctly handles rasterdata that have been written with paths containing wildcards. (#1323)
- Standardized the behaviour of DataSources and subcomponents when it comes to handling the case where there is no data.
- Logging of warnings when unused kwargs are passed.

Deprecated
----------

Removed
-------
- opt and components CLI options for build and update. A configuration workflow file is now mandatory. (#1244)
- From the `GridComponent`, the functions `create_from_region`, `add_data_from_constant`, `add_data_from_rasterdataset`, `add_data_from_raster_reclass`, `add_data_from_geodataframe`. (#1229) Equivalent workflows are still available.
- From the `MeshComponent`, the functions `create_2d_from_region`, `add_2d_data_from_rasterdataset`, `add_2d_data_from_raster_reclass`. (#1229) Equivalent workflows are still available.
- `GridComponent`, `MeshComponent`, `GeomsComponent`, and `VectorComponent` no longer write the region on `write`. The function `SpatialModelComponent.write_region` is still available for plugin implementors.
- `stats.eva_block_maxima` and `stats.eva_peaks_over_threshold`. Use `stats.eva` instead.

v1.2.0 (2025-07-22)
===================

New
---
- Setting the chunking size via `get_rasterdataset` (#1193)

Changed
-------
- Drop support for Python 3.9 and 3.10 (#1215)

Fixed
-----
- Caching of vrt's now regenerates vrt files if new tiles are downloaded (#1193)
- Re-enables chunking based on driver options in the data-catalog (#1193)
- Warning on the mask when requesting data from data catalog (#1195)
- Warning on basin size when loading data, it mentioned setting of a region before (#1209)

Deprecated
----------

v1.1.0 (2025-04-11)
===================

New
---

Changed
-------

Fixed
-----
-  Pandas driver does not receive unnecessary metadata (#1141)
- Transform total bounds of region to 4326 before guessing UTM crs in `grid_from_region` (#1154)
- `create_rotated_grid_from_geom` now returns grids with dimensions (y,x) instead if (x,y). (#1153)
- `ConfigComponent` now actually reads from provided default template files if no data is present (#1171)

Deprecated
----------
- Removed ``to_slippy_tiles`` and ``to_xyz_tiles`` methods from the raster module (#1110). We recommend to use the package `cht_tiling <https://github.com/Deltares-research/cht_tiling>`_ instead. Although writing tiles is no longer available, HydroMT is still able to read .vrt-files.

v1.0.1 (2025-03-21)
===================

New
---
- Add support for python 3.12 and 3.13 (#540)
- Support all versions of pyarrow (#1105)

Changed
-------
- Rasterio have as been limited to ``<1.4.0`` (#1097)

Fixed
-----
- Fixed incorrect arguments causing crashes in ``geom_component._region_data()`` (#1091)
- Fixed binder integration dockerfile (#1098)
- Examples are back in the documentation. (#796, #1088)

Deprecated
----------

V1
==

Added
-----
- Added Driver class for customizable io
- Added entrypoints for Driver Plugins as "hydromt.drivers"
- Added entrypoints for ModelComponent Plugins as "hydromt.components"
- Added entrypoints for PredefinedCatalog Plugins as "hydromt.catalogs"
- Added `URIResolver` class for customizable metadata discovery
- Added DataSource class to represent and validate DataCatalog entries.
- Data catalogs can now list multiple roots depending on the system used (linux, windows etc). where the first existing root will be used. (#786)
- A Github action now checks whether the migration guide is updated (#829)
- Added a `ConfigComponent` to write configurations for kernels/simulations. (#863)
- Added a `GeomsComponent` to manage geo-spatial geometry data of a model. (#867)
- Added a `DatasetsComponent` to manage multidimensional data of a model. (#894)
- Added a `GeoDatasetDriver` to read vector data from tabular formats. (#912)
- Added a `GeoDatasetSource` to handle vector data from tabular formats. (#912)
- Added `RasterTindexResolver` to handle URIs in raster tindex files. (#928)

Changed
-------
- The data catalog format has been refactored to better represent the individual v1 components. (#912)
- The `root` meta key of data catalogs yaml files has become `roots` (#786)
- The model region is no longer a subset of the `geoms` but rather it's own component class. See the migration guide for more info (#810)
- The model class has been moved to a component architecture. See the migration guide for more info (#845)
- Changed the `GeoDatasetAdapter` to transform vector data from tabular formats. (#912)
- Updated deltares_data data catalog to incorporate the newest data catalog features (#667)
- Changed the logging in HydroMT to canonical logging using logging hierarchy (#1006)
- Rename variables away from the conventions `fn` and `time_tuple` (#1017)
- Implemented reading using `zoom` instead of the ambiguous `zoom_level` (#875)

Removed
-------
- support for `**artifact_keys` when initializing the DataCatalog has been removed. (#786)
- support for dictionary like features on the DataCatalog have been removed. (#790)
- Support for using `.ini` and `.toml` files for configuration has been removed. (#791)
- `staticmaps` and `staticgeoms` attributes on the `Model` object have been removed. (#845)
- Code referring to the unimplemented Network Model type has been removed (#871)
- Removed `_API`, `.api` property, `test_api` and other `Model` level conventions as they are now handled by the components. (#894)
- support for using aliases in the DataCatalog has been removed. (#987)
- support for `storage_options` in the DataCatalog and adapters has been removed. (#987)
- The function `hydromt.gis.flw.guagemap` has been removed in favour of `hydromt.gis.flw.guage_map`. (#987)
- The function `hydromt.gis.flw.basinmap` has been removed in favour of `hydromt.gis.flw.basin_map`. (#987)
- Support for using the `within` predicate in the function `get_basin_geometry` has been removed. (#987)

v1.0.0 (2024-09-26)
===================

New
---
- New `PredefinedCatalog` class to handle predefined catalog version based on pooch registry files. (#849)
- Further automate release mechanism. (#1019)


Changed
-------

Fixed
-----
- Bugfix related to use of pyet in Penman-Monteith PET calculation. (#918)

Deprecated
----------

v0.10.1 (2025-02-26)
====================

Fixed
-----

- Fix dependencies v0.10 (#1112)
- fix resolve path (#1114)
- fix attr issue on get_data with variable filter (#1117)

v0.10.0 (2024-06-14)
====================

New
---
- New `PredefinedCatalog` class to handle predefined catalog version based on pooch registry files. (#849)


Changed
-------
- Development environment is now set up via pixi instead of mamba / conda. See the documentation for more information on how to install.
- Use the native data CRS when determining zoom levels over the data catalog crs. (#851)
- Improved `flw.d8_from_dem` method with different options to use river vector data to aid the flow direction derivation. (#305)
- DataCatalog.predefined_catalogs retrieves predefined_catalogs specified in predefined_catalogs.py. There is no need for setting the predefined_catalogs anymore. (#844)


Fixed
-----
- Bug in `raster.transform` with lazy coordinates. (#801)
- Bug in `workflows.mesh.mesh2d_from_rasterdataset` with multi-dimensional coordinates. (#843)
- Bug in `MeshModel.get_mesh` after xugrid update to 0.9.0. (#848)
- Bug in `raster.clip_bbox` when bbox doesn't overlap with raster. (#860)
- Allow for string format in zoom_level path, e.g. `{zoom_level:02d}` (#851)
- Fixed incorrect renaming of single variable raster datasets (#883)
- Provide better error message for 0D geometry arrays in GeoDataset (#885)
- Fixed index error when the number of peaks varies between stations in get_hydrographs method (#933)

Deprecated
----------
- The `DataCatalog.from_archive` method is deprecated. Use `DataCatalog.from_yml` with the root pointing to the archive instead. (#849)

v0.9.4 (2024-02-26)
===================
This release fixes a performance regression when reading geometry masks, relaxed warnings for empty raster datasets and updated the documentation of the new hydromt commands.

Fixed
-----
- Added back geometry mask when reading vector files with `fiona` as engine/ driver. (#777)
- Relaxed empty data checking on `RasterDatasetAdapter`. (#782)
- Add documentation for `hydromt check` and `hydromt export` commands. (#767)

v0.9.3 (2024-02-08)
===================
This release fixes several bugs. Most notably the `NoDataStrategy` is available in much more data reading methods so plugins can use it more directly. Additionally there are some bug fixes relating to reading shapefiles and reading COGs.

Added
-----
- Test script for testing predefined catalogs locally. (#735)
- Option to write a data catalog to a csv file (#425)

Changed
-------
- Datacatalog preserves variant specific meta data (#521)
- Updated DataCatalogValidator to deal with provider and driver_kwargs (#521)

Fixed
-----
- Reading Vector formats that consist of more than one file via geopandas. (#691)
- Handle NoDataStrategy consistently when reading data in adapters (#738)
- add option to ignore empty data sets when exporting data (#743)
- Fix bug in `raster._check_dimensions` for datasets with multiple variables with varying dimension size (#761)
- Fix bug when reading COGs at requested zoom level (#758)


v0.9.2 (2024-01-09)
===================
This release adds additional bug fixes for the meridian offset functionality, and improvements to the new CLI commands.

Added
-----
- Export CLI now also accepts time tuples (#660)
- New stats.skills VE and RSR (#666)
- Check CLI command can now validate bbox and geom regions (#664)


Changed
-------
- Export CLI now uses '-s' for source, '-t' for time and '-i' for config. (#660)


Fixed
-----
- Double reading of model components when in appending mode. (#695)
- Removed deprecated entrypoints library. (#676)
- Bug in `raster.set_crs` if input_crs is of type CRS. (#659)
- Export CLI now actually parses provided geoms. (#660)
- Bug in stats.skills for computation of pbias and MSE / RMSE. (#666)
- `Model.write_geoms` ow has an option to write GeoJSON coordinates in WGS84 if specified (#510)
- Fix bug with lazy spatial_ref coordinate (#682)
- Bug in gis_utils.meridian_offset. (#692)


v0.9.1 (2023-11-16)
===================
This release contains several bugfixes to 0.9.0 as well two new CLI methods and support for STAC.

Added
-----
- Support for exporting data catalogs to STAC catalog formats. (#617)
- Support for reading data catalogs from STAC catalog formats. (#625)
- Pixi is now available as an additional task runner. (#634)
- Support exporting data from catalogs from the CLI. (#627)
- Support for validating data catalogs from the CLI. (#632)
- Support for validating model configurations from the CLI. (#643)


Changed
-------
- `DataAdapter._slice_data` and `DataCatalog.get_<data type>` now have a `handle_nodata` argument.

Fixed
-----
- Bug in zoom level detection in `RasterDatasetAdapter` for Tifs without overviews and paths with placeholders. (#642)
- Bug in gis_utils.meridian_offset for grids with rounding errors. (#649)

v0.9.0 (2023-10-19)
===================
This release contains several new features, here we highlight a few:
- Support in the DataCatalog for data sources from different providers or versions with better support for cloud and http data.
- Developers documentation to start your own plugin and accompanying template.
- Support multigrids in meshmodel (with example) and improved implementation VectorModel (was LumpedModel)
- Support for reading overviews (zoom levels) of Cloud Optimized GeoTIFFs (COGs).

Added
-----

Documentation
^^^^^^^^^^^^^
- docs now include a dropdown for selecting older versions of the docs. (PR #457)
- docs include a new example for MeshModel. (PR #595)
- Added documentation for how to start your own plugin (PR #446)

Data
^^^^
- Support for loading the same data source but from different providers (e.g., local & aws) and versions  (PR #438)
- Add support for reading and writing tabular data in ``parquet`` format. (PR #445)
- Add support for reading model configs in ``TOML`` format. (PR #444)
- add ``open_mfcsv`` function in ``io`` module for combining multiple CSV files into one dataset. (PR #486)
- Adapters can now clip data that is passed through a python object the same way as through the data catalog. (PR #481)
- Relevant data adapters now have functionality for reporting and detecting the spatial and temporal extent they cover (PR #503)
- Data catalogs have a ``hydromt_version`` meta key that is used to determine compatibility between the catalog and the installed hydromt version. (PR #506)
- Allow the root of a data catalog to point to an archive, this will be extracted to the ~/.hydromt_data folder. (PR #512)
- Support for reading overviews from (Cloud Optimized) GeoTIFFs using the zoom_level argument of ``DataCatalog.get_rasterdataset``. (PR #514)
- Support for http and other *filesystems* in path of data source (PR #515).

Model
^^^^^
- new ``force-overwrite`` option in ``hydromt update`` CLI to force overwriting updated netcdf files. (PR #460)
- Model objects now have a _MODEL_VERSION attribute that plugins can use for compatibility purposes (PR # 495)
- ``set_forcing`` can now add pandas.DataFrame object to forcing. (PR #534)

Raster
^^^^^^
- Model class now has methods for getting, setting, reading and writing arbitrary tabular data. (PR #502)
- Support for writing overviews to (Cloud Optimized) GeoTIFFs in the ``raster.to_raster`` method. (PR #514)
- New raster method ``to_slippy_tiles``: tiling of a raster dataset according to the slippy tile structure for e.g., webviewers (PR #440).

Changed
-------

Model
^^^^^
- Updated ``MeshModel`` and related methods to support multigrids instead of one single 2D grid. (PR #412)
- Renamed ``LumpedModel.response_units`` to ``VectorModel.vector`` and updated the base set, read, write methods. (#531)
- possibility to ``load`` the data in the model read\_ functions for netcdf files (default for read_grid in r+ mode). (PR #460)
- Internal model components (e.g. `Models._maps`, `GridModel._grid``) are now initialized with None and should not be accessed directly,
  call the corresponding model property  (e.g. `Model.maps`, `GridModel.grid`) instead. (PR #473)
- ``setup_mesh2d_from_rasterdataset`` and ``setup_mesh2d_from_raster_reclass`` now use xugrid Regridder methods. (PR #535)
- Use the Model.data_catalog to read the model region if defined by a geom or grid. (PR #479)

Vector
^^^^^^
- ``vector.GeoDataset.from_gdf`` can use the gdf columns as data_vars instead of external xarray. (PR #412)
- ``io.open_vector`` now can use `pyogrio` if reading from a non-tabular dataset (PR #583)

Fixed
-----
- when a model component (eg maps, forcing, grid) is updated using the set\_ methods, it will first be read to avoid losing data. (PR #460)
- open_geodataset with driver vector also works for other geometry type than points. (PR #509)
- overwrite model in update mode. (PR #534)
- fix stats.extremes methods for (dask) 3D arrays. (PR #505)
- raster gives better error on incompatible nodata (PR #544)

Deprecated
----------
- the dependencies ``pcraster`` and ``pygeos`` are no longer used and were removed. (PR #467)


v0.8.0 (2023-07-18)
===================
This release contains several new features, including extreme value analysis, new generic methods for the ``GridModel`` class, setting variable attributes like units through the data catalog, and the ability to detect compatibility issues between Datacatalog and HydroMT versions. It also includes a minor breaking change since now geometry masks are only set if the `mask` in `raster.clip_geom` is set to `True` to improve memory usage.


Added
-----
- Support for unit attributes for all data types in the DataCatalog. PR #334
- Data catalog can now handle specification of HydroMT version
- New generic methods for ``GridModel``: ``setup_grid``, ``setup_grid_from_constant``, ``setup_grid_from_rasterdataset``, ``setup_grid_from_raster_reclass``, ``setup_grid_from_geodataframe``. PR #333
- New ``grid`` workflow methods to support the setup methods in ``GridModel``: ``grid_from_constant``, ``grid_from_rasterdataset``, ``grid_from_raster_reclass``, ``grid_from_geodataframe``. PR #333
- New raster method ``rasterize_geometry``.
- New extreme valua analysis and design event (creation hydrographs) methods in stats submodule.
  Note that these methods are experimental and may be moved elsewhere / change in signature. PR #85

Changed
-------
- Arguments to drivers in data catalog files and the `DataCatalog.get_` methods should now explicitly be called driver_kwargs instead of kwargs. PR #334
- New geom_type argument in `RasterDataArray.vector_grid` to specify the geometry type {'polygon', 'line', 'points'} of the vector grid. PR #351
- Added extrapolate option to `raster.interpolate_na` method. PR #348
- Name of methods ``setup_maps_from_raster`` and ``setup_mesh_from_raster`` to ``setup_maps_from_rasterdataset`` and ``setup_mesh_from_rasterdataset``. PR #333
- Add rename argument to ``setup_*_from_rasterdataset``, ``setup_*_from_raster_reclass`` to maps and mesh for consistency with grid. PR #333
- Introduced different merge options in `GeoDataset.from_gdf` and `GeoDataFrame.from_gdf`. PR #441
- ``DataCatalog.get_rasterdataset`` always uses bbox to clip raster data. PR #434
- ``raster.clip_geom`` only set a geometry mask if the mask argument is true to avoid memory issues. PR #434
- ``raster.clip_mask`` interface and behavior changed to be consistent with ``raster.clip_geom``. PR #318

Fixed
-----
- Order of renaming variables in ``DataCatalog.get_rasterdataset`` for x,y dimensions. PR #324
- fix bug in ``get_basin_geometry`` for region kind 'subbasin' if no stream or outlet option is specified.
- fix use of Path objects in ``DataCatalog.from_dict``. PR #429
- ``raster.reproject_like`` first clips the data to the target extent before reprojecting. PR #434


v0.7.1 (14 April 2023)
======================

This release contains several small updates of the code.
Most prominently is the support for yml configuration files.

Added
-----
- Support for in-memory data like objects instead of source name or path in DataCatalog().get* methods. PR #313
- Support for yaml configuration files. The support for ini files will be deprecated in the future. PR #292
- Option to export individual variables from a data source and append to an existing data catalog in DataCatalog.export_data. PR #302


v0.7.0 (22 February 2023)
=========================

This release contains several major updates of the code. These following updates might require small changes to your code:

- Most noticeable is the change in the ``hydromt build`` CLI, where made the region argument optional and deprecated the resolution option. Furthermore, the user has to force existing folders to be overwritten when building new models.
- We also did a major overhaul of the ``GeoDataset`` and the associated ``.vector`` assessor to support any type of vector geometries (before only points).

More new features, including support for rotated grids, new cloud data catalogs and (caching of) tiled raster datasets and more details are listed below.


Changed
-------
- Removed resolution ('-r', '--res') from the hydromt build cli, made region (now '-r') an optional argument. PR #278
- If the model root already contains files when setting root, this will cause an error unless force overwrite (mode='w+' or --fo/--force-overwrite from command line). PR #278
- Revamped the GeoDataset (vector.py) to now work with geometry objects and wkt strings besides xy coordinates. PR #276
- GeoDataset can write to .nc that is compliant with ogr. PR #208
- Support for rotated grids in RasterDataset/Array, with new rotation and origin properties. PR #272
- Removed pygeos as an optional dependency, hydromt now relies entirely on shapely 2.0 PR #258
- Changed shapely to require version '2.0.0' or later. PR #228
- strict and consistent read/write mode policy PR #238
- do not automatically read hydromt_data.yml file in model root. PR #238
- RasterDataset zarr driver: possibility to read from several zarr stores. The datasets are then merged and ``preprocess`` can
  be applied similar to netcdf driver. PR #249

Added
-----
- New methods to compute PET in workflows.forcing.pet using Penman Monteith FAO-56 based on the `pyet` module. Available arguments are now method = ['debruin', 'makkink', 'penman-monteith_rh_simple', 'penman-monteith_tdew'] PR #266
- New get_region method in cli/api.py that returns a geojson representation of the parsed region. PR #209
- write raster (DataArray) to tiles in xyz structure with the RasterDataArray.to_xyz_tiles method. PR #262
- add zoom_level to DataCatalog.get_rasterdataset method. PR #262
- new write_vrt function in gis_utils to write '.vrt' using GDAL. PR #262
- new predefined catalog for cmip6 data stored on Google Cloud Storage ``cmip6_data``. Requires dependency gcsfs. PR #250
- new predefined catalog for public data stored on Amazon Web Services ``aws_data``. Requires dependency s3fs. PR #250
- new DataCatalog preprocess function ``harmonise_dims`` for manipulation and harmonization of array dimensions. PR #250
- experimental: support for remote data with a new yml data source ``filesystem`` attribute. Supported filesystems are [local, gcs, s3].
  Profile information can be passed in the data catalog ``kwargs`` under **storage_options**. PR #250
- experimental: new caching option for tiled rasterdatasets ('--cache' from command line). PR #286

Fixed
-----
- bug related to opening named raster files. PR #262
- All CRS objects are from pyproj library (instead of rasterio.crs submodule). PR #230
- fix reading lists and none with config. PR #246
- fix `DataCatalog.to_yml` and `DataCatalog.export()` with relative path and add meta section. PR #238

Deprecated
----------
- `x_dim`, `y_dim`, and `total_bounds` attributes of GeoDataset/GeoDataArray are renamed to `x_name`, `y_name` and `bounds`. PR #276
- Move pygeos to optional dependencies in favor of shapely 2.0. PR #228
- Resolution option in hydromt build cli. PR #278

Documentation
-------------
- Added **Working with GeoDatasets** python notebook. PR #276
- added **working_with_models** example notebook. PR #229
- added **export_data** example notebook. PR #222
- added **reading_point_data** example notebook. PR #216
- added **working_with_flow_directions** example notebook. PR #231
- added **prep_data_catalog** example notebook. PR #232
- added **reading_tabular_data** example notebook. PR #216


v0.6.0 (24 October 2022)
========================

In this release, we updated the ``Model API``  by renaming staticgeoms to geoms, adding a new maps object and removing abstract methods.
We also added new general subclasses to Model: ``GridModel``, ``LumpedModel``, ``MeshModel``, ``NetworkModel``.
These new subclasses have their own objects (e.g. grid for GridModel representing regular grids which replaces the old staticmaps object).
More details in the list below:

Added
-----
- ModelCatalog to discover generic and plugin model classes. `PR #202 <https://github.com/Deltares/hydromt/pull/202>`_
- Support for 2-dimensional tabular data through the new DataFrameAdapter. `PR #153 <https://github.com/Deltares/hydromt/pull/153>`_
- API calls to get info about model components and dataset for the dashboard. `PR #118 <https://github.com/Deltares/hydromt/pull/118>`_
- New submodel classes in hydromt: ``GridModel``, ``LumpedModel``, ``MeshModel``, ``NetworkModel``
- Added entrypoints for lumped_model, mesh_model, grid_model
- New mixin classes created for model specific object: ``GridMixin`` for self.grid, ``LumpedMixin`` for self.response_units, ``MeshMixin`` for self.mesh,
  ``MapsMixin`` for self.maps
- New high-level object: self.maps for storing regular rasters data (which can have resolution and / or projection).
- Maps generic setup methods: ``MapsMixin.setup_maps_from_raster`` and ``MapsMixin.setup_maps_from_rastermapping``
- Mesh generic setup methods: ``MeshModel.setup_mesh``, ``MeshMixin.setup_maps_from_raster`` and ``MeshMixin.setup_maps_from_rastermapping``

Changed
-------
- self.staticgeoms object and methods renamed to self.geoms
- self.staticmaps object and methods renamed to self.grid and moved into GridModel and GridMixin

Fixed
-----
- Bug in backward compatibility of staticgeoms (not read automatically). `Issue #190 <https://github.com/Deltares/hydromt/issues/190>`_
- Direct import of xarray.core.resample. `Issue #189 <https://github.com/Deltares/hydromt/issues/189>`_
- Bug in dim0 attribute of raster, removed instead of set to None if no dim0 `Issue #210 <https://github.com/Deltares/hydromt/issues/210>`_

Deprecated
----------
- self.staticgeoms and self.staticmaps are deprecated.

v0.5.0 (4 August 2022)
======================

Added
-----
- New raster method for adding gdal_compliant() attributes to xarray object.
- Function ``to_datetimeindex`` in available preprocess functions for xr.open_dataset in the data adapter.
- Function ``remove_duplicates`` in available preprocess functions for xr.open_dataset in the data adapter.
- New ``DataCatalog.from_predefined_catalogs`` and ``DataCatalog.from_archive`` to support predefined data catalogs and archive
  in a generic way through the data/predefined_catalogs.yml file.
- Optional formatting for year and month variables in path of data sources.

Changed
-------
- split data_adapter.py into a  data_catalog and data_adapter submodule with py scripts per adapter
- Add rioxarray dependency to read raster data
- In build or update methods, the setup_config component is not forced to run first anymore but according to order of the components in the ini config (opt dict).
- In DataCatalog.get_RasterDataset & DataCatalog.get_GeoDataset methods, variables can now also be a str as well as a list of strings.
- In DataCatalog.get_RasterDataset & DataCatalog.get_GeoDataset methods, automatic renaming of single variable datasets based on the variables argument will be deprecated
- Interpolate missing values based on D4 neighbors of missing value cells only. This largely improves the performance without losing accuracy.
  Changes have been observed when `nearest` method is used but this should not impact quality of the interpolation.
- New source_names argument to DataCatalog.to_yml

Fixed
-----
- Fixed DataAdapter.resolve_paths with unknown keys #121
- Fixed the WGS84 datum in the gis_utils.utm_crs method.
- In merge.merge the grid is now aligned with input dataset with the largest overlap if no dst_bounds & dst_res are given.
- Fixed the predicate not being passed in get_geodataframe method.
- Removed deprecated xr.ufuncs calls.

Deprecated
----------
- Automatic renaming of single var dataset if variables is provided in get_rasterdataset. Data catalog should be used instead.
- ``DataCatalog.from_artifacts``. Use ``DataCatalog.from_predefined_catalogs`` instead.

v0.4.5 (16 February 2022)
=========================

Added
-----
- New skill scores: KGE 2012, KGE non-parametric (2018), KGE non-parametric flood (2018).
- new rasterio inverse distance weighting method ("rio_idw") in raster.interpolate_na
- Add option to add placeholders in yml file to explode a single yml entry to multiple yml entries (useful for e.g. climate datasets).
- general Model.setup_region method

Changed
-------
- stats.py is now in stats/skills.py in order to include more and different type of new statistics later.
- improved flw.reproject_hydrography_like and flw.dem_adjust methods
- file handlers of loggers are replaced in Model.set_root
- log.setuplog replaces old handlers if these exist to avoid duplicates.
- setup_basemaps method no longer required for build method
- improved interbasin regions in workflows.get_basin_geometry
- drop non-serializable entries from yml file when writing data catalog to avoid it getting corrupt
- data catalog yml entries get priority over local files or folders with the same name in the data_adapter.get_* methods
  multi-file rasterdatasets are only supported through the data catalog yml file

Fixed
-----
- fix incorrect nodata values at valid cells from scipy.griddata method in raster.interpolate_na

Deprecated
----------
- workflows.basemaps methods (hydrography and topography) moved to hydromt_wflow

v0.4.4 (19 November 2021)
=========================

Added
-----
- flw.d8_from_dem to derive a flow direction raster from a DEM
- flw.reproject_hydrography_like to reproject flow direction raster data
- flw.floodplain_elevation method which returns floodplain classification and hydrologically adjusted elevation
- raster.flipud method to flip data along y-axis
- raster.area_grid to get the raster cell areas [m2]
- raster.density_grid to convert the values to [unit/m2]
- gis_utils.spread2d method (wrapping its pyflwdir equivalent) to spread values on a raster
- gis_utils.nearest and gis_utils.nearest_merge methods to merge GeoDataFrame based on proximity
- river_width to estimate a segment average river width based on a river mask raster
- river_depth to get segment average river depth estimates based bankfull discharge (requires pyflwdir v0.5.2)

Changed
-------
- bumped hydromt-artifacts version to v0.0.6
- In model API build and update functions, if any write* are called in the ini file (opt),
  the final self.write() call is skipped. This enables passing custom arguments to the write*
  functions without double writing files or customizing the order in which write* functions
  are called. If any write* function is called we assume the user manages the writing and
  a the global write method is skipped.
- default GTiff lwz compression with DataCatalog.export_data method
- rename DataAdapter.export_data to DataAdapter.to_file to avoid confusion with DataCatalog.export_data method
- allow "alias" with attributes in DataCatalog yml files / dictionaries

Fixed
-----
- DataCatalog.to_yml Path objects written as normal strings
- Bugfix in basin_mask.get_basin_geometry when using bbox or geom arguments
- Bugfix DataAdapter.__init__ setting None value in meta data
- Bugfix DataAdapter.resolve_paths with argument in root

Deprecated
----------
- flw.gaugemap is replaced by flw.gauge_map for a more consistent interface of flw.*map methods
- flw.basin_shape is redundant

v0.4.3 (3 October 2021)
=======================

Added
-----
- log hydromt_data.yml with write_data_catalog (needs to be implemented in various plugins)
- add alias option in data catalog yml files
- use mamba for github actions

Changed
-------
- generalize DataCatalog artifact kwargs to allow for multiple yml files from artifacts
- keep geom attributes with <Dataset/DataArray>.vector.to_gdf method

Fixed
-----
- Fix bug in io.open_vector and io.open_vector_from_table with WindowsPath fn
- Fix data_libs usage from [global] section of config in cli/main.py
- Bugfix sampling for rasters with 'mask' coordinate
- Bugfix logical operator in merge method

Deprecated
----------
- data_adapter.parse_data_sources method deprecated



v0.4.2 (28 July 2021)
=====================
Noticeable changes include new import of model plugins and improvements of reading methods for tile index and geodataset.

Added
-----

- Small patch for geoms/bbox regions when upscaling flow dir.
- Mask option in merge.merge method for improved open_raster_from_tindex.

Changed
-------

- New import of model plugins. Before plugins were only loaded when import MODELS or xxxModel from hydromt.models and not when importing hydromt as before.
- Dropped dask version pins
- read-only check in write_config; dropped write_results
- results objects of Model API can also contain xarray.Dataset. To split a Dataset into DataArrays use the split_dataset option of set_results.

Deprecated
----------

- Importing model plugins via "hydromt import xxxModel" or "import hydromt.xxxModel" will be deprecated. Instead use "from hydromt.models import xxxModel"
  or "from hydromt_xxx import xxxModel".

Fixed
-----

- Fix error when deriving basin mask for subbasin with multiple xy.
- Fix passing timeseries and crs for get_geodataset with vector driver

v0.4.1 (18 May 2021)
====================
Noticeable changes are a new CLI region option based on ``grid``.

Added
-----

- New REGION option of the **build** CLI methods for model region based on a ``grid``.
- Keep track of the hydroMT plugin versions in the logging and ``==models`` CLI flag.
- deltares_data and artifact_data options in DataCatalog class and Model API

Changed
-------

- Changed the **data-artifacts** version to **v0.0.4**. This includes renaming from hydrom_merit to merit_hydro.
- moved binder to separate folder with postBuild script
- Bump Black version (formatting).

Fixed
-----

- Multiple ``==opt`` arguments from CLI are now taken into account (instead of only the first).
- Bugfix for crs without an EPSG code.
- Bugfix for Path type path in DataCatalog
- Bugfix missing rasterio in gis_utils.write_map() method
- Bugfix handling of fn_ts in DataCatalog.get_geodataset() method

Documentation
-------------

- Now **latest** and **stable** versions.
- Added **read_raster_data** notebooks to the examples.

v0.4.0 (23 April 2021)
======================
This is the first stable release of hydroMT. Noticeable changes are the addition of the ``deltares-data`` flag, improvements with basin masking functionalities, and the creation of examples notebooks available
in the documentation and in Binder.

Added
-----

- Support the use of data stored at `Deltares`_ by introducing the ``==deltares-data`` flag to the CLI and according property to the ``DataCatalog`` and ``Model API``.
- Added ``outlet_map`` and ``stream_map`` functions in flw.py.
- Added ``mask`` function to raster.py for ``RasterDataArray`` and ``RasterDataset`` class.
- Binder environment to run examples notebooks.

Changed
-------

- Bump pyflwdir version and dependencies to dask, gdal, numba and netcdf.
- Basin mask functions have been moved from **models/region.py** to **workflows/basin_mask.py**.
- In ``flwdir_from_da`` (flw.py), the **mask** argument can now be a xr.DataArray and not just a boolean. The default behavior has been changed from True to None. This impacts previous use of the function.
- In ``get_basin_geometry`` (workflows/basin_mask.py), basins geometry data are passed via **basin_index** argument instead of **gdf_bas**. GeoDataFrameAdapter are supported as well as geopandas.GeoDataFrame.

Deprecated
----------

- The ``build-base`` CLI flag is deprecated since the ini file is now fully in control of each model compoenents to run.

Fixed
-----

- CLI method ``clip``.
- Basin delineation using basin ID (basid).
- Fixed the ``set_config`` and ``get_config`` methods of the model API in order to always try first to read available config file before editing.

Documentation
-------------

- Documentation moved to GitHub Pages.
- Notebooks examples are added in the documentation.
- Added **delineate_basin** notebooks to the examples.
- Workflows documented in the API docs.
- Update installation instructions.

Tests
-----

- Added unit tests for **workflows/basin_mask.py**.

v0.3.9 (16 April 2021)
======================
Initial open source pre-release of hydroMT.


.. _Keep a Changelog: https://keepachangelog.com/en/1.0.0/
.. _Semantic Versioning: https://semver.org/spec/v2.0.0.html
.. _Deltares: https://www.deltares.nl/en/
