# -*- coding: utf-8 -*-
"""Tests for the hydromt.model module of HydroMT."""

import logging
import shutil
from copy import deepcopy
from os import makedirs
from os.path import isfile, join
from pathlib import Path
from typing import List, cast
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pytest_mock import MockerFixture
from shapely import box

from hydromt.data_catalog import DataCatalog
from hydromt.model import Model
from hydromt.model.components.base import ModelComponent
from hydromt.model.components.config import ConfigComponent
from hydromt.model.components.geoms import GeomsComponent
from hydromt.model.components.grid import GridComponent
from hydromt.model.components.mesh import MeshComponent
from hydromt.model.components.spatial import SpatialModelComponent
from hydromt.model.components.spatialdatasets import SpatialDatasetsComponent
from hydromt.model.components.tables import TablesComponent
from hydromt.model.components.vector import VectorComponent
from hydromt.model.processes.grid import (
    create_grid_from_region,
    grid_from_constant,
    grid_from_geodataframe,
    grid_from_raster_reclass,
    grid_from_rasterdataset,
)
from hydromt.model.processes.mesh import (
    create_mesh2d_from_region,
    mesh2d_from_raster_reclass,
    mesh2d_from_rasterdataset,
)


@pytest.fixture(scope="module")
def vito_2015(tmp_path_factory, dc_param_path: Path):
    mesh_model = Model(
        root=str(tmp_path_factory.mktemp("mesh_model_vito")),
        data_libs=["artifact_data", dc_param_path],
        components={"mesh": {"type": "MeshComponent"}},
        region_component="mesh",
    )
    da = mesh_model.data_catalog.get_rasterdataset(
        single_var_as_array=False,
        data_like="vito_2015",
    )
    return da


def _patch_plugin_components(
    mocker: MockerFixture, *component_classes: type
) -> List[Mock]:
    """Set up PLUGINS with mocked classes.

    Returns a list of mocked instances of the classes.
    These will be the components of the model.
    """
    type_mocks = {}
    for c in component_classes:
        class_type_mock = mocker.Mock(return_value=mocker.Mock(spec_set=c))
        type_mocks[c.__name__] = class_type_mock
    mocker.patch("hydromt.model.model.PLUGINS", component_plugins=type_mocks)
    return [type_mocks[c.__name__].return_value for c in component_classes]


def test_from_dict_simple():
    d = {
        "modeltype": "model",
        "global": {
            "components": {
                "grid": {"type": "GridComponent"},
                "config": {"type": "ConfigComponent"},
            },
            "region_component": "grid",
        },
    }

    model = Model.from_dict(d)
    grid_comp = model.components["grid"]
    assert isinstance(grid_comp, GridComponent)
    config_comp = model.components["config"]
    assert isinstance(config_comp, ConfigComponent)
    assert model._region_component_name == "grid"


def test_from_dict_multiple_spatials():
    d = {
        "modeltype": "model",
        "global": {
            "components": {
                "grid1": {"type": "GridComponent"},
                "grid2": {"type": "GridComponent"},
                "forcing": {
                    "type": "SpatialDatasetsComponent",
                    "region_component": "grid1",
                },
            },
            "region_component": "grid2",
        },
    }

    model = Model.from_dict(d)
    grid_comp = model.components["grid1"]
    assert isinstance(grid_comp, GridComponent)
    forcing_component = model.components["forcing"]
    assert isinstance(forcing_component, SpatialDatasetsComponent)
    assert forcing_component._region_component == "grid1"
    assert model._region_component_name == "grid2"


def test_write_data_catalog_no_used(tmp_path: Path):
    model = Model(root=tmp_path / "model", data_libs=["artifact_data"])
    data_lib_path = model.root.path / "hydromt_data.yml"
    model.write_data_catalog()
    assert not data_lib_path.is_file()


def test_write_data_catalog_single_source(tmp_path: Path):
    model = Model(root=tmp_path / "model", data_libs=["artifact_data"])
    data_lib_path = model.root.path / "hydromt_data.yml"
    sources = list(model.data_catalog.sources.keys())
    model.data_catalog.get_source(sources[0])._mark_as_used()
    model.write_data_catalog()
    assert list(DataCatalog(data_lib_path).sources.keys()) == sources[:1]


def test_write_data_catalog_append(tmp_path: Path):
    model = Model(root=tmp_path / "model", data_libs=["artifact_data"])
    data_lib_path = model.root.path / "hydromt_data.yml"
    sources = list(model.data_catalog.sources.keys())
    model1 = Model(root=str(model.root.path), data_libs=["artifact_data"], mode="r+")
    model1.data_catalog.get_source(sources[1])._mark_as_used()
    model1.write_data_catalog(append=False)
    assert list(DataCatalog(data_lib_path).sources.keys()) == [sources[1]]
    model1.data_catalog.get_source(sources[0])._mark_as_used()
    model1.write_data_catalog(append=True)
    assert list(DataCatalog(data_lib_path).sources.keys()) == sources[:2]


def test_write_data_catalog_csv(tmp_path: Path):
    model = Model(root=tmp_path / "model", data_libs=["artifact_data"])
    sources = list(model.data_catalog.sources.keys())
    model.write_data_catalog(used_only=False, save_csv=True)
    data_path = model.root.path / "hydromt_data.csv"
    assert data_path.is_file()
    data_catalog_df = pd.read_csv(data_path)
    assert len(data_catalog_df) == len(sources)
    assert data_catalog_df.iloc[0, 0] == sources[0]
    assert data_catalog_df.iloc[-1, 0] == sources[-1]


def test_model_mode_errors_reading_in_write_only(grid_model, tmp_path: Path):
    # write model
    grid_model.root.set(tmp_path, mode="w")
    grid_model.write()
    with pytest.raises(IOError, match="Model opened in write-only mode"):
        grid_model.read()


def test_model_mode_errors_writing_in_read_only(grid_model):
    # read model
    grid_model.root.mode = "r"
    with pytest.raises(IOError, match="Model opened in read-only mode"):
        grid_model.write()


@pytest.mark.integration
def test_grid_model_append(demda, df, tmp_path: Path):
    demda.name = "dem"
    with Model(mode="w", root=tmp_path) as model:
        config_component = ConfigComponent(model)
        config_component.set("test.data", "dem")
        model.add_component("config", config_component)

        grid_component = GridComponent(model)
        grid_component.set(demda, name="dem")
        model.add_component("grid", grid_component)

        maps_component = SpatialDatasetsComponent(model, region_component="grid")
        maps_component.set(demda, name="maps")
        model.add_component("maps", maps_component)

        forcing_component = SpatialDatasetsComponent(model, region_component="grid")
        forcing_component.set(demda, name="forcing")
        model.add_component("forcing", forcing_component)

        tables_component = TablesComponent(model)
        tables_component.set(df, name="df")
        model.add_component("tables", tables_component)

        model.write()

    with Model(mode="w", root=tmp_path) as model2:
        # append to model and check if previous data is still there
        demda.name = "dem"

        config_component = ConfigComponent(model2)
        config_component.set("test.data", "dem")
        model2.add_component("config", config_component)

        grid_component = GridComponent(model2)
        grid_component.set(demda, name="dem")
        model2.add_component("grid", grid_component)

        maps_component = SpatialDatasetsComponent(model2, region_component="grid")
        maps_component.set(demda, name="maps")
        model2.add_component("maps", maps_component)

        forcing_component = SpatialDatasetsComponent(model2, region_component="grid")
        forcing_component.set(demda, name="forcing")
        model2.add_component("forcing", forcing_component)

        tables_component = TablesComponent(model2)
        tables_component.set(df, name="df")
        model2.add_component("tables", tables_component)

        model2.config.set("test1.data", "dem")
        assert model2.config.get_value("test.data") == "dem"

        model2.grid.set(demda, name="dem1")
        assert "dem" in model2.grid.data

        model2.maps.set(demda, name="dem1")
        assert "maps" in model2.maps.data

        model2.forcing.set(demda, name="dem1")
        assert "forcing" in model2.forcing.data

        model2.forcing.set(df, name="df1", split_dataset=False)
        assert "df1" in model2.forcing.data
        assert isinstance(model2.forcing.data["df1"], xr.Dataset)

        model2.tables.set(df, name="df1")
        assert "df" in model2.tables.data


@pytest.mark.integration
def test_model_build_update(tmp_path: Path, demda, obsda):
    bbox = [12.00, 45.00, 12.25, 45.25]
    root_orig = tmp_path / "model"

    with Model(
        root=root_orig,
        mode="w",
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
    ) as model:
        geoms_component = GeomsComponent(model)
        model.add_component("geoms", geoms_component)

        ds = create_grid_from_region(
            region={"bbox": bbox}, data_catalog=model.data_catalog, res=0.01
        )
        model.grid.set(data=ds)

        ds = grid_from_constant(
            grid_like=model.grid.data, constant=0.01, name="c1", nodata=-99.0
        )
        model.grid.set(data=ds)
        model.write()

    assert (root_orig / "grid").exists(), root_orig.iterdir()

    # read and update model
    with Model(
        root=root_orig,
        mode="r",
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
    ) as model_update:
        geoms_component = GeomsComponent(model_update)
        model_update.add_component("geoms", geoms_component)

        root_update = tmp_path / "model_update"
        model_update.update(model_out=root_update, steps=[])  # write only

    assert (root_update / "grid").exists(), root_update.iterdir()

    # delete to validate all files were closed correctly
    shutil.rmtree(root_orig)
    shutil.rmtree(root_update)


@pytest.mark.integration
def test_model_build_update_with_data(
    tmp_path: Path, demda, obsda, monkeypatch, caplog
):
    def assert_all_datasets_exist(data_dict, base_filename: str, root: Path):
        for name in data_dict:
            path = (root / base_filename).with_name(f"{name}.nc")
            assert path.exists(), f"Expected file not found: {path}"

    caplog.set_level(logging.DEBUG)
    # users will not have a use for `set` in their yaml file because there is
    # nothing they will have access to then that they cat set it to
    # so we want to keep `SpatialDatasetsComponent.set` a non-hydromt-step
    # but for testing it's much easier, so we'll enable it
    # for the duration of this test with monkeypatch
    monkeypatch.setattr(
        SpatialDatasetsComponent.set, "__ishydromtstep__", True, raising=False
    )
    # Build model with some data
    bbox = [12.00, 45.00, 12.25, 45.25]
    component_specs = {
        "grid": {"type": "GridComponent"},
        "maps": {
            "type": "SpatialDatasetsComponent",
            "region_component": "grid",
            "filename": "maps/{name}.nc",
        },
        "forcing": {
            "type": "SpatialDatasetsComponent",
            "region_component": "grid",
            "filename": "forcing/*.nc",
        },
        "forcing2": {
            "type": "SpatialDatasetsComponent",
            "region_component": "grid",
            "filename": "forcing2/{name}.nc",
        },
        "geoms": {"type": "GeomsComponent"},
    }
    model = Model(
        root=tmp_path,
        components=deepcopy(component_specs),
        region_component="grid",
        mode="w+",
    )

    ds = create_grid_from_region(
        region={"bbox": bbox}, res=0.01, crs=4326, data_catalog=model.data_catalog
    )
    model.grid.set(data=ds)

    model.build(
        steps=[
            {"maps.set": {"data": demda, "name": "elevtn"}},
            {"forcing.set": {"data": obsda, "name": "precip"}},
        ],
    )
    # Check that variables are present + files were created
    assert "elevtn" in model.maps.data
    assert "precip" in model.forcing.data
    assert (model.root.path / model.grid._filename).exists()

    assert_all_datasets_exist(model.maps.data, model.maps._filename, model.root.path)
    assert_all_datasets_exist(
        model.forcing.data, model.forcing._filename, model.root.path
    )

    # Now update the model
    model = Model(
        root=tmp_path,
        components=deepcopy(component_specs),
        region_component="grid",
        mode="r+",
    )
    model.update(
        steps=[
            {"maps.set": {"data": demda, "name": "elevtn2"}},
            {"forcing.set": {"data": obsda, "name": "temp"}},
            {"forcing2.set": {"data": obsda * 0.2, "name": "precip"}},
        ]
    )

    # Check that old and new variables are present + files were created
    assert {"elevtn", "elevtn2"} <= set(model.maps.data)
    assert {"precip", "temp"} <= set(model.forcing.data)
    assert "precip" in model.forcing2.data
    assert "maps.set.name=elevtn2" in caplog.messages
    assert (model.root.path / model.grid._filename).exists()

    assert_all_datasets_exist(model.maps.data, model.maps._filename, model.root.path)
    assert_all_datasets_exist(
        model.forcing.data, model.forcing._filename, model.root.path
    )
    assert_all_datasets_exist(
        model.forcing2.data, model.forcing2._filename, model.root.path
    )


def test_setup_region_geom(grid_model, bbox):
    # geom
    ds = create_grid_from_region(
        region={"geom": bbox}, res=0.001, data_catalog=grid_model.data_catalog
    )
    grid_model.grid.set(data=ds)

    gpd.testing.assert_geodataframe_equal(
        bbox, grid_model.region, check_less_precise=True, normalize=True
    )


def test_setup_region_geom_catalog(grid_model, bbox, tmp_path: Path):
    # geom via data catalog
    region_path = tmp_path / "region.gpkg"
    bbox.to_file(region_path, driver="GPKG")
    grid_model.data_catalog.from_dict(
        {
            "region": {
                "uri": str(region_path),
                "data_type": "GeoDataFrame",
                "driver": "pyogrio",
            }
        }
    )
    ds = create_grid_from_region(
        region={"geom": "region"}, res=0.001, data_catalog=grid_model.data_catalog
    )
    grid_model.grid.set(data=ds)

    gpd.testing.assert_geodataframe_equal(
        bbox, grid_model.region, check_less_precise=True, normalize=True
    )


def test_setup_region_grid(grid_model, demda, tmp_path: Path):
    # grid
    grid_path = tmp_path / "grid.tif"
    demda.raster.to_raster(grid_path)
    ds = create_grid_from_region(
        region={"grid": str(grid_path)}, data_catalog=grid_model.data_catalog
    )
    grid_model.grid.set(data=ds)

    assert np.all(demda.raster.bounds == grid_model.region.total_bounds)


@pytest.mark.skip(reason="needs fix with hydrography_path?")
def test_setup_region_basin(model):
    # basin
    ds = create_grid_from_region(
        region={"basin": [12.2, 45.833333333333329]}, data_catalog=model.data_catalog
    )
    model.region.set(data=ds)
    assert np.all(model.region["value"] == 210000039)  # basin id


@pytest.mark.integration
def test_maps_setup(dc_param_path: Path):
    mod = Model(
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
        mode="w",
    )
    bbox = [11.80, 46.10, 12.10, 46.50]  # Piava river

    ds = create_grid_from_region(
        region={"bbox": bbox}, res=0.1, data_catalog=mod.data_catalog
    )
    mod.grid.set(data=ds)

    config_component = ConfigComponent(mod)
    config_component.set("header.setting", "value")
    mod.add_component("config", config_component)

    maps_component = SpatialDatasetsComponent(mod, region_component="grid")
    mod.add_component("maps", maps_component)

    mod.maps.add_raster_data_from_rasterdataset(
        raster_filename="merit_hydro",
        name="hydrography",
        variables=["elevtn", "flwdir"],
        split_dataset=False,
    )
    mod.maps.add_raster_data_from_rasterdataset(
        raster_filename="vito_2015", fill_method="nearest"
    )
    mod.maps.add_raster_data_from_raster_reclass(
        raster_filename="vito_2015",
        reclass_table_filename="vito_mapping",
        reclass_variables=["roughness_manning"],
        split_dataset=True,
    )

    assert len(mod.maps.data) == 3
    assert "roughness_manning" in mod.maps.data
    assert len(mod.maps.data["hydrography"].data_vars) == 2


@pytest.mark.integration
def test_gridmodel(demda, tmp_path: Path, dc_param_path: Path):
    grid_model = Model(
        root=tmp_path,
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
        mode="w",
    )
    bbox = [12.00, 45.00, 12.25, 45.25]
    nodata_value = -99.0
    ds1 = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        crs=4326,
        data_catalog=grid_model.data_catalog,
        nodata=nodata_value,
        dtype=np.float32,
    )
    grid_model.grid.set(data=ds1)

    ds2 = grid_from_constant(
        grid_like=grid_model.grid.data,
        constant=0.01,
        name="c1",
        nodata=nodata_value,
        dtype=np.float32,
    )
    grid_model.grid.set(data=ds2)

    # grid specific attributes
    assert np.all(grid_model.grid.res == grid_model.grid.data.raster.res)
    assert np.all(grid_model.grid.bounds == grid_model.grid.data.raster.bounds)
    assert np.all(grid_model.grid.transform == grid_model.grid.data.raster.transform)

    # write model
    grid_model.write()

    # read models
    model1 = Model(
        root=tmp_path,
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
        mode="r",
    )
    model1.read()
    model2 = Model(
        root=tmp_path,
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
        mode="r",
    )
    model2.read()

    # check if equal
    equal, errors = model2.test_equal(model1)
    assert equal, errors

    # try update
    update_root = tmp_path / "update"
    model1.root.set(update_root, mode="w")
    model1.grid.set(demda, name="testdata")
    model1.grid.write()
    assert "testdata" in model1.grid.data


def test_setup_grid_from_wrong_kind(grid_model):
    with pytest.raises(ValueError, match="Region for grid must be of kind"):
        create_grid_from_region(
            region={"vector_model": "test_model"}, data_catalog=grid_model.data_catalog
        )


def test_setup_grid_from_bbox_aligned(grid_model):
    bbox = [12.00, 45.00, 12.25, 45.25]
    with pytest.raises(
        ValueError, match="res argument required for kind 'bbox', 'geom'"
    ):
        create_grid_from_region(
            region={"bbox": bbox}, data_catalog=grid_model.data_catalog
        )

    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    ds = grid_from_constant(
        grid_model.grid.data,
        constant=0.01,
        name="c1",
        nodata=-99.0,
    )
    grid_model.grid.set(data=ds)

    assert "mask" not in grid_model.grid.data
    assert grid_model.crs.to_epsg() == 4326
    assert grid_model.grid.data.raster.dims == ("y", "x")
    assert grid_model.grid.data.raster.shape == (5, 5)
    assert np.all(np.round(grid_model.grid.data.raster.bounds, 2) == bbox)


def test_setup_grid_from_wrong_kind_no_mask(grid_model, dc_param_path: Path):
    bbox = [12.00, 45.00, 12.25, 45.25]
    grid_model_tmp = Model(
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
    )
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        crs=4326,
    )
    grid_model_tmp.grid.set(data=ds)

    ds = grid_from_constant(
        grid_like=grid_model_tmp.grid.data,
        constant=0.01,
        name="c1",
        nodata=-99.0,
    )
    grid_model_tmp.grid.set(data=ds)

    region = grid_model_tmp.region
    grid = grid_model_tmp.grid.data
    ds = create_grid_from_region(
        region={"geom": region},
        res=0.05,
        add_mask=False,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    ds = grid_from_constant(
        grid_like=grid_model.grid.data,
        constant=0.01,
        name="c1",
        nodata=-99.0,
    )
    grid_model.grid.set(data=ds)

    gpd.testing.assert_geodataframe_equal(region, grid_model.region)
    xr.testing.assert_allclose(grid, grid_model.grid.data)


@pytest.mark.skip("utm is not a valid crs?")
def test_setup_grid_from_geodataframe(grid_model, dc_param_path: Path):
    bbox = [12.00, 45.00, 12.25, 45.25]
    grid_model_tmp = Model(
        data_libs=["artifact_data", dc_param_path],
        components={"grid": {"type": "GridComponent"}},
        region_component="grid",
    )
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        crs=4326,
        data_catalog=grid_model_tmp.data_catalog,
    )
    grid_model_tmp.grid.set(data=ds)
    ds = grid_from_constant(
        grid_like=grid_model_tmp.grid.data,
        constant=0.01,
        name="c1",
        nodata=-99.0,
    )
    grid_model_tmp.grid.set(data=ds)

    region = grid_model_tmp.region
    ds = create_grid_from_region(
        region={"geom": region},
        res=10000,
        crs="utm",
        add_mask=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    assert "mask" in grid_model.grid.data
    assert grid_model.crs.to_epsg() == 32633
    assert grid_model.grid.data.raster.res == (10000, -10000)


def test_setup_grid_from_bbox_rotated(grid_model):
    ds = create_grid_from_region(
        region={"bbox": [12.65, 45.50, 12.85, 45.60]},
        res=0.05,
        crs=4326,
        rotated=True,
        add_mask=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)
    assert "xc" in grid_model.grid.data.coords
    assert grid_model.grid.data.raster.y_dim == "y"
    assert np.isclose(grid_model.grid.data.raster.res[0], 0.05)


def test_setup_grid_from_grid(grid_model, demda):
    # grid
    grid_path = str(grid_model.root.path / "grid.tif")
    demda.raster.to_raster(grid_path)
    ds = create_grid_from_region(
        region={"grid": grid_path},
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)
    assert np.all(demda.raster.bounds == grid_model.region.bounds)


def test_grid_model_subbasin(grid_model):
    ds = create_grid_from_region(
        {"subbasin": [12.319, 46.320], "uparea": 50},
        res=0.008333,
        hydrography_path="merit_hydro",
        basin_index_path="merit_hydro_index",
        add_mask=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    assert not np.all(grid_model.grid.data["mask"].values is True)
    assert grid_model.grid.data.raster.shape == (50, 93)


def test_grid_model_constant(grid_model):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    ds = grid_from_constant(
        grid_like=grid_model.grid.data,
        constant=0.01,
        name="c1",
        nodata=-99.0,
    )
    grid_model.grid.set(data=ds)
    assert "c1" in grid_model.grid.data


def test_grid_model_constant_dtype(grid_model):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    ds = grid_from_constant(
        grid_like=grid_model.grid.data,
        constant=2,
        name="c2",
        dtype=np.int8,
        nodata=-1,
    )
    grid_model.grid.set(data=ds)

    assert np.unique(grid_model.grid.data["c2"]).size == 1
    assert np.isin([2], np.unique(grid_model.grid.data["c2"])).all()
    assert "c2" in grid_model.grid.data


def test_grid_model_raster_dataset_merit_hydro(grid_model):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        data_catalog=grid_model.data_catalog,
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
    )
    grid_model.grid.set(data=ds)

    ds = grid_model.data_catalog.get_rasterdataset(
        data_like="merit_hydro",
        variables=["elevtn", "basins"],
    )
    grid = grid_from_rasterdataset(
        grid_like=grid_model.grid.data,
        ds=ds,
        variables=["elevtn", "basins"],
        reproject_method=["average", "mode"],
        mask_name="mask",
    )
    grid_model.grid.set(data=grid)
    assert "basins" in grid_model.grid.data


def test_grid_model_raster_dataset_vito(grid_model, vito_2015):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        data_catalog=grid_model.data_catalog,
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
    )
    grid_model.grid.set(data=ds)

    ds = vito_2015["vito"]
    grid = grid_from_rasterdataset(
        grid_like=grid_model.grid.data,
        ds=ds,
        variables=["vito"],
        fill_method="nearest",
        reproject_method="mode",
        rename={"vito": "landuse"},
    )
    grid_model.grid.set(data=grid)
    assert "landuse" in grid_model.grid.data


def test_grid_model_raster_reclass(grid_model, test_data_dir, vito_2015):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    da = vito_2015.to_dataarray()
    df_vars = grid_model.data_catalog.get_dataframe(
        test_data_dir / "vito_mapping.csv",
        variables=["roughness_manning"],
    )

    grid = grid_from_raster_reclass(
        grid_like=grid_model.grid.data,
        da=da,
        fill_method="nearest",
        reclass_table=df_vars,
        reclass_variables=["roughness_manning"],
        reproject_method=["average"],
    )
    grid_model.grid.set(data=grid)

    assert np.isnan(grid_model.grid.data["roughness_manning"].raster.nodata)
    assert "roughness_manning" in grid_model.grid.data


def test_grid_model_geodataframe_value(grid_model):
    bbox = [12.00, 45.00, 12.25, 45.25]
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    gdf = grid_model.data_catalog.get_geodataframe(
        data_like="hydro_lakes",
        variables=["waterbody_id", "Depth_avg"],
    )

    ds = grid_from_geodataframe(
        grid_like=grid_model.grid.data,
        gdf=gdf,
        variables=["waterbody_id", "Depth_avg"],
        nodata=[-1, -999.0],
        rasterize_method="value",
        rename={"waterbody_id": "lake_id", "Depth_avg": "lake_depth"},
    )
    grid_model.grid.set(data=ds)

    assert grid_model.grid.data["lake_depth"].raster.nodata == -999.0
    assert "lake_depth" in grid_model.grid.data


def test_grid_model_geodataframe_fraction(grid_model):
    bbox = [12.00, 45.25, 12.25, 45.50]
    ds = create_grid_from_region(
        region={"bbox": bbox},
        res=0.05,
        add_mask=False,
        align=True,
        data_catalog=grid_model.data_catalog,
    )
    grid_model.grid.set(data=ds)

    gdf = grid_model.data_catalog.get_geodataframe(
        data_like="hydro_lakes",
        variables=["waterbody_id", "Depth_avg"],
    )
    ds = grid_from_geodataframe(
        grid_model.grid.data,
        gdf=gdf,
        rasterize_method="fraction",
        rename="water_frac",
    )
    grid_model.grid.set(data=ds)

    assert "water_frac" in grid_model.grid.data


def test_vectormodel(vector_model, tmp_path: Path, mocker: MockerFixture, geodf):
    # write model
    vector_model.root.set(tmp_path, mode="w")
    vector_model.write()
    # read model
    region_component = mocker.create_autospec(SpatialModelComponent, instance=True)
    region_component.test_equal.return_value = (True, {})
    type(region_component).region = mocker.PropertyMock(return_value=geodf)
    type(region_component)._region_data = mocker.PropertyMock(return_value=geodf)

    model1 = Model(
        root=tmp_path,
        mode="r",
        region_component="area",
        components={
            "area": region_component,
            "vector": {"type": VectorComponent.__name__, "region_component": "area"},
            "config": {"type": ConfigComponent.__name__},
        },
    )
    model1.read()
    equal, errors = vector_model.test_equal(model1)
    assert equal, errors


def test_vectormodel_vector(
    vector_model_no_defaults, tmp_path: Path, geoda, session_rng: np.random.Generator
):
    # test set vector
    testds = vector_model_no_defaults.vector.data.copy()
    vector_component = cast(VectorComponent, vector_model_no_defaults.vector)
    # np.ndarray
    with pytest.raises(ValueError, match="Unable to set"):
        vector_component.set(testds["zs"].values)
    with pytest.raises(
        ValueError, match="set_vector with np.ndarray is only supported if data is 1D"
    ):
        vector_component.set(testds["zs"].values, name="precip")
    # xr.DataArray
    vector_component.set(testds["zs"], name="precip")
    # geodataframe
    gdf = testds.vector.geometry.to_frame("geometry")
    gdf["param1"] = session_rng.random(gdf.shape[0])
    gdf["param2"] = session_rng.random(gdf.shape[0])
    vector_component.set(gdf)
    assert "precip" in vector_model_no_defaults.vector.data
    assert "param1" in vector_model_no_defaults.vector.data
    # geometry and update grid
    crs = geoda.vector.crs
    geoda_test = geoda.vector.update_geometry(
        geoda.vector.geometry.to_crs(3857).buffer(0.1).to_crs(crs)
    )
    with pytest.raises(ValueError, match="Geometry of data and vector do not match"):
        vector_component.set(geoda_test)
    param3 = (
        vector_component.data["param1"].sel(index=slice(0, 3)).drop_vars("geometry")
    )
    with pytest.raises(ValueError, match="Index coordinate of data variable"):
        vector_component.set(param3, name="param3")
    vector_component.set(geoda, overwrite_geom=True, name="zs")
    assert "param1" not in vector_component.data
    assert "zs" in vector_component.data

    # test write vector
    vector_component.set(gdf)
    vector_model_no_defaults.root.set(tmp_path, mode="w")
    # netcdf+geojson --> tested in test_vectormodel
    # netcdf only
    vector_component.write(filename="vector/vector_full.nc", geometry_filename=None)
    # geojson only
    # automatic split
    vector_component.write(
        filename=None, geometry_filename="vector/vector_split.geojson"
    )
    assert isfile(join(vector_model_no_defaults.root.path, "vector", "vector_split.nc"))
    assert not isfile(
        join(vector_model_no_defaults.root.path, "vector", "vector_all.nc")
    )
    # geojson 1D data only
    vector_component._data = vector_component._data.drop_vars("zs").drop_vars("time")
    vector_component.write(
        filename=None, geometry_filename="vector/vector_all2.geojson"
    )
    assert not isfile(
        join(vector_model_no_defaults.root.path, "vector", "vector_all2.nc")
    )

    # test read vector
    vector_model1 = Model(root=tmp_path, mode="r")
    vector_model1.add_component("vector", VectorComponent(vector_model1))
    # netcdf only
    vector_model1.vector.read(filename="vector/vector_full.nc", geometry_filename=None)
    vector0 = vector_model1.vector.data
    assert len(vector0["zs"].dims) == 2
    vector_model1.vector._data = None
    # geojson only
    # automatic split
    vector_model1.vector.read(
        filename="vector/vector_split.nc",
        geometry_filename="vector/vector_split.geojson",
    )
    vector1 = vector_model1.vector.data
    assert len(vector1["zs"].dims) == 2
    vector_model1.vector._data = None
    # geojson 1D data only
    vector_model1.vector.read(
        filename=None, geometry_filename="vector/vector_all2.geojson"
    )
    vector3 = vector_model1.vector.data
    assert "zs" not in vector3


def test_empty_mesh_model(mesh_model):
    mesh_model.write()
    # read model
    mesh_model2 = Model(
        data_libs=["artifact_data"],
        components={"mesh": {"type": "MeshComponent"}},
        region_component="mesh",
        mode="r",
    )
    mesh_model2.read()
    # check if equal
    equal, errors = mesh_model.test_equal(mesh_model2)
    assert equal, errors


def test_setup_mesh_from_wrong_kind(mesh_model):
    with pytest.raises(
        ValueError, match="Unsupported region kind 'basin' found in grid creation."
    ):
        create_mesh2d_from_region(
            region={"basin": [12.5, 45.5]},
            res=0.05,
            data_catalog=mesh_model.data_catalog,
        )


def test_setup_mesh_from_bbox(mesh_model):
    bbox = [12.05, 45.30, 12.85, 45.65]
    with pytest.raises(ValueError, match="res argument required for kind bbox"):
        create_mesh2d_from_region(
            region={"bbox": bbox}, data_catalog=mesh_model.data_catalog
        )

    mesh = create_mesh2d_from_region(
        region={"bbox": bbox},
        res=0.05,
        crs=4326,
    )
    mesh_model.mesh.set(data=mesh)

    assert mesh_model.mesh.data.ugrid.crs["mesh2d"].to_epsg() == 4326
    assert np.all(np.round(mesh_model.mesh.data.ugrid.total_bounds, 3) == bbox)


def test_setup_mesh_from_geom(tmp_path: Path, dc_param_path: Path):
    bbox = [12.00, 45.00, 12.25, 45.25]
    dummy_mesh_model = Model(
        root=tmp_path,
        data_libs=["artifact_data", dc_param_path],
        components={"mesh": {"type": "MeshComponent"}},
        region_component="mesh",
    )
    region = gpd.GeoDataFrame(
        {"geometry": [box(*bbox)]},
        crs="EPSG:4326",
    )
    mesh = create_mesh2d_from_region(
        region={"geom": region},
        res=10_000,
        crs="utm",
        data_catalog=dummy_mesh_model.data_catalog,
    )
    dummy_mesh_model.mesh.set(data=mesh)

    assert dummy_mesh_model.mesh.region.crs.to_epsg() == 32633
    # round to resolution: 10_000 m
    assert np.all(
        np.round(dummy_mesh_model.mesh.region.total_bounds, -4)
        == np.round(region.to_crs(epsg=32633).total_bounds, -4)
    )


def test_setup_mesh_from_mesh(mesh_model, griduda):
    mesh_path = str(mesh_model.root.path / "mesh" / "mesh.nc")
    makedirs(mesh_model.root.path / "mesh", exist_ok=True)
    gridda = griduda.ugrid.to_dataset()
    gridda = gridda.rio.write_crs(griduda.ugrid.grid.crs)
    gridda.to_netcdf(mesh_path)

    mesh = create_mesh2d_from_region(
        region={"mesh": mesh_path},
        data_catalog=mesh_model.data_catalog,
    )
    mesh_model.mesh.set(data=mesh)

    assert np.all(griduda.ugrid.total_bounds == mesh_model.mesh.data.ugrid.total_bounds)
    assert mesh_model.mesh.data.ugrid.grid.n_node == 169


def test_setup_mesh_from_mesh_with_bounds(mesh_model, griduda):
    mesh_path = str(mesh_model.root.path / "mesh" / "mesh.nc")
    makedirs(mesh_model.root.path / "mesh", exist_ok=True)
    gridda = griduda.ugrid.to_dataset()
    gridda = gridda.rio.write_crs(griduda.ugrid.grid.crs)
    gridda.to_netcdf(mesh_path)

    bounds = [12.095, 46.495, 12.10, 46.50]
    mesh = create_mesh2d_from_region(
        {"mesh": mesh_path, "bounds": bounds},
    )
    mesh_model.mesh.set(data=mesh)

    assert mesh_model.mesh.data.ugrid.grid.n_node == 49
    assert np.all(np.round(mesh_model.mesh.data.ugrid.total_bounds, 3) == bounds)


@pytest.mark.skip("needs oracle")
def test_mesh_model_setup_grid(mesh_model, world):
    region = {"geom": world[world.name == "Italy"]}
    mesh = create_mesh2d_from_region(
        region=region,
        res=10000,
        crs=3857,
        data_catalog=mesh_model.data_catalog,
    )
    mesh_model.mesh.set(data=mesh)

    assert mesh_model.mesh.data.equals(region["geom"])


def test_mesh_model_setup_from_raster_dataset_and_reclass(
    mesh_model, griduda, vito_2015, test_data_dir
):
    # Part 1: from raster dataset
    mesh = create_mesh2d_from_region(
        region={"mesh": griduda},
        data_catalog=mesh_model.data_catalog,
    )
    mesh_model.mesh.set(data=mesh, overwrite_grid=True)
    ds = vito_2015["vito"]
    mesh = mesh2d_from_rasterdataset(
        mesh2d=mesh_model.mesh.data,
        ds=ds,
        resampling_method="mode",
    )
    mesh_model.mesh.set(data=mesh, overwrite_grid=True)
    assert "vito" in mesh_model.mesh.data.data_vars

    # Part 2: reclass
    da = vito_2015.to_dataarray(name="vito")
    df_vars = mesh_model.data_catalog.get_dataframe(
        test_data_dir / "vito_mapping.csv",
    )
    df_vars = df_vars.set_index("vito")
    df_vars.index = df_vars.index.astype(da.dtype)
    mesh = mesh2d_from_raster_reclass(
        mesh2d=mesh_model.mesh.data,
        da=da,
        df_vars=df_vars,
        reclass_variables=["landuse", "roughness_manning"],
        resampling_method=["mode", "centroid"],
    )
    mesh_model.mesh.set(data=mesh, overwrite_grid=True)
    ds_mesh2d = mesh_model.mesh.get_mesh("mesh2d", include_data=True)

    assert "vito" in ds_mesh2d
    assert "roughness_manning" in mesh_model.mesh.data.data_vars
    assert np.all(
        mesh_model.mesh.data["landuse"].values == mesh_model.mesh.data["vito"].values
    )


def test_initialize_with_region_component(mocker: MockerFixture):
    (region,) = _patch_plugin_components(mocker, SpatialModelComponent)
    m = Model(components={"region": {"type": SpatialModelComponent.__name__}})
    assert m.region is region.region


def test_initialize_model_with_grid_component():
    m = Model(components={"grid": {"type": GridComponent.__name__}})
    assert isinstance(m.grid, GridComponent)


def test_write_multiple_components(mocker: MockerFixture, tmp_path: Path):
    m = Model(
        root=tmp_path,
    )
    foo = mocker.Mock(spec_set=ModelComponent)
    bar = mocker.Mock(spec_set=ModelComponent)
    m.add_component("foo", foo)
    m.add_component("bar", bar)
    m.write()
    bar.write.assert_called_once()
    foo.write.assert_called_once()


def test_getattr_component(mocker: MockerFixture):
    foo = mocker.Mock(spec_set=ModelComponent)
    m = Model()
    m.add_component("foo", foo)
    assert m.foo is foo


def test_add_component_wrong_name(mocker: MockerFixture):
    m = Model()
    foo = mocker.Mock(spec_set=ModelComponent)
    with pytest.raises(
        ValueError, match="Component name foo foo is not a valid identifier."
    ):
        m.add_component("foo foo", foo)


def test_get_component_non_existent():
    m = Model()
    with pytest.raises(KeyError):
        m.get_component("foo")


def test_read_calls_components(mocker: MockerFixture):
    m = Model(mode="r")
    foo = mocker.Mock(spec_set=ModelComponent)
    m.add_component("foo", foo)
    m.read()
    foo.read.assert_called_once()


def test_build_two_components_writes_one(mocker: MockerFixture, tmp_path: Path):
    foo = mocker.Mock(spec_set=ModelComponent)
    foo.write.__ishydromtstep__ = True
    bar = mocker.Mock(spec_set=ModelComponent)
    m = Model(root=tmp_path)
    m.add_component("foo", foo)
    m.add_component("bar", bar)
    assert m.foo is foo

    # Specify to only write foo
    m.build(steps=[{"foo.write": {}}])

    bar.write.assert_not_called()  # Only foo will be written, so no total write
    foo.write.assert_called_once()  # foo was written, because it was specified in steps


def test_build_write_disabled_does_not_write(mocker: MockerFixture, tmp_path: Path):
    foo = mocker.Mock(spec_set=ModelComponent)
    m = Model(root=tmp_path)
    m.add_component("foo", foo)

    m.build(steps=[], write=False)

    foo.write.assert_not_called()


def test_build_non_existing_step(tmp_path: Path):
    m = Model(root=tmp_path)

    with pytest.raises(KeyError):
        m.build(steps=[{"foo": {}}])


def test_add_component_duplicate_throws(mocker: MockerFixture):
    m = Model()
    foo = mocker.Mock(spec_set=ModelComponent)
    m.add_component("foo", foo)
    foo2 = mocker.Mock(spec_set=ModelComponent)

    with pytest.raises(ValueError, match="Component foo already exists in the model."):
        m.add_component("foo", foo2)


def test_update_empty_model_with_region_none_throws(
    tmp_path: Path, mocker: MockerFixture
):
    (foo,) = _patch_plugin_components(mocker, SpatialModelComponent)
    foo.region = None
    m = Model(
        root=tmp_path, components={"foo": {"type": SpatialModelComponent.__name__}}
    )
    with pytest.raises(
        ValueError, match="Model region not found, setup model using `build` first."
    ):
        m.update()


def test_update_in_read_mode_without_out_folder_throws(tmp_path: Path):
    m = Model(root=tmp_path, mode="r")
    with pytest.raises(
        ValueError,
        match='"model_out" directory required when updating in "read-only" mode.',
    ):
        m.update(model_out=None)


def test_update_in_read_mode_with_out_folder_sets_to_write_mode(
    tmp_path: Path, mocker: MockerFixture
):
    (region,) = _patch_plugin_components(mocker, SpatialModelComponent)
    m = Model(
        root=tmp_path,
        mode="r",
        components={"region": {"type": SpatialModelComponent.__name__}},
    )
    assert region.region is m.region

    m.update(model_out=tmp_path / "out")

    assert m.root.is_writing_mode()
    assert not m.root.is_override_mode()
    region.read.assert_called_once()
    region.write.assert_called_once()


def test_write_mode_prevents_overwriting_existing_model(tmp_path: Path):
    class CustomPluginComponent(ModelComponent):
        def __init__(self, model: Model, content: str):
            super().__init__(model)
            self._content = content

        def read(self) -> None:
            pass

        def write(self) -> None:
            self.root._assert_write_mode()
            (self.root.path / "custom.mdu").write_text(self._content, encoding="utf-8")

    root = tmp_path / "existing_model"
    mesh_ds = create_mesh2d_from_region(
        region={"bbox": [0.0, 0.0, 1.0, 1.0]}, res=0.5, crs=4326
    )

    def make_model(val: str, num: int, src_idx: int) -> tuple[Model, str]:
        m = Model(root=root, data_libs=["artifact_data"], mode="w")
        for name, comp in (
            ("config", ConfigComponent(m)),
            ("geoms", GeomsComponent(m)),
            ("tables", TablesComponent(m)),
            ("mesh", MeshComponent(m)),
            ("custom", CustomPluginComponent(m, val)),
        ):
            m.add_component(name, comp)
        m.config.set("section.key", val)
        gdf = gpd.GeoDataFrame(
            {"id": [num]}, geometry=[box(num, num, num + 1, num + 1)], crs=4326
        )
        m.geoms.set(gdf, name="g1")
        m.tables.set(pd.DataFrame({"a": [num]}), name="t1")
        m.mesh.set(mesh_ds, grid_name="mesh2d")
        src = list(m.data_catalog.sources.keys())[src_idx]
        m.data_catalog.get_source(src)._mark_as_used()
        return m, src

    m1, _ = make_model("initial", 1, 0)
    m1.write()
    m1.write_data_catalog()
    watched = [
        root / f
        for f in (
            "config.yaml",
            "geoms/g1.geojson",
            "tables/t1.csv",
            "custom.mdu",
            "hydromt_data.yml",
        )
    ]
    originals = {p: p.read_text(encoding="utf-8") for p in watched}

    m2, second_source = make_model("updated", 9, 1)
    for fn in (
        m2.write,
        lambda: m2.build(steps=[]),
        m2.config.write,
        m2.geoms.write,
        m2.tables.write,
        m2.mesh.write,
        m2.custom.write,
        m2.write_data_catalog,
    ):
        with pytest.raises(IOError, match="already exists and is not empty"):
            fn()
    assert not (root / "hydromt.log").exists()
    assert {p: p.read_text(encoding="utf-8") for p in watched} == originals

    m2.root.mode = "w+"
    m2.write()
    m2.write_data_catalog()
    assert "updated" in (root / "config.yaml").read_text(encoding="utf-8")
    assert "9" in (root / "tables/t1.csv").read_text(encoding="utf-8")
    assert (root / "custom.mdu").read_text(encoding="utf-8") == "updated"
    assert list(DataCatalog(root / "hydromt_data.yml").sources) == [second_source]


def test_update_prevents_overwriting_existing_model_out_without_fo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def init_cfg_model(path: Path, val: str, log_text: str) -> None:
        m = Model(root=path, mode="w")
        m.add_component("config", ConfigComponent(m))
        m.config.set("section.key", val)
        m.write()
        (path / "hydromt.log").write_text(log_text, encoding="utf-8")

    root_in, root_out = tmp_path / "model_in", tmp_path / "model_out"
    init_cfg_model(root_in, "from_in", "in-log\n")
    init_cfg_model(root_out, "existing_out", "existing-log\n")
    out_log, out_cfg = root_out / "hydromt.log", root_out / "config.yaml"
    step = [{"config.update": {"data": {"ran": True}}}]

    m_upd = Model(root=root_in, mode="r")
    m_upd.add_component("config", ConfigComponent(m_upd))
    for write_flag in (True, False):
        with pytest.raises(IOError, match="already exists and is not empty"):
            m_upd.update(model_out=root_out, steps=step, write=write_flag)
        assert m_upd.root.path == root_in
        assert m_upd.root.is_reading_mode()
        assert not m_upd.root.is_writing_mode()
        assert m_upd.config._data is None
        assert out_log.read_text(encoding="utf-8") == "existing-log\n"
        assert "existing_out" in out_cfg.read_text(encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    with pytest.raises(IOError, match="already exists and is not empty"):
        m_upd.update(model_out="model_in", forceful_overwrite=False)

    m_write = Model(root=root_out, mode="w")
    m_write.add_component("config", ConfigComponent(m_write))
    for write_flag in (True, False):
        with pytest.raises(IOError, match="already exists and is not empty"):
            m_write.update(steps=step, write=write_flag)
        assert out_log.read_text(encoding="utf-8") == "existing-log\n"
        assert m_write.config._data is None

    m_upd2 = Model(root=root_in, mode="r")
    m_upd2.add_component("config", ConfigComponent(m_upd2))
    m_upd2.update(model_out=root_out, steps=step, forceful_overwrite=True)
    updated_cfg = out_cfg.read_text(encoding="utf-8")
    assert "from_in" in updated_cfg
    assert "ran: true" in updated_cfg
