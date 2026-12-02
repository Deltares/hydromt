"""Tests for the hydromt.data_catalog submodule."""

import glob
import os
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime
from logging import WARNING
from os.path import abspath, basename, join
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast
from uuid import uuid4

import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr
import zarr
from pystac import Asset as StacAsset
from pystac import Catalog as StacCatalog
from pystac import Item as StacItem
from shapely import box
from yaml import dump

from hydromt._compat import HAS_ADLFS, HAS_GCSFS, HAS_OPENPYXL, HAS_S3FS
from hydromt._utils import temp_env
from hydromt.config import Settings
from hydromt.data_catalog.adapters import (
    GeoDataFrameAdapter,
    GeoDatasetAdapter,
    RasterDatasetAdapter,
)
from hydromt.data_catalog.data_catalog import (
    DataCatalog,
    _denormalise_data_dict,
    _parse_data_source_dict,
    _yml_from_uri_or_path,
)
from hydromt.data_catalog.sources import (
    DataSource,
    GeoDataFrameSource,
    GeoDatasetSource,
    RasterDatasetSource,
)
from hydromt.data_catalog.sources.dataframe import DataFrameSource
from hydromt.error import NoDataException, NoDataStrategy
from hydromt.gis.gis_utils import _to_geographic_bbox
from hydromt.typing import Bbox, TimeRange
from hydromt.writers import write_xy


def test_falls_back_to_first_root_when_none_found(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    roots = [tmp_path / p for p in ["a", "b", "c", "d", "4", "⽀"]]
    d = {
        "meta": {
            "hydromt_version": ">=1.0a,<2",
            "roots": roots,
        },
    }
    with caplog.at_level(WARNING):
        cat = DataCatalog().from_dict(d)
    assert cat.root == roots[0]
    assert "None of the specified roots were found" in caplog.text
    assert str(roots[0]) in caplog.text


def test_finds_later_roots(tmp_path: Path):
    Path(tmp_path, "asasdfasdf").mkdir()
    d = {
        "meta": {
            "hydromt_version": ">=1.0a,<2",
            "roots": [tmp_path / p for p in ["a", "b", "c", "d", "4", "asasdfasdf"]],
        },
    }
    cat = DataCatalog().from_dict(d)
    assert cat.root == Path(tmp_path, "asasdfasdf")


def test_finds_roots_in_correct_order(tmp_path: Path):
    paths = [tmp_path / p for p in ["a", "b", "c", "d", "4"]]
    for p in paths:
        p.mkdir()

    d = {
        "meta": {"hydromt_version": ">=1.0a,<2", "roots": paths},
    }
    cat = DataCatalog().from_dict(d)
    assert cat.root == Path(tmp_path, "a")


def test_from_yml_no_root(tmp_path: Path):
    d = {
        "meta": {"hydromt_version": ">=1.0a,<2"},
    }

    cat_file = tmp_path / "cat.yml"
    with open(cat_file, "w") as f:
        dump(d, f)

    cat = DataCatalog().from_yml(cat_file)
    assert cat.root is not None
    assert Path(cat.root) == tmp_path


def test_parser():
    # valid abs root on windows and linux!
    root = "c:/root" if os.name == "nt" else "/c/root"
    # simple; abs path
    source = {
        "driver": {"name": "pyogrio"},
        "data_type": "GeoDataFrame",
        "uri": f"{root}/to/data.gpkg",
    }
    datasource = _parse_data_source_dict("test", source, root=root)
    assert isinstance(datasource, GeoDataFrameSource)
    assert datasource.full_uri == abspath(source["uri"])

    dd = {
        "test": {
            "driver": {"name": "pyogrio"},
            "data_type": "GeoDataFrame",
            "uri": "path/to/data.gpkg",
        },
    }
    sources = _denormalise_data_dict(dd)
    assert len(sources) == 1
    for name, source in sources:
        datasource = _parse_data_source_dict(
            name,
            source,
            root=root,
        )
        assert datasource.full_uri == abspath(join(root, dd["test"]["uri"]))
    # placeholder
    dd = {
        "test_{p1}_{p2}": {
            "driver": {"name": "pyogrio"},
            "data_type": "GeoDataFrame",
            "uri": "data_{p2}.gpkg",
            "placeholders": {"p1": ["a", "b"], "p2": ["1", "2", "3"]},
        },
    }
    sources = _denormalise_data_dict(dd)
    assert len(sources) == 6
    for name, source in sources:
        assert "placeholders" not in source
        datasource = _parse_data_source_dict(name, source, root=root)
        assert datasource.full_uri == abspath(join(root, f"data_{name[-1]}.gpkg"))
    # variants
    dd = {
        "test": {
            "driver": {"name": "pyogrio"},
            "data_type": "GeoDataFrame",
            "variants": [
                {"uri": "path/to/data1.gpkg", "version": "1"},
                {"uri": "path/to/data2.gpkg", "provider": "local"},
            ],
        },
    }
    sources = _denormalise_data_dict(dd)
    assert len(sources) == 2
    for i, (name, source) in enumerate(sources):
        assert "variants" not in source
        datasource = _parse_data_source_dict(
            name,
            source,
            root=root,
        )
        assert datasource.version == dd["test"]["variants"][i].get("version", None)
        assert datasource.provider == dd["test"]["variants"][i].get("provider", None)

    # errors
    with pytest.raises(ValueError, match="DataSource needs 'data_type'"):
        _parse_data_source_dict("test", {})
    with pytest.raises(ValueError, match="Unknown 'data_type'"):
        _parse_data_source_dict("test", {"path": "", "data_type": "error"})


def test_data_catalog_io_round_trip(managed_tmp_path: Path, data_catalog: DataCatalog):
    # read / write
    uri_yml = managed_tmp_path / "test.yml"
    data_catalog.to_yml(uri_yml, root=str(data_catalog.root))
    data_catalog_read = DataCatalog(data_libs=str(uri_yml))
    assert data_catalog.to_dict() == data_catalog_read.to_dict()


def test_catalog_entry_no_variant(legacy_aws_worldcover):
    _, legacy_data_catalog = legacy_aws_worldcover
    # make sure the catalogs individually still work
    assert len(legacy_data_catalog) == 1
    source = legacy_data_catalog.get_source("esa_worldcover")
    assert Path(source.uri).name == "esa-worldcover.vrt"
    assert source.version == "2020"


def test_catalog_entry_no_variant_round_trip(
    legacy_aws_worldcover: Tuple[str, DataCatalog],
):
    _, legacy_data_catalog = legacy_aws_worldcover
    legacy_data_catalog2 = DataCatalog().from_dict(legacy_data_catalog.to_dict())
    assert legacy_data_catalog2 == legacy_data_catalog


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_single_variant(aws_worldcover):
    _, aws_data_catalog = aws_worldcover
    assert len(aws_data_catalog) == 1
    # test get_source with all keyword combinations
    source = aws_data_catalog.get_source("esa_worldcover")
    assert source.uri.endswith("ESA_WorldCover_10m_2020_v100_Map_AWS.vrt")
    assert source.version == "2021"
    source = aws_data_catalog.get_source("esa_worldcover", version="2021")
    assert source.uri.endswith("ESA_WorldCover_10m_2020_v100_Map_AWS.vrt")
    assert source.version == "2021"
    source = aws_data_catalog.get_source(
        "esa_worldcover", version="2021", provider="aws"
    )
    assert source.uri.endswith("ESA_WorldCover_10m_2020_v100_Map_AWS.vrt")


@pytest.fixture
def aws_worldcover(test_data_dir: Path):
    aws_yml_path = test_data_dir / "aws_esa_worldcover.yml"
    aws_data_catalog = DataCatalog(data_libs=[aws_yml_path])
    return (aws_yml_path, aws_data_catalog)


@pytest.fixture
def merged_aws_worldcover(test_data_dir: Path):
    merged_yml_path = test_data_dir / "merged_esa_worldcover.yml"
    merged_catalog = DataCatalog(data_libs=[merged_yml_path])
    return (merged_yml_path, merged_catalog)


@pytest.fixture
def legacy_aws_worldcover(test_data_dir: Path):
    legacy_yml_path = test_data_dir / "legacy_esa_worldcover.yml"
    legacy_data_catalog = DataCatalog(data_libs=[legacy_yml_path])
    return (legacy_yml_path, legacy_data_catalog)


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_single_variant_round_trip(
    aws_worldcover: Tuple[str, DataCatalog],
):
    _, aws_data_catalog = aws_worldcover
    aws_data_catalog_read = DataCatalog().from_dict(
        aws_data_catalog.to_dict(), root=aws_data_catalog.root
    )
    assert aws_data_catalog_read == aws_data_catalog


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_single_variant_unknown_provider(aws_worldcover):
    _, aws_data_catalog = aws_worldcover
    with pytest.raises(KeyError):
        aws_data_catalog.get_source(
            "esa_worldcover", version="2021", provider="asdfasdf"
        )


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_single_variant_unknown_version(aws_worldcover):
    _, aws_data_catalog = aws_worldcover
    with pytest.raises(KeyError):
        aws_data_catalog.get_source(
            "esa_worldcover", version="asdfasdf", provider="aws"
        )


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_single_variant_unknown_source(aws_worldcover):
    _, aws_data_catalog = aws_worldcover
    with pytest.raises(KeyError):
        aws_data_catalog.get_source("asdfasdf", version="2021", provider="aws")


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_warns_on_override_version(
    aws_worldcover, caplog: pytest.LogCaptureFixture
):
    aws_yml_path, aws_data_catalog = aws_worldcover
    # make sure we trigger user warning when overwriting versions
    with caplog.at_level(WARNING):
        aws_data_catalog.from_yml(aws_yml_path)
        assert "overwriting data source" in caplog.text


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_merged_correct_version_provider(merged_aws_worldcover):
    _, merged_catalog = merged_aws_worldcover
    # make sure we can read merged catalogs
    assert len(merged_catalog) == 3
    source_aws = merged_catalog.get_source("esa_worldcover")  # last variant is default
    assert source_aws.driver.filesystem.protocol == "s3"
    assert merged_catalog.get_source("esa_worldcover", provider="aws") == source_aws
    source_loc = merged_catalog.get_source("esa_worldcover", provider="local")
    assert source_loc != source_aws
    assert source_loc.driver.filesystem.protocol == "file"
    assert source_loc.version == "2021"  # get newest version
    # test get_source with version only
    assert merged_catalog.get_source("esa_worldcover", version="2021") == source_loc
    # test round trip to and from dict


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_merged_round_trip(merged_aws_worldcover):
    _, merged_catalog = merged_aws_worldcover
    merged_dict = merged_catalog.to_dict()
    merged_catalog2 = DataCatalog().from_dict(merged_dict)

    merged_catalog2.root = merged_catalog.root
    assert merged_catalog2 == merged_catalog


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_merging(aws_worldcover, legacy_aws_worldcover):
    aws_yml_path, _ = aws_worldcover
    legacy_yml_path, _ = legacy_aws_worldcover
    # Make sure we can query for the version we want
    aws_and_legacy_catalog = DataCatalog(data_libs=[legacy_yml_path, aws_yml_path])
    assert len(aws_and_legacy_catalog) == 2
    source_aws = aws_and_legacy_catalog.get_source("esa_worldcover")
    assert source_aws.driver.filesystem.protocol == "s3"
    source_aws2 = aws_and_legacy_catalog.get_source("esa_worldcover", provider="aws")
    assert source_aws2 == source_aws
    source_loc = aws_and_legacy_catalog.get_source(
        "esa_worldcover",
        provider="file",  # provider is filename
    )
    assert Path(source_loc.uri).name == "esa-worldcover.vrt"


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_catalog_entry_merging_round_trip(aws_worldcover, legacy_aws_worldcover):
    aws_yml_path, _ = aws_worldcover
    legacy_yml_path, _ = legacy_aws_worldcover
    aws_and_legacy_catalog = DataCatalog(data_libs=[legacy_yml_path, aws_yml_path])
    # test round trip to and from dict
    d = aws_and_legacy_catalog.to_dict()

    aws_and_legacy_catalog2 = DataCatalog().from_dict(d)
    assert aws_and_legacy_catalog2 == aws_and_legacy_catalog


@pytest.fixture
def azure_catalog(test_data_dir: Path) -> DataCatalog:
    catalog = DataCatalog(data_libs=[test_data_dir / "azure_catalog.yml"])
    assert len(catalog) == 4
    return catalog


@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_catalog_filesystem_source(azure_catalog: DataCatalog):
    """Check abfs:// source with SAS token URL and explicit account_name."""
    source = azure_catalog.get_source("esa_worldcover_azure", provider="azure")
    assert source.uri.endswith("ESA_WorldCover_10m_2021_v200_N51E003_Map.tif")
    assert source.uri_resolver.name == "azure_blob"
    assert source.uri_resolver.options.get("account_name") == "ai4edataeuwest"
    assert "sas_token_url" in source.uri_resolver.options


@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_catalog_resolver_source(azure_catalog: DataCatalog):
    """Check HTTPS blob URI is parsed and account_name extracted from URL."""
    source = azure_catalog.get_source("esa_worldcover_azure_resolver", provider="azure")
    assert source.uri.startswith("https://ai4edataeuwest.blob.core.windows.net/")
    assert source.uri_resolver.name == "azure_blob"
    assert "sas_token_url" in source.uri_resolver.options


@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_catalog_round_trip(azure_catalog: DataCatalog):
    catalog_read = DataCatalog().from_dict(
        azure_catalog.to_dict(), root=azure_catalog.root
    )
    assert catalog_read == azure_catalog


@pytest.mark.integration
@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
@pytest.mark.parametrize(
    "source_name",
    [
        "esa_worldcover_azure",
        "esa_worldcover_azure_resolver",
    ],
)
def test_azure_get_rasterdataset(azure_catalog: DataCatalog, source_name: str):
    """Read a raster tile from ESA WorldCover on Azure (Planetary Computer).

    Parameterized over both catalog flavours:
    - abfs:// URI with SAS token URL
    - HTTPS blob URI (normalised to abfs:// by the resolver)
    """
    da = azure_catalog.get_rasterdataset(
        source_name,
        bbox=[3.5, 51.5, 3.6, 51.6],
        provider="azure",
    )
    assert isinstance(da, xr.DataArray)
    assert da.size > 0


@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_anon_convention_source(azure_catalog: DataCatalog):
    """Check the convention-resolver source uses abfs filesystem with anon access."""
    source = azure_catalog.get_source("noaa_isd_azure", provider="abfs")
    assert source.driver.filesystem.protocol == "abfs"
    assert source.uri.startswith("abfs://")


@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_anon_resolver_source(azure_catalog: DataCatalog):
    """Check the azure_blob resolver source loads and has correct settings."""
    source = azure_catalog.get_source("noaa_isd_azure_resolver", provider="azure")
    assert source.uri_resolver.name == "azure_blob"
    assert source.uri_resolver.options.get("anon") is True


@pytest.mark.integration
@pytest.mark.skipif(not HAS_ADLFS, reason="adlfs is not installed")
def test_azure_anon_convention_glob(azure_catalog: DataCatalog):
    """Verify that the ConventionResolver can glob files on a public Azure container.

    Uses NOAA ISD weather data on Azure Open Datasets
    (account: azureopendatastorage, container: isdweatherdatacontainer).
    This container supports anonymous (unauthenticated) read access.
    """
    source = azure_catalog.get_source("noaa_isd_azure", provider="abfs")
    uris = source.uri_resolver.resolve(
        source.uri,
        handle_nodata=NoDataStrategy.RAISE,
    )
    assert len(uris) > 0
    assert all(u.endswith(".parquet") for u in uris)


def test_versioned_catalogs_no_version(data_catalog):
    data_catalog._sources = {}  # reset
    data_catalog.from_predefined_catalogs("deltares_data")
    assert len(data_catalog) > 0


def test_version_catalogs_errors_on_unknown_version(data_catalog):
    with pytest.raises(ValueError, match="Version v1993.7 not found "):
        _ = data_catalog.from_predefined_catalogs("deltares_data", "v1993.7")


def test_empty_data_catalog():
    data_catalog = DataCatalog()
    assert len(data_catalog) == 0
    assert data_catalog.sources == {}


def test_data_catalog_contains_source_version_permissive(data_catalog):
    keys = data_catalog.get_source_names()
    assert data_catalog.contains_source(keys[0])
    assert data_catalog.contains_source(
        keys[0], version="asdfasdfasdf", permissive=True
    )
    assert not data_catalog.contains_source(
        keys[0], version="asdfasdf", permissive=False
    )


def test_data_catalog_repr(data_catalog):
    assert isinstance(data_catalog.__repr__(), str)
    assert isinstance(data_catalog._repr_html_(), str)
    assert isinstance(data_catalog._to_dataframe(), pd.DataFrame)
    with pytest.raises(ValueError, match="Value must be DataSource"):
        data_catalog.add_source("test", "string")  # type: ignore


def test_data_catalog_from_deltares_data():
    data_catalog = DataCatalog()
    assert len(data_catalog._sources) == 0
    data_catalog.from_predefined_catalogs("deltares_data")
    assert len(data_catalog._sources) > 0


def test_data_catalog_hydromt_version(tmp_path: Path):
    yml_path = tmp_path / "test.yml"
    data_catalog = DataCatalog()
    data_catalog.to_yml(yml_path, meta={"hydromt_version": "0.7.0"})


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_used_sources(test_data_dir: Path):
    merged_yml_path = test_data_dir / "merged_esa_worldcover.yml"
    data_catalog = DataCatalog(merged_yml_path)
    source = data_catalog.get_source("esa_worldcover")
    source._mark_as_used()
    sources = data_catalog.list_sources(used_only=True)
    assert len(data_catalog) > 1
    assert len(sources) == 1
    assert sources[0][0] == "esa_worldcover"
    assert sources[0][1].provider == source.provider
    assert sources[0][1].version == source.version


def test_from_yml_with_archive(data_catalog: DataCatalog):
    data_catalog._sources = {}
    cache_dir = Path(data_catalog._cache_dir)
    data_catalog.from_predefined_catalogs("artifact_data=v1.0.0")
    sources = list(data_catalog.sources.keys())
    assert len(sources) > 0
    # as part of the getting the archive a a local
    # catalog file is written to the same folder
    # check if this file exists and we can read it
    yml_dst_path = Path(cache_dir, "artifact_data", "v1.0.0", "data_catalog.yml")
    assert yml_dst_path.exists()
    data_catalog1 = DataCatalog(yml_dst_path)
    sources = list(data_catalog1.sources.keys())
    source = data_catalog1.get_source(sources[0])
    assert yml_dst_path.parent == Path(source.full_uri).parent


@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_from_predefined_catalogs(data_catalog):
    assert len(data_catalog.predefined_catalogs) > 0
    for name in data_catalog.predefined_catalogs:
        data_catalog._sources = {}  # reset
        data_catalog.from_predefined_catalogs(f"{name}=latest")
        assert len(data_catalog._sources) > 0


def test_data_catalogs_raises_on_unknown_predefined_catalog(data_catalog):
    with pytest.raises(ValueError, match='Catalog with name "asdf" not found'):
        data_catalog.from_predefined_catalogs("asdf")


@pytest.fixture
def export_test_slice_objects(
    tmp_path: Path, data_catalog: DataCatalog
) -> Tuple[DataCatalog, Bbox, TimeRange, List[str], Path]:
    bbox = [12.0, 46.0, 13.0, 46.5]  # Piava river
    time_range = TimeRange(start="2010-02-10", end="2010-02-15")
    data_lib_path = tmp_path / "data_catalog.yml"
    source_names = [
        "era5[precip,temp]",
        "grwl_mask",
        "modis_lai",
        "osm_coastlines",
        "grdc",
        "corine",
        "gtsmv3_eu_era5",
    ]

    return (data_catalog, bbox, time_range, source_names, data_lib_path)


@pytest.mark.integration
def test_export_global_datasets(tmp_path: Path, export_test_slice_objects):
    (
        data_catalog,
        bbox,
        time_range,
        source_names,
        data_lib_path,
    ) = export_test_slice_objects
    data_catalog.export_data(
        tmp_path,
        bbox=bbox,
        time_range=time_range,
        source_names=source_names,
        metadata={"version": 1},
        handle_nodata=NoDataStrategy.IGNORE,
    )
    with open(data_lib_path, "r") as f:
        yml_list = f.readlines()
    assert yml_list[0].strip() == "meta:"
    assert yml_list[1].strip() == "version: 1"
    assert yml_list[2].strip().startswith("root:")


def test_export_global_datasets_overwrite(tmp_path: Path, export_test_slice_objects):
    (
        data_catalog,
        bbox,
        time_range,
        source_names,
        _data_lib_path,
    ) = export_test_slice_objects
    data_catalog.export_data(
        tmp_path,
        bbox=bbox,
        time_range=time_range,
        source_names=source_names,
        metadata={"version": 1},
        handle_nodata=NoDataStrategy.IGNORE,
    )
    # test append and overwrite source
    data_catalog.export_data(
        tmp_path,
        bbox=bbox,
        source_names=["corine"],
        append=True,
        metadata={"version": 2},
        handle_nodata=NoDataStrategy.IGNORE,
    )

    data_lib_path = tmp_path / "data_catalog.yml"
    # check if meta is written
    with open(data_lib_path, "r") as f:
        yml_list = f.readlines()
    assert yml_list[0].strip() == "meta:"
    assert yml_list[1].strip() == "version: 2"
    assert yml_list[2].strip().startswith("root:")


@pytest.mark.integration
def test_export_dataframe(tmp_path: Path, df: pd.DataFrame, df_time: pd.DataFrame):
    # Write two csv files
    csv_path = tmp_path / "test.csv"
    parquet_path = tmp_path / "test.parquet"
    df.to_csv(csv_path)
    df.to_parquet(parquet_path)
    csv_ts_path = tmp_path / "test_ts.csv"
    parquet_ts_path = tmp_path / "test_ts.parquet"
    df_time.to_csv(csv_ts_path)
    df_time.to_parquet(parquet_ts_path)

    # Test to_file method (needs reading)
    data_dict = {
        "test_df": {
            "uri": str(csv_path),
            "driver": {
                "name": "pandas",
                "options": {
                    "index_col": 0,
                },
            },
            "data_type": "DataFrame",
        },
        "test_df_ts": {
            "uri": str(csv_ts_path),
            "driver": {
                "name": "pandas",
                "options": {
                    "index_col": 0,
                    "parse_dates": True,
                },
            },
            "data_type": "DataFrame",
        },
        "test_df_parquet": {
            "uri": str(parquet_path),
            "driver": "pandas",
            "data_type": "DataFrame",
        },
        "test_df_ts_parquet": {
            "uri": str(parquet_ts_path),
            "driver": "pandas",
            "data_type": "DataFrame",
        },
    }

    data_catalog = DataCatalog()
    data_catalog.from_dict(data_dict)

    data_catalog_reread_path = tmp_path / "newdir_filter"
    data_catalog.export_data(
        str(data_catalog_reread_path),
        time_range=TimeRange(start="2010-02-01", end="2010-02-14"),
        bbox=[11.70, 45.35, 12.95, 46.70],
        handle_nodata=NoDataStrategy.IGNORE,
    )
    data_catalog_reread = DataCatalog(
        str(data_catalog_reread_path / "data_catalog.yml")
    )
    assert len(data_catalog_reread.list_sources()) == 2, (
        "Expected 2 sources to be exported after filtering by time and bbox"
    )

    data_catalog_reread_path_nofilter = tmp_path / "newdir"
    data_catalog.export_data(str(data_catalog_reread_path_nofilter))
    data_catalog1 = DataCatalog(
        str(data_catalog_reread_path_nofilter / "data_catalog.yml")
    )
    assert len(data_catalog1.list_sources()) == 4
    for key, source in data_catalog1.list_sources():
        dtypes = pd.DataFrame
        obj = source.read_data()
        assert isinstance(obj, dtypes), key


@pytest.mark.integration
def test_export_tiff_files_wild_card(tmp_path: Path, rioda: xr.DataArray):
    data_catalog = DataCatalog(data_libs=["artifact_data"])
    da = data_catalog.get_rasterdataset("modis_lai")

    # Write one GeoTIFF per time step
    files_dir = tmp_path / "tiff_files"
    files_dir.mkdir(exist_ok=True)
    for i in da.time.values:
        # Select a single time step and keep time as a length-1 dimension
        da_sel = da.sel(time=i).expand_dims("time")
        # Write each time slice to its own GeoTIFF file
        da_sel.raster.to_raster(str(files_dir / f"lai_{i}.tif"))

    # Build a catalog entry that uses a wildcard to match all written TIFFs
    # `concat=True` instructs the rasterio reader to concatenate matched files along the band/time axis
    data_dict = {
        "modis": {
            "uri": str(files_dir / "lai_*.tif"),
            "driver": {
                "name": "rasterio",
                "options": {"chunks": {"x": "auto", "y": "auto"}, "concat": True},
            },
            "data_type": "RasterDataset",
        }
    }

    data_catalog = DataCatalog()
    data_catalog.from_dict(data_dict)

    with pytest.raises(
        ValueError, match="Cannot write source modis with wildcard to root"
    ):
        data_catalog.export_data(
            new_root=str(tmp_path / "tiff_files_exported"), source_names=["modis"]
        )

    data_catalog = DataCatalog()
    data_catalog.from_dict(data_dict, root=tmp_path)

    # Export the concatenated dataset and re-open it from the exported catalog
    data_catalog_reread_path = tmp_path / "tiff_files_exported"
    data_catalog.export_data(
        new_root=str(data_catalog_reread_path), source_names=["modis"]
    )
    new_datacatalog = DataCatalog(str(data_catalog_reread_path / "data_catalog.yml"))

    # Read back the dataset and assert it matches the original concatenated dataset
    da_reread = new_datacatalog.get_rasterdataset("modis")
    xr.testing.assert_equal(da_reread, data_catalog.get_rasterdataset("modis"))


@pytest.mark.integration
def test_export_tiff_bare_wildcard(tmp_path: Path):
    data_catalog = DataCatalog(data_libs=["artifact_data"])
    da = data_catalog.get_rasterdataset("modis_lai")

    # Write one .tiff per time step with LAI_ prefix
    files_dir = tmp_path / "modis_lai_bare"
    files_dir.mkdir(exist_ok=True)
    for i in da.time.values:
        da_sel = da.sel(time=i).expand_dims("time")
        da_sel.raster.to_raster(str(files_dir / f"LAI_{i}.tif"))

    # Build catalog with bare wildcard
    data_dict = {
        "modis_lai": {
            "uri": str(files_dir / "*.tif"),
            "driver": {
                "name": "rasterio",
                "options": {"concat": True},
            },
            "data_type": "RasterDataset",
            "data_adapter": {"unit_mult": {"LAI": 0.1}},
        }
    }

    data_catalog = DataCatalog()
    data_catalog.from_dict(data_dict, root=tmp_path)

    # Read original data
    original = data_catalog.get_rasterdataset("modis_lai")
    assert original.name == "LAI"
    original_dim0 = original.dims[0]
    original_values = list(original.coords[original_dim0].values)

    # Export
    export_path = tmp_path / "exported"
    data_catalog.export_data(new_root=str(export_path), source_names=["modis_lai"])

    # Re-read from exported catalog
    new_catalog = DataCatalog(str(export_path / "data_catalog.yml"))
    exported = new_catalog.get_rasterdataset("modis_lai")

    # Variable name should be preserved
    assert exported.name == "LAI"
    # Dimension values should be preserved
    dim0_name = exported.dims[0]
    assert list(exported.coords[dim0_name].values) == original_values
    # Data values should match
    xr.testing.assert_equal(exported, original)


@pytest.mark.integration
def test_export_unit_conversion_not_applied_twice(tmp_path: Path):
    """Test that unit_conversion=True does not double-apply conversions on re-read."""
    data_catalog = DataCatalog(data_libs=["artifact_data"])
    # Read original with unit conversion applied
    original = data_catalog.get_rasterdataset("modis_lai")

    # Export with unit_conversion=True (default) — data is written converted,
    # and the exported catalog must NOT re-apply conversion on read.
    export_true = tmp_path / "export_true"
    data_catalog.export_data(new_root=str(export_true), source_names=["modis_lai"])
    cat_true = DataCatalog(str(export_true / "data_catalog.yml"))
    reread_true = cat_true.get_rasterdataset("modis_lai")
    xr.testing.assert_equal(reread_true, original)

    # Export with unit_conversion=False — raw data is written, and the exported
    # catalog also has no conversion. Re-reading gives unconverted values.
    export_false = tmp_path / "export_false"
    data_catalog.export_data(
        new_root=str(export_false), source_names=["modis_lai"], unit_conversion=False
    )
    cat_false = DataCatalog(str(export_false / "data_catalog.yml"))
    reread_false = cat_false.get_rasterdataset("modis_lai")
    # Raw values should be 10x the converted values (unit_mult was 0.1)
    xr.testing.assert_allclose(reread_false, original / 0.1, atol=1e-5)


@pytest.mark.parametrize(
    ("source", "names"), [("soils", ["density", "ph"]), ("soils[density]", ["density"])]
)
def test_export_renamed_raster_variables(
    tmp_path: Path, rioda: xr.DataArray, source: str, names: list[str]
):
    folder = tmp_path / "soils"
    folder.mkdir()
    for i, name in enumerate(["BD", "PH"], start=1):
        rioda.values[:] = i
        rioda.raster.to_raster(folder / f"{name}_250m.tif")
    catalog = DataCatalog().from_dict(
        {
            "soils": {
                "uri": "soils/*_250m.tif",
                "data_type": "RasterDataset",
                "driver": "rasterio",
                "data_adapter": {"rename": {"BD_250m": "density", "PH_250m": "ph"}},
            }
        },
        root=tmp_path,
    )
    export_dir = tmp_path / "export"
    catalog.export_data(new_root=str(export_dir), source_names=[source])
    exported = DataCatalog(str(export_dir / "data_catalog.yml"))

    assert set(exported.get_rasterdataset("soils", single_var_as_array=False)) == set(
        names
    )
    for name in names:
        expected = catalog.get_rasterdataset("soils", variables=[name])
        actual = exported.get_rasterdataset("soils", variables=[name])
        xr.testing.assert_equal(actual, expected)


def test_export_dataset_rasterio(tmp_path: Path):
    dc = DataCatalog(data_libs=["artifact_data=v1.0.0"])
    new_root = tmp_path / "exported_vrt"
    bbox = [12.0, 46.0, 13.0, 46.5]
    dc.export_data(
        new_root=new_root,
        bbox=bbox,
        source_names=["merit_hydro[elevtn,flwdir]"],
        time_range=("2010-02-02", "2010-02-15"),
        metadata={"version": "1"},
    )
    tif_files = os.listdir(new_root / "merit_hydro")
    assert len(tif_files) == 2
    assert "elevtn.tif" in tif_files
    assert "flwdir.tif" in tif_files


@pytest.mark.integration
def test_export_data_bulk(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_catalog = DataCatalog(data_libs=["artifact_data"])
    data_catalog_reread_path = tmp_path / "bulk_exported"
    data_catalog_reread_path.mkdir(exist_ok=True)
    bbox = [11.989, 46.02, 12.253, 46.166]  # Small bounding box in Piave basin

    data_catalog.export_data(
        data_catalog_reread_path,
        bbox=bbox,
        force_overwrite=True,
    )
    # test if data catalog can be read
    new_data_catalog = DataCatalog(
        data_libs=[str(data_catalog_reread_path / "data_catalog.yml")]
    )

    data_catalog_export_path = tmp_path / "bulk_exported_2"

    new_data_catalog.export_data(
        data_catalog_export_path,
    )

    new_data_catalog_reread = DataCatalog(
        data_libs=[str(data_catalog_export_path / "data_catalog.yml")]
    )
    assert len(new_data_catalog_reread) == len(new_data_catalog)

    sources = new_data_catalog.list_sources()
    sources_reread = new_data_catalog_reread.list_sources()

    for source, source_reread in zip(sources, sources_reread, strict=True):
        assert source[0] == source_reread[0]
        assert source[1].driver == source_reread[1].driver
        assert source[1].metadata == source_reread[1].metadata

    with pytest.raises(NoDataException):
        data_catalog.export_data(
            data_catalog_reread_path, bbox=bbox, handle_nodata=NoDataStrategy.RAISE
        )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "source_name",
    DataCatalog(data_libs=["deltares_data"]).get_source_names(),
)
@pytest.mark.manual
def test_export_deltares_data(
    tmp_path: Path,
    source_name: str,
):
    """Export all data sources from the deltares_data predefined catalog.

    The `manual` marker is used to exclude this test from regular test runs.
    However, this also prevents vscode from automatically discovering and running this test.

    To be able to see, and debug this test using the vscode UI, you need to:
    - open .vscode/settings.json
    - temporarily add the following setting:
    ``"python.testing.pytestArgs": ["tests -m manual"]``
    """
    write_path = tmp_path / f"deltares_exported_{source_name}"
    dc = DataCatalog(data_libs=["deltares_data"])
    dc.export_data(
        new_root=write_path,
        source_names=[source_name],
        bbox=[11.989, 46.02, 12.253, 46.166],
        force_overwrite=True,
        time_range=("2010-02-02", "2010-02-04"),
        handle_nodata=NoDataStrategy.IGNORE,
    )

    # Validate data_catalog.yml
    assert (write_path / "data_catalog.yml").exists()
    data_catalog = DataCatalog(
        data_libs=[(write_path / "data_catalog.yml").as_posix()],
    )

    # some sources are not exported due to no data in bbox/time range, skip those
    if data_catalog.contains_source(source_name):
        # Validate source can be read again
        source = data_catalog.get_source(source_name)
        data = source.read_data(handle_nodata=NoDataStrategy.RAISE)
        assert data is not None


@pytest.mark.skip("flakey test due to external http issues")
@pytest.mark.integration
def test_http_data():
    dc = DataCatalog().from_dict(
        {
            "global_wind_atlas": {
                "data_type": "RasterDataset",
                "driver": {"name": "rasterio", "filesystem": "http"},
                "uri": "https://globalwindatlas.info/api/gis/global/wind-speed/10",
            }
        }
    )
    s: DataSource = dc.get_source("global_wind_atlas")
    # test inferred file system
    assert isinstance(s.driver.filesystem, fsspec.implementations.http.HTTPFileSystem)
    # test returns xarray DataArray
    da = s.read_data(bbox=[0, 0, 10, 10])
    assert isinstance(da, xr.DataArray)
    assert da.raster.shape == (4000, 4000)


class TestGetRasterDataset:
    @pytest.fixture
    def era5_ds(self, data_catalog: DataCatalog) -> xr.Dataset:
        return data_catalog.get_rasterdataset("era5")

    @pytest.mark.integration
    def test_zarr_and_netcdf_preprocessing_gives_same_results(
        self, era5_ds: xr.Dataset, tmp_path: Path
    ):
        path_zarr = tmp_path / "era5.zarr"
        era5_ds.to_zarr(path_zarr)
        data_dict = {
            "era5_zarr": {
                "data_type": "RasterDataset",
                "driver": {
                    "name": "raster_xarray",
                    "options": {
                        "preprocess": "round_latlon",
                    },
                },
                "metadata": {
                    "crs": 4326,
                },
                "uri": str(path_zarr),
            }
        }
        datacatalog = DataCatalog()
        datacatalog.from_dict(data_dict)
        era5_zarr = datacatalog.get_rasterdataset("era5_zarr")

        path_nc = tmp_path / "era5.nc"
        era5_ds.to_netcdf(path_nc)

        data_dict2 = {
            "era5_nc": {
                "data_type": "RasterDataset",
                "driver": {
                    "name": "raster_xarray",
                    "options": {
                        "preprocess": "round_latlon",
                    },
                },
                "metadata": {
                    "crs": 4326,
                },
                "uri": str(path_nc),
            }
        }
        datacatalog.from_dict(data_dict2)
        era5_nc = datacatalog.get_rasterdataset("era5_nc")
        assert era5_zarr.equals(era5_nc)
        dest: Path = tmp_path / "era5_copy.zarr"
        cast(RasterDatasetSource, datacatalog.get_source("era5_zarr")).to_file(
            dest, write_kwargs={"zarr_format": 3}
        )
        assert dest.exists()

    def test_rasterdataset_unit_attrs(self, data_catalog: DataCatalog):
        source = data_catalog.get_source("era5")
        attrs = {
            "temp": {"unit": "degrees C", "long_name": "temperature"},
            "temp_max": {"unit": "degrees C", "long_name": "maximum temperature"},
            "temp_min": {"unit": "degrees C", "long_name": "minimum temperature"},
        }
        source.metadata.attrs.update(**attrs)
        data_catalog.add_source("era5_new", source)
        raster = data_catalog.get_rasterdataset("era5_new")
        assert raster["temp"].attrs["unit"] == attrs["temp"]["unit"]
        assert raster["temp_max"].attrs["long_name"] == attrs["temp_max"]["long_name"]

    @pytest.mark.integration
    def test_to_stac(self, data_catalog: DataCatalog):
        # raster dataset
        name = "chirps_global"
        source = cast(RasterDatasetSource, data_catalog.get_source(name))
        bbox, _ = source.get_bbox()
        time_range = source.get_time_range(detect=True)
        raster_stac_catalog = StacCatalog(id=name, description=name)
        raster_stac_item = StacItem(
            name,
            geometry=None,
            bbox=list(bbox),
            properties=source.metadata.model_dump(exclude_none=True),
            datetime=None,
            start_datetime=time_range.start,
            end_datetime=time_range.end,
        )
        raster_stac_asset = StacAsset(str(source.uri))
        raster_base_name = basename(source.uri)
        raster_stac_item.add_asset(raster_base_name, raster_stac_asset)

        raster_stac_catalog.add_item(raster_stac_item)

        outcome = cast(
            StacCatalog, source.to_stac_catalog(handle_nodata=NoDataStrategy.RAISE)
        )

        assert raster_stac_catalog.to_dict() == outcome.to_dict()  # type: ignore
        source.metadata.crs = (
            234234234  # manually create an invalid adapter by deleting the crs
        )
        assert source.to_stac_catalog(handle_nodata=NoDataStrategy.IGNORE) is None

    @pytest.fixture
    def zoom_dict(self, managed_tmp_path: Path, zoom_level_tif: str) -> Dict[str, Any]:
        return {
            "test_zoom": {
                "data_type": "RasterDataset",
                "driver": {"name": "rasterio"},
                "uri": f"{str(managed_tmp_path)}/test_zl{{overview_level:d}}.tif",  # test with str format for zoom level
                "metadata": {
                    "crs": 4326,
                    "zls_dict": {0: 0.1, 1: 0.3},
                },
            }
        }

    @pytest.fixture
    def zoom_level_tif(self, rioda_large: xr.DataArray, managed_tmp_path: Path) -> str:
        uri = managed_tmp_path / "test_zl1.tif"
        # write tif with zoom level 1 in name
        # NOTE zl 0 not written to check correct functioning
        rioda_large.raster.to_raster(uri)  # , overviews=[0, 1])
        return str(uri)

    @pytest.mark.integration
    @pytest.mark.usefixtures("zoom_level_tif")
    def test_zoom_levels_normal_tif(
        self, data_catalog: DataCatalog, zoom_dict: Dict[str, Any]
    ):
        # test zoom levels in name
        name: str = next(iter(zoom_dict.keys()))
        data_catalog.from_dict(zoom_dict)
        with data_catalog.get_rasterdataset(name, zoom=(0.3, "degree")) as da1:
            assert isinstance(da1, xr.DataArray)

    @pytest.fixture
    def zoom_level_cog(self, tmp_path: Path, rioda_large: xr.DataArray) -> str:
        # write COG
        cog_uri = str(tmp_path / "test_cog.tif")
        rioda_large.raster.to_raster(cog_uri, driver="COG", overviews="auto")
        return cog_uri

    def test_zoom_levels_cog(
        self, zoom_level_cog: str, rioda_large: xr.DataArray, data_catalog: DataCatalog
    ):
        # test COG zoom levels
        # return native resolution
        res = np.asarray(rioda_large.raster.res)
        da = data_catalog.get_rasterdataset(zoom_level_cog, zoom=0)
        assert np.allclose(da.raster.res, res)

    def test_zoom_levels_cog_zoom_resolution(
        self, zoom_level_cog: str, data_catalog: DataCatalog, rioda_large: xr.DataArray
    ):
        # return zoom level 1
        res = np.asarray(rioda_large.raster.res)
        da1 = data_catalog.get_rasterdataset(
            zoom_level_cog, zoom=(res[0] * 2, "degree")
        )
        assert np.allclose(da1.raster.res, res * 2)

    @pytest.fixture
    def tif_no_overviews(
        self, managed_tmp_path: Path, rioda_large: xr.DataArray
    ) -> str:
        uri = managed_tmp_path / "test_tif_no_overviews.tif"
        rioda_large.raster.to_raster(uri, driver="GTiff")
        return str(uri)

    @pytest.mark.integration
    def test_zoom_levels_no_overviews(
        self,
        tif_no_overviews: str,
        rioda_large: xr.DataArray,
        data_catalog: DataCatalog,
    ):
        # test if file hase no overviews
        with data_catalog.get_rasterdataset(
            tif_no_overviews, zoom=(0.01, "degree")
        ) as da:
            xr.testing.assert_allclose(da, rioda_large)

    @pytest.mark.integration
    def test_zoom_levels_with_variable(self, data_catalog: DataCatalog):
        # test if file has {variable} in path
        da = data_catalog.get_rasterdataset("merit_hydro", zoom=(0.01, "degree"))
        assert isinstance(da, xr.Dataset)

    @pytest.mark.integration
    def test_get_koppen_geiger(self, data_catalog: DataCatalog):
        name = "koppen_geiger"
        source = data_catalog.get_source(name)
        da = data_catalog.get_rasterdataset(source)
        assert isinstance(da, xr.DataArray)

    @pytest.mark.integration
    def test_bbox(self, data_catalog: DataCatalog):
        name = "koppen_geiger"
        da = data_catalog.get_rasterdataset(name)
        bbox = [12.0, 46.0, 13.0, 46.5]
        da = data_catalog.get_rasterdataset(da, bbox=bbox)
        assert isinstance(da, xr.DataArray)
        assert np.allclose(da.raster.bounds, bbox)

    @pytest.mark.integration
    def test_bbox_buffer_from_ds(self, data_catalog: DataCatalog):
        name = "koppen_geiger"
        da = data_catalog.get_rasterdataset(name)
        dx, dy = da.raster.res
        dx, dy = abs(dx), abs(dy)
        buffer = 2
        bbox = [12.2, 45.5, 12.8, 46.0]
        da_masked = data_catalog.get_rasterdataset(da, bbox=bbox, buffer=buffer)

        expected_minx = bbox[0] - buffer * dx
        expected_miny = bbox[1] - buffer * dy
        expected_maxx = bbox[2] + buffer * dx
        expected_maxy = bbox[3] + buffer * dy
        returned_bounds = da_masked.raster.bounds
        assert isinstance(da_masked, xr.DataArray)

        # Allow 1 cell tolerance for alignment
        assert np.isclose(returned_bounds[0], expected_minx, atol=dx)
        assert np.isclose(returned_bounds[1], expected_miny, atol=dy)
        assert np.isclose(returned_bounds[2], expected_maxx, atol=dx)
        assert np.isclose(returned_bounds[3], expected_maxy, atol=dy)

    @pytest.mark.integration
    def test_bbox_buffer_from_source(self, data_catalog: DataCatalog):
        name = "koppen_geiger"
        buffer = 2
        bbox = [12.2, 45.5, 12.8, 46.0]
        da_masked = data_catalog.get_rasterdataset(name, bbox=bbox, buffer=buffer)
        dx, dy = da_masked.raster.res
        dx, dy = abs(dx), abs(dy)

        expected_minx = bbox[0] - buffer * dx
        expected_miny = bbox[1] - buffer * dy
        expected_maxx = bbox[2] + buffer * dx
        expected_maxy = bbox[3] + buffer * dy
        returned_bounds = da_masked.raster.bounds
        assert isinstance(da_masked, xr.DataArray)

        # Allow 1 cell tolerance for alignment
        assert np.isclose(returned_bounds[0], expected_minx, atol=dx)
        assert np.isclose(returned_bounds[1], expected_miny, atol=dy)
        assert np.isclose(returned_bounds[2], expected_maxx, atol=dx)
        assert np.isclose(returned_bounds[3], expected_maxy, atol=dy)

    @pytest.mark.integration
    @pytest.mark.skipif(not HAS_S3FS, reason="S3FS not installed.")
    def test_s3(self, data_catalog: DataCatalog):
        data = r"s3://copernicus-dem-30m/Copernicus_DSM_COG_10_N29_00_E105_00_DEM/Copernicus_DSM_COG_10_N29_00_E105_00_DEM.tif"
        da = data_catalog.get_rasterdataset(
            data,
            source_kwargs={
                "driver": {
                    "name": "rasterio",
                    "filesystem": {"protocol": "s3", "anon": "true"},
                },
            },
        )

        assert isinstance(da, xr.DataArray)

    @pytest.mark.skipif(not HAS_S3FS, reason="S3FS not installed.")
    def test_aws_worldcover(self, test_settings: Settings, catalog_dir: Path):
        catalog_fn = catalog_dir / "aws_data" / "v1.0.0" / "data_catalog.yml"
        data_catalog = DataCatalog(
            data_libs=[catalog_fn],
            cache=True,
            cache_dir=test_settings.cache_root.as_posix(),
        )
        da = data_catalog.get_rasterdataset(
            "esa_worldcover",
            bbox=[12.0, 46.0, 12.5, 46.50],
        )
        assert da.name == "landuse"

        # check that the relevant file was cached
        cached_files: List[Path] = list(
            (
                test_settings.cache_root
                / "ESA_WorldCover_10m_2020_v100_Map_AWS"
                / "map"
            ).iterdir()
        )
        assert len(cached_files) == 1

        # check that the vrt was cached and the relevant file updated
        with (
            test_settings.cache_root
            / "ESA_WorldCover_10m_2020_v100_Map_AWS"
            / "ESA_WorldCover_10m_2020_v100_Map_AWS.vrt"
        ).open() as f:
            tree: ET.ElementTree = ET.parse(f)
        root: ET.Element = tree.getroot()
        assert len(root.findall("VRTRasterBand/ComplexSource/SourceFilename")) == 1

    @pytest.mark.skip(
        reason="Waiting for: https://github.com/Deltares/hydromt/issues/492"
    )
    @pytest.mark.skipif(not HAS_GCSFS, reason="GCSFS not installed.")
    def test_gcs_cmip6(self, catalog_dir: Path):
        catalog_fn = catalog_dir / "gcs_cmip6_data" / "v1.0.0" / "data_catalog.yml"
        data_catalog = DataCatalog(data_libs=[catalog_fn])
        ds = data_catalog.get_rasterdataset(
            "cmip6_NOAA-GFDL/GFDL-ESM4_historical_r1i1p1f1_Amon",
            variables=["precip", "temp"],
            time_range=TimeRange(start="1990-01-01", end="1990-03-01"),
        )
        # Check reading and some preprocess
        assert "precip" in ds
        assert not np.any(ds[ds.raster.x_dim] > 180)

    @pytest.mark.integration
    def test_reads_slippy_map_output(self, test_data_dir: Path):
        # write vrt data
        name = "tiled"
        root = test_data_dir / "rioda_tiled"
        cat = DataCatalog(join(root, f"{name}.yml"), cache=True)
        cat.get_rasterdataset(name)
        assert len(glob.glob(join(root, "*", "*", "*.tif"))) == 16

    @pytest.mark.integration
    def test_get_rasterdataset_unknown_datatype(self, data_catalog: DataCatalog):
        with pytest.raises(ValueError, match='Unknown raster data type "list"'):
            data_catalog.get_rasterdataset([])

    @pytest.mark.integration
    def test_unknown_file(self, data_catalog: DataCatalog):
        with pytest.raises(NoDataException):
            data_catalog.get_rasterdataset("test1.tif")

    def test_get_rasterdataset_unknown_key(self, data_catalog: DataCatalog):
        with pytest.raises(ValueError, match="Unknown keys in requested data"):
            data_catalog.get_rasterdataset({"name": "test"})


class TestGetGeoDataFrame:
    @pytest.fixture
    def uri_geojson(self, managed_tmp_path: Path, geodf: gpd.GeoDataFrame) -> str:
        uri_gdf = managed_tmp_path / "test.geojson"
        geodf.to_file(uri_gdf, driver="GeoJSON")
        return str(uri_gdf)

    @pytest.fixture
    def uri_shp(self, managed_tmp_path: Path, geodf: gpd.GeoDataFrame) -> str:
        uri_shapefile = managed_tmp_path / "test.shp"  # shapefile what a horror
        geodf.to_file(uri_shapefile)
        return str(uri_shapefile)

    @pytest.mark.integration
    def test_read_geojson_bbox(
        self, uri_geojson: str, geodf: gpd.GeoDataFrame, data_catalog: DataCatalog
    ):
        gdf = data_catalog.get_geodataframe(uri_geojson, bbox=geodf.total_bounds)
        assert isinstance(gdf, gpd.GeoDataFrame)
        assert np.all(gdf == geodf)

    @pytest.mark.integration
    def test_read_shapefile_bbox(
        self, uri_shp: str, geodf: gpd.GeoDataFrame, data_catalog: DataCatalog
    ):
        gdf = data_catalog.get_geodataframe(uri_shp, bbox=geodf.total_bounds)
        assert isinstance(gdf, gpd.GeoDataFrame)
        assert np.all(gdf == geodf)

    @pytest.mark.integration
    def test_read_shapefile_mask(
        self, uri_shp: str, geodf: gpd.GeoDataFrame, data_catalog: DataCatalog
    ):
        mask = gpd.GeoDataFrame({"geometry": [box(*geodf.total_bounds)]}, crs=geodf.crs)
        gdf = data_catalog.get_geodataframe(uri_shp, geom=mask)
        assert np.all(gdf == geodf)

    @pytest.mark.integration
    def test_read_geojson_buffer_rename(
        self, uri_geojson: str, geodf: gpd.GeoDataFrame, data_catalog: DataCatalog
    ):
        gdf = data_catalog.get_geodataframe(
            uri_geojson,
            bbox=geodf.total_bounds,
            buffer=1000,
            source_kwargs={"data_adapter": {"rename": {"test": "test1"}}},
        )
        assert np.all(gdf == geodf)

    @pytest.mark.integration
    def test_read_shp_buffer_rename(
        self, uri_shp: str, geodf: gpd.GeoDataFrame, data_catalog: DataCatalog
    ):
        gdf = data_catalog.get_geodataframe(
            uri_shp,
            bbox=geodf.total_bounds,
            buffer=1000,
            source_kwargs={"data_adapter": {"rename": {"test": "test1"}}},
        )
        assert np.all(gdf == geodf)

    @pytest.mark.integration
    def test_read_unit_attrs(self, data_catalog: DataCatalog):
        gadm_level1: GeoDataFrameSource = data_catalog.get_source("gadm_level1")
        attrs = {"NAME_0": {"long_name": "Country names"}}
        gadm_level1.metadata.attrs.update(**attrs)
        gadm_level1_gdf = data_catalog.get_geodataframe("gadm_level1")
        assert gadm_level1_gdf.attrs["NAME_0"]["long_name"] == "Country names"

    @pytest.mark.integration
    def test_read_geojson_nodata_ignore(
        self, uri_geojson: str, data_catalog: DataCatalog
    ):
        gdf1 = data_catalog.get_geodataframe(
            uri_geojson,
            # only really care that the bbox doesn't intersect with anything
            bbox=[12.5, 12.6, 12.7, 12.8],
            predicate="within",
            handle_nodata=NoDataStrategy.IGNORE,
        )

        assert gdf1 is None

    @pytest.mark.integration
    def test_read_geojson_nodata_raise(
        self, uri_geojson: str, data_catalog: DataCatalog
    ):
        with pytest.raises(NoDataException):
            data_catalog.get_geodataframe(
                uri_geojson,
                # only really care that the bbox doesn't intersect with anything
                bbox=[12.5, 12.6, 12.7, 12.8],
                predicate="within",
                handle_nodata=NoDataStrategy.RAISE,
            )

    @pytest.mark.integration
    def test_raises_filenotfound(self, data_catalog: DataCatalog):
        with pytest.raises(NoDataException):
            data_catalog.get_geodataframe("no_file.geojson")

    @pytest.mark.integration
    def test_to_stac_geodataframe(self, data_catalog: DataCatalog):
        # geodataframe
        name = "gadm_level1"
        source = cast(GeoDataFrameSource, data_catalog.get_source(name))
        bbox, _ = source.get_bbox()
        gdf_stac_catalog = StacCatalog(id=name, description=name)
        gds_stac_item = StacItem(
            name,
            geometry=None,
            bbox=list(bbox),
            properties=source.metadata,
            datetime=datetime(1, 1, 1),
        )
        gds_stac_asset = StacAsset(str(source.metadata.url))
        gds_base_name = basename(source.uri)
        gds_stac_item.add_asset(gds_base_name, gds_stac_asset)

        gdf_stac_catalog.add_item(gds_stac_item)
        outcome = cast(
            StacCatalog, source.to_stac_catalog(handle_nodata=NoDataStrategy.RAISE)
        )
        assert gdf_stac_catalog.to_dict() == outcome.to_dict()  # type: ignore
        source.metadata.crs = (
            -3.14
        )  # manually create an invalid adapter by deleting the crs
        assert source.to_stac_catalog(handle_nodata=NoDataStrategy.IGNORE) is None


def test_get_geodataframe_path(data_catalog):
    n = len(data_catalog)

    name = "osm_coastlines"
    uri = data_catalog.get_source(name).uri
    p = Path(data_catalog.root) / uri

    # vector dataset using three different ways
    gdf = data_catalog.get_geodataframe(p)
    assert len(data_catalog) == n + 1
    assert isinstance(gdf, gpd.GeoDataFrame)


def test_get_geodataframe_geodataframe_table_driver(data_catalog):
    uri = data_catalog.get_source("grdc").uri
    p = Path(data_catalog.root) / uri
    gdf = data_catalog.get_geodataframe(p, source_kwargs={"metadata": {"crs": 4326}})
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert data_catalog.contains_source("grdc.csv")
    grdc_source = data_catalog.get_source("grdc.csv")
    assert grdc_source.driver.name == "geodataframe_table"

    # Should get the same results when supplying driver argument
    data_catalog.sources.pop("grdc.csv")
    gdf = data_catalog.get_geodataframe(
        p, source_kwargs={"metadata": {"crs": 4326}, "driver": "geodataframe_table"}
    )
    assert data_catalog.contains_source("grdc.csv")
    grdc_source = data_catalog.get_source("grdc.csv")
    assert grdc_source.driver.name == "geodataframe_table"


def test_get_geodataframe_artifact_data(data_catalog):
    name = "osm_coastlines"
    gdf = data_catalog.get_geodataframe(name)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert gdf.index.size == 2


def test_get_geodataframe_artifact_data_geom(data_catalog):
    name = "osm_coastlines"
    gdf = data_catalog.get_geodataframe(name)
    gdf = data_catalog.get_geodataframe(gdf, geom=gdf.iloc[[0],], predicate="within")
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert gdf.index.size == 1


def test_get_geodataframe_unknown_data_type(data_catalog):
    with pytest.raises(ValueError, match='Unknown vector data type "list"'):
        data_catalog.get_geodataframe([])


@pytest.mark.integration
def test_get_geodataframe_unknown_file(data_catalog):
    with pytest.raises(NoDataException):
        data_catalog.get_geodataframe("test1.gpkg")


def test_get_geodataframe_unknown_key(data_catalog):
    with pytest.raises(ValueError, match="Unknown keys in requested data"):
        data_catalog.get_geodataframe({"name": "test"})


class TestGetGeoDataset:
    @pytest.fixture
    def geojson_dataset(self, geodf: gpd.GeoDataFrame, managed_tmp_path: Path) -> str:
        uri_gdf = managed_tmp_path / "test.geojson"
        geodf.to_file(uri_gdf, driver="GeoJSON")
        return str(uri_gdf)

    @pytest.fixture
    def csv_dataset(self, ts: pd.DataFrame, managed_tmp_path: Path) -> str:
        uri_csv = managed_tmp_path / "test.csv"
        ts.to_csv(uri_csv)
        return str(uri_csv)

    @pytest.fixture
    def xy_dataset(self, geodf: gpd.GeoDataFrame, managed_tmp_path: Path) -> str:
        uri_csv_locs = managed_tmp_path / "test_locs.xy"
        write_xy(uri_csv_locs, geodf)
        return str(uri_csv_locs)

    @pytest.fixture
    def nc_dataset(self, geoda: xr.Dataset, tmp_path: Path) -> str:
        backslash: str = "\\"
        uri_nc: str = str(
            tmp_path / f"{uuid4().hex.replace(backslash, '')}.nc"
        )  # generate random name for netcdf blocking
        geoda.vector.to_netcdf(uri_nc)
        return uri_nc

    @pytest.mark.integration
    def test_geojson_vector_with_csv_data(
        self,
        geojson_dataset: str,
        data_catalog: DataCatalog,
        csv_dataset: str,
        geoda: xr.DataArray,
    ):
        da: Union[xr.DataArray, xr.Dataset, None] = data_catalog.get_geodataset(
            geojson_dataset,
            source_kwargs={
                "driver": {
                    "name": "geodataset_vector",
                    "options": {"data_path": csv_dataset},
                }
            },
        )
        assert isinstance(da, xr.DataArray), type(da)
        da = da.sortby("index")
        assert np.allclose(da, geoda)

    @pytest.mark.integration
    def test_netcdf_with_variable_name(
        self, nc_dataset: str, data_catalog: DataCatalog, geoda: xr.DataArray
    ):
        da: Union[xr.DataArray, xr.Dataset, None] = data_catalog.get_geodataset(
            nc_dataset,
            variables=["test1"],
            bbox=geoda.vector.bounds,
            source_kwargs={"driver": "geodataset_xarray"},
        )
        assert isinstance(da, xr.DataArray)
        da = da.sortby("index")
        assert np.allclose(da, geoda)
        assert da.name == "test1"

    @pytest.mark.integration
    def test_netcdf_single_var_as_array_false(
        self, nc_dataset: str, data_catalog: DataCatalog
    ):
        ds: Union[xr.DataArray, xr.Dataset, None] = data_catalog.get_geodataset(
            nc_dataset,
            single_var_as_array=False,
            source_kwargs={"driver": "geodataset_xarray"},
        )
        assert isinstance(ds, xr.Dataset)
        assert "test" in ds

    @pytest.mark.integration
    def test_xy_locs_with_csv_data(
        self,
        xy_dataset: str,
        csv_dataset: str,
        data_catalog: DataCatalog,
        geoda: xr.DataArray,
        geodf: gpd.GeoDataFrame,
    ):
        da: Union[xr.DataArray, xr.Dataset, None] = data_catalog.get_geodataset(
            xy_dataset,
            source_kwargs={
                "driver": {
                    "name": "geodataset_vector",
                    "options": {"data_path": csv_dataset},
                },
                "metadata": {"crs": 4326},
            },
        )
        assert isinstance(da, xr.DataArray)
        da = da.sortby("index")
        assert np.allclose(da, geoda)
        assert da.vector.crs.to_epsg() == 4326

    @pytest.mark.integration
    def test_nodata_filenotfound(self, data_catalog: DataCatalog):
        with pytest.raises(NoDataException, match="no files"):
            data_catalog.get_geodataset("no_file.geojson")

    @pytest.mark.integration
    def test_nodata_ignore(self, nc_dataset: str, data_catalog: DataCatalog):
        da: Optional[xr.DataArray] = data_catalog.get_geodataset(
            nc_dataset,
            # only really care that the bbox doesn't intersect with anything
            source_kwargs={"driver": "geodataset_xarray"},
            bbox=[12.5, 12.6, 12.7, 12.8],
            handle_nodata=NoDataStrategy.IGNORE,
        )
        assert da is None

    @pytest.mark.integration
    def test_nodata_raises_nodata(self, nc_dataset: str, data_catalog: DataCatalog):
        with pytest.raises(NoDataException):
            data_catalog.get_geodataset(
                nc_dataset,
                source_kwargs={"driver": "geodataset_xarray"},
                # only really care that the bbox doesn't intersect with anything
                bbox=(12.5, 12.6, 12.7, 12.8),
                handle_nodata=NoDataStrategy.RAISE,
            )

    @pytest.mark.integration
    def test_geodataset_unit_attrs(self, data_catalog: DataCatalog):
        source: DataSource = data_catalog.get_source("gtsmv3_eu_era5")
        attrs = {
            "waterlevel": {
                "long_name": "sea surface height above mean sea level",
                "unit": "meters",
            }
        }
        source.metadata.attrs = attrs
        gtsm_geodataarray = data_catalog.get_geodataset(source)
        assert gtsm_geodataarray.attrs["long_name"] == attrs["waterlevel"]["long_name"]
        assert gtsm_geodataarray.attrs["unit"] == attrs["waterlevel"]["unit"]

    @pytest.mark.integration
    def test_geodataset_unit_conversion(self, data_catalog: DataCatalog):
        gtsm_geodataarray = data_catalog.get_geodataset("gtsmv3_eu_era5")
        source = data_catalog.get_source("gtsmv3_eu_era5")
        source.data_adapter.unit_mult = {"waterlevel": 1000}
        datacatalog = DataCatalog()
        gtsm_geodataarray1000 = datacatalog.get_geodataset(source)
        assert gtsm_geodataarray1000.equals(gtsm_geodataarray * 1000)

    @pytest.mark.integration
    def test_geodataset_set_nodata(self, data_catalog: DataCatalog):
        source = data_catalog.get_source("gtsmv3_eu_era5")
        source.metadata.nodata = -99
        datacatalog = DataCatalog()
        ds = datacatalog.get_geodataset(source)
        assert ds.vector.nodata == -99

    def test_to_stac_geodataset(self, data_catalog: DataCatalog):
        # geodataset
        name = "gtsmv3_eu_era5"
        source = cast(GeoDatasetSource, data_catalog.get_source(name))
        bbox, _ = source.get_bbox()
        time_range = source.get_time_range(detect=True)
        gds_stac_catalog = StacCatalog(id=name, description=name)
        gds_stac_item = StacItem(
            name,
            geometry=None,
            bbox=list(bbox),
            properties=source.metadata.model_dump(exclude_none=True),
            datetime=None,
            start_datetime=time_range.start,
            end_datetime=time_range.end,
        )
        gds_stac_asset = StacAsset(str(source.uri))
        gds_base_name = basename(source.uri)
        gds_stac_item.add_asset(gds_base_name, gds_stac_asset)

        gds_stac_catalog.add_item(gds_stac_item)

        outcome = cast(
            StacCatalog, source.to_stac_catalog(handle_nodata=NoDataStrategy.RAISE)
        )
        assert gds_stac_catalog.to_dict() == outcome.to_dict()  # type: ignore
        source.metadata.crs = (
            -3.14
        )  # manually create an invalid adapter by deleting the crs
        assert source.to_stac_catalog(NoDataStrategy.IGNORE) is None


def test_get_geodataset_artifact_data(data_catalog):
    name = "gtsmv3_eu_era5"
    da = data_catalog.get_geodataset(name)
    assert da.vector.index.size == 19
    assert isinstance(da, xr.DataArray)


def test_get_geodataset_bbox_time_range(data_catalog: DataCatalog):
    name = "gtsmv3_eu_era5"
    uri = data_catalog.get_source(name).uri
    p = Path(data_catalog.root) / uri

    # vector dataset using three different ways
    da = data_catalog.get_geodataset(
        p,
        source_kwargs={"driver": "geodataset_xarray"},
    )
    bbox = [12.22412, 45.25635, 12.25342, 45.271]
    da = data_catalog.get_geodataset(
        da,
        bbox=bbox,
        time_range=TimeRange(start="2010-02-01", end="2010-02-05"),
        source_kwargs={"driver": "geodataset_xarray"},
    )
    assert da.vector.index.size == 2
    assert da.time.size == 4 * 24 * 6 + 1  # 4 days, 24 hours, data point per 10 minutes
    assert isinstance(da, xr.DataArray)


def test_get_geodataset_unknown_data_type(data_catalog):
    with pytest.raises(ValueError, match='Unknown geo data type "list"'):
        data_catalog.get_geodataset([])


@pytest.mark.integration
def test_get_geodataset_unknown_file(data_catalog):
    with pytest.raises(NoDataException, match="no files"):
        data_catalog.get_geodataset("test1.nc")


def test_get_geodataset_unknown_keys(data_catalog):
    with pytest.raises(ValueError, match="Unknown keys in requested data"):
        data_catalog.get_geodataset({"name": "test"})


def test_get_dataset(timeseries_df: pd.DataFrame, data_catalog: DataCatalog):
    test_dataset: xr.Dataset = timeseries_df.to_xarray()
    subset_timeseries = timeseries_df.iloc[[0, len(timeseries_df) // 2]]
    time_range = TimeRange(
        start=subset_timeseries.index[0].to_pydatetime(),
        end=subset_timeseries.index[1].to_pydatetime(),
    )
    ds = data_catalog.get_dataset(test_dataset, time_range=time_range)
    assert isinstance(ds, xr.Dataset)
    assert ds.time[-1].values == subset_timeseries.index[1].to_datetime64()


def test_get_dataset_variables(timeseries_df: pd.DataFrame, data_catalog: DataCatalog):
    test_dataset: xr.Dataset = timeseries_df.to_xarray()
    ds = data_catalog.get_dataset(test_dataset, variables=["col1"])
    assert isinstance(ds, xr.DataArray)
    assert ds.name == "col1"


class TestGetDataFrame:
    @pytest.mark.parametrize("index_col", [0, "time"])
    def test_csv_time_and_variable_slice(self, tmp_path: Path, index_col: int | str):
        path = tmp_path / "wind.csv"
        path.write_text(
            "time,windx,windy\n"
            "2020-01-01,2.0,4.0\n"
            "2020-01-02,3.0,5.0\n"
            "2020-01-03,4.0,6.0\n"
        )

        result = DataCatalog().get_dataframe(
            str(path),
            variables=["windx"],
            time_range=("2020-01-02", "2020-01-03"),
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"index_col": index_col, "parse_dates": ["time"]},
                }
            },
        )

        expected = pd.DataFrame(
            {"windx": [3.0, 4.0]},
            index=pd.DatetimeIndex(["2020-01-02", "2020-01-03"], name="time"),
        )
        pd.testing.assert_frame_equal(result, expected)

    @pytest.fixture
    def uri_csv(self, df: pd.DataFrame, managed_tmp_path: Path) -> str:
        uri: str = managed_tmp_path / "test.csv"
        df.to_csv(uri)
        return str(uri)

    @pytest.fixture
    def uri_parquet(self, df: pd.DataFrame, managed_tmp_path: Path) -> str:
        uri: str = managed_tmp_path / "test.parquet"
        df.to_parquet(uri)
        return str(uri)

    @pytest.fixture
    def uri_fwf(self, df: pd.DataFrame, managed_tmp_path: Path) -> str:
        uri = managed_tmp_path / "test.txt"
        df.to_string(uri, index=False)
        return str(uri)

    @pytest.fixture
    def uri_xlsx(self, df: pd.DataFrame, managed_tmp_path: Path) -> str:
        uri = managed_tmp_path / "test.xlsx"
        df.to_excel(uri, index=False)
        return str(uri)

    def test_reads_csv(self, df: pd.DataFrame, uri_csv: str, data_catalog: DataCatalog):
        df1 = data_catalog.get_dataframe(
            uri_csv,
            source_kwargs={"driver": {"name": "pandas", "options": {"index_col": 0}}},
        )
        assert isinstance(df1, pd.DataFrame)
        pd.testing.assert_frame_equal(df, df1)

    def test_reads_parquet(
        self, df: pd.DataFrame, uri_parquet: str, data_catalog: DataCatalog
    ):
        df1 = data_catalog.get_dataframe(uri_parquet)
        assert isinstance(df1, pd.DataFrame)
        pd.testing.assert_frame_equal(df, df1)

    def test_reads_fwf(self, df: pd.DataFrame, uri_fwf: str, data_catalog: DataCatalog):
        df1 = data_catalog.get_dataframe(
            uri_fwf,
            source_kwargs={
                "driver": {"name": "pandas", "options": {"colspecs": "infer"}}
            },
        )
        assert isinstance(df1, pd.DataFrame)
        pd.testing.assert_frame_equal(df1, df)

    @pytest.mark.skipif(not HAS_OPENPYXL, reason="openpyxl is not installed.")
    def test_reads_excel(
        self, df: pd.DataFrame, uri_xlsx: str, data_catalog: DataCatalog
    ):
        df1 = data_catalog.get_dataframe(
            uri_xlsx,
            source_kwargs={"driver": {"name": "pandas", "options": {"index_col": 0}}},
        )
        assert isinstance(df1, pd.DataFrame)
        pd.testing.assert_frame_equal(df1, df.set_index("id"))

    def test_dataframe_unit_attrs(
        self, df: pd.DataFrame, managed_tmp_path: Path, data_catalog: DataCatalog
    ):
        df_path = managed_tmp_path / "cities.csv"
        df["test_na"] = -9999
        df.to_csv(df_path)
        cities = {
            "cities": {
                "uri": str(df_path),
                "data_type": "DataFrame",
                "driver": "pandas",
                "metadata": {
                    "nodata": -9999,
                    "attrs": {
                        "city": {"long_name": "names of cities"},
                        "country": {"long_name": "names of countries"},
                    },
                },
            }
        }
        data_catalog.from_dict(cities)
        cities_df = data_catalog.get_dataframe("cities")
        assert cities_df.attrs["city"]["long_name"] == "names of cities"
        assert cities_df.attrs["country"]["long_name"] == "names of countries"
        assert np.all(cities_df["test_na"].isna())

    @pytest.fixture
    def csv_uri_time(self, managed_tmp_path: Path, df_time: pd.DataFrame) -> str:
        uri = managed_tmp_path / "test_ts.csv"
        df_time.to_csv(uri)
        return str(uri)

    def test_time(
        self, df_time: pd.DataFrame, csv_uri_time: str, data_catalog: DataCatalog
    ):
        dfts = data_catalog.get_dataframe(
            csv_uri_time,
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"index_col": 0, "parse_dates": True},
                }
            },
        )
        assert isinstance(dfts, pd.DataFrame)
        assert np.all(
            dfts == df_time
        )  # indexes have different freq when parse_dates is used.

    def test_time_rename(self, csv_uri_time: str, data_catalog: DataCatalog):
        # Test renaming
        rename = {
            "precip": "P",
            "temp": "T",
            "pet": "ET",
        }
        dfts = data_catalog.get_dataframe(
            csv_uri_time,
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"index_col": 0, "parse_dates": True},
                },
                "data_adapter": {"rename": rename},
            },
        )
        assert np.all(list(dfts.columns) == list(rename.values()))

    def test_time_unit_mult_add(
        self, csv_uri_time: str, data_catalog: DataCatalog, df_time: pd.DataFrame
    ):
        unit_mult = {
            "precip": 3,
            "temp": 2,
            "pet": 1,
        }
        unit_add = {
            "precip": 0,
            "temp": -1,
            "pet": 2,
        }
        dfts = data_catalog.get_dataframe(
            csv_uri_time,
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"index_col": 0, "parse_dates": True},
                },
                "data_adapter": {"unit_mult": unit_mult, "unit_add": unit_add},
            },
        )
        # Do checks
        for var in df_time.columns:
            assert np.all(df_time[var] * unit_mult[var] + unit_add[var] == dfts[var])

    def test_time_slice(self, csv_uri_time: str, data_catalog: DataCatalog):
        dfts = data_catalog.get_dataframe(
            csv_uri_time,
            time_range=TimeRange(start="2007-01-02", end="2007-01-04"),
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"index_col": 0, "parse_dates": True},
                }
            },
        )
        assert dfts.shape[0] == 3

    def test_time_variable_slice(self, csv_uri_time: str, data_catalog: DataCatalog):
        # Test variable slice
        vars_slice = ["precip", "temp"]
        dfts = data_catalog.get_dataframe(
            csv_uri_time,
            variables=vars_slice,
            source_kwargs={
                "driver": {
                    "name": "pandas",
                    "options": {"parse_dates": True, "index_col": 0},
                },
            },
        )
        assert np.all(dfts.columns == vars_slice)


def test_get_dataframe(df, tmp_path: Path, data_catalog):
    n = len(data_catalog)
    name = "test.csv"
    csv_path = tmp_path / name
    df.to_csv(csv_path)
    df = data_catalog.get_dataframe(csv_path)
    assert len(data_catalog) == n + 1
    assert isinstance(df, pd.DataFrame)


def test_get_dataframe_variables(df, data_catalog):
    df = data_catalog.get_dataframe(df, variables=["city"])
    assert isinstance(df, pd.DataFrame)
    assert df.columns == ["city"]


def test_to_stac(df: pd.DataFrame, managed_tmp_path: Path):
    uri_df = managed_tmp_path / "test.csv"
    name = "test_dataframe"
    df.to_csv(uri_df)
    dc = DataCatalog().from_dict(
        {name: {"data_type": "DataFrame", "uri": str(uri_df), "driver": "pandas"}}
    )

    source = cast(DataFrameSource, dc.get_source(name))

    with pytest.raises(
        NotImplementedError,
        match="DataFrameSource does not support full stac conversion ",
    ):
        source.to_stac_catalog(handle_nodata=NoDataStrategy.RAISE)

    assert source.to_stac_catalog(handle_nodata=NoDataStrategy.IGNORE) is None


def test_get_dataframe_custom_data(managed_tmp_path: Path, df, data_catalog):
    name = "test.csv"
    path = managed_tmp_path / name
    df.to_csv(path)

    gdf = data_catalog.get_dataframe(df)
    assert isinstance(gdf, pd.DataFrame)


def test_get_dataframe_unknown_data_type(data_catalog):
    with pytest.raises(ValueError, match='Unknown tabular data type "list"'):
        data_catalog.get_dataframe([])


@pytest.mark.integration
def test_get_dataframe_unknown_file(data_catalog):
    with pytest.raises(NoDataException, match="no files"):
        data_catalog.get_dataframe("test1.csv")


def test_get_dataframe_unknown_keys(data_catalog):
    with pytest.raises(ValueError, match="Unknown keys in requested data"):
        data_catalog.get_dataframe({"name": "test"})


def test_detect_extent_rasterdataset(data_catalog):
    # raster dataset
    name = "chirps_global"
    bbox = 11.60, 45.20, 13.00, 46.80
    expected_temporal_range = TimeRange(start="2010-02-02", end="2010-02-15")
    ds = cast(RasterDatasetAdapter, data_catalog.get_source(name))
    detected_spatial_range = _to_geographic_bbox(*ds.get_bbox(detect=True))
    detected_temporal_range = ds.get_time_range(detect=True)
    assert np.allclose(detected_spatial_range, bbox)
    assert detected_temporal_range == expected_temporal_range


def test_detect_extent_geodataframe(data_catalog):
    # geodataframe
    name = "gadm_level1"
    bbox = (6.63087893, 35.49291611, 18.52069473, 49.01704407)
    ds = cast(GeoDataFrameAdapter, data_catalog.get_source(name))

    detected_spatial_range = _to_geographic_bbox(*ds.get_bbox(detect=True))
    assert np.all(np.equal(detected_spatial_range, bbox))


def test_detect_extent_geodataset(data_catalog):
    name = "gtsmv3_eu_era5"
    bbox = (12.22412, 45.22705, 12.99316, 45.62256)
    expected_temporal_range = TimeRange(
        start=pd.to_datetime("2010-02-01"),
        end=pd.to_datetime("2010-02-14T23:50:00.000000000"),
    )
    ds = cast(GeoDatasetAdapter, data_catalog.get_source(name))
    detected_spatial_range = _to_geographic_bbox(*ds.get_bbox(detect=True))
    detected_temporal_range = ds.get_time_range(detect=True)
    assert np.all(np.equal(detected_spatial_range, bbox))
    assert detected_temporal_range == expected_temporal_range


def test_to_stac_raster_dataset(tmp_path: Path):
    data_catalog = DataCatalog(data_libs=["artifact_data"])
    _ = data_catalog.sources  # load artifact data

    _ = data_catalog.get_rasterdataset(  # mark as used
        "chirps_global",
        source_kwargs={
            "metadata": {"crs": 4326},
        },
    )

    sources = [
        "chirps_global",
    ]

    stac_catalog = data_catalog.to_stac_catalog(root=tmp_path, used_only=True)

    assert sorted(x.id for x in stac_catalog.get_children()) == sources
    # the two empty strings are for the root and self link which are destinct
    assert sorted(
        [
            tmp_path / x.get_href() if x != str(tmp_path) else tmp_path
            for x in stac_catalog.get_links()
        ]
    ) == sorted(tmp_path / p / "catalog.json" for p in ["", *sources, ""])


def test_from_stac():
    catalog_from_stac = DataCatalog().from_stac_catalog(
        "./tests/data/stac/catalog.json"
    )

    assert isinstance(
        catalog_from_stac.get_source("chirps_global"), RasterDatasetSource
    )
    assert isinstance(catalog_from_stac.get_source("gadm_level1"), GeoDataFrameSource)
    assert isinstance(
        catalog_from_stac.get_source("gtsmv3_eu_era5"), RasterDatasetSource
    )


def test_yml_from_uri_path():
    uri = "https://google.com/nothinghere"
    with pytest.raises(requests.HTTPError):
        _yml_from_uri_or_path(uri)
    uri = "https://raw.githubusercontent.com/Deltares/hydromt/main/.pre-commit-config.yaml"
    yml = _yml_from_uri_or_path(uri)
    assert isinstance(yml, dict)
    assert len(yml) > 0


def test_get_rasterdataset_with_unit_add(data_catalog: DataCatalog):
    region = gpd.GeoDataFrame(
        [],
        geometry=[box(12.008333333333351, 46.341666666666661, 12.325, 46.675)],
        crs="EPSG:4326",
    )

    ds = data_catalog.get_rasterdataset(
        "era5",
        geom=region,
        buffer=1,
        time_range=("2010-02-02T00:00:00", "2010-02-10T00:00:00"),
        variables=["temp", "press_msl", "kin", "kout"],
        single_var_as_array=False,
    )

    # assert that the ds goes from 2010-02-02 to 2010-02-10, because of unit_add time (+1 day) in the data catalog
    assert ds["time"].values[0] == np.datetime64("2010-02-02T00:00:00")
    assert ds["time"].values[-1] == np.datetime64("2010-02-10T00:00:00")


@pytest.fixture(scope="module")
def require_earthdatahub_credentials():
    import netrc

    try:
        credentials = netrc.netrc()
    except FileNotFoundError:
        try:
            credentials = netrc.netrc(Path.home() / "_netrc")
        except FileNotFoundError:
            pytest.skip(
                "No netrc file found (.netrc/_netrc) for Earth Data Hub mirror authentication."
            )

    if "api.earthdatahub.destine.eu" not in credentials.hosts:
        pytest.skip(
            "No Earth Data Hub credentials found in netrc file (.netrc/_netrc) for host api.earthdatahub.destine.eu."
        )


@pytest.mark.integration
@pytest.mark.parametrize("datasource", ["era5_land", "era5_land_hourly", "era5_ocean"])
def test_era5_earthdatahub_datasources(
    datasource: str, require_earthdatahub_credentials
):
    warnings.filterwarnings("ignore", category=zarr.errors.ZarrUserWarning)
    datacatalog = DataCatalog(data_libs=["earthdatahub_data"])
    if datasource == "era5_ocean":  # Dataset only covers oceans
        bbox = [-4.49901, 46.750592, -3.999132, 47.034009]
    else:
        bbox = [4.2715461044, 52.0537179493, 4.3550421814, 52.1043572932]
    time_range = ("2010-02-02T00:00:00", "2010-02-10T00:00:00")
    data = datacatalog.get_rasterdataset(datasource, bbox=bbox, time_range=time_range)
    assert isinstance(data, xr.Dataset)
    assert data["time"].values[0] == np.datetime64("2010-02-02T00:00:00")
    assert data["time"].values[-1] == np.datetime64("2010-02-10T00:00:00")


@pytest.mark.integration
@pytest.mark.skipif(not HAS_S3FS, reason="s3fs is not installed")
def test_esa_world_cover_aws(tmp_path: Path):
    datacatalog = DataCatalog(data_libs=["aws_data"])
    bbox = [4.2715461044, 52.0537179493, 4.3550421814, 52.1043572932]
    data = datacatalog.get_rasterdataset("esa_worldcover", bbox=bbox)
    assert isinstance(data, xr.DataArray)
    output_path = tmp_path / "esa_worldcover_export"

    with temp_env(**{"AWS_NO_SIGN_REQUEST": "true"}):
        data.raster.to_raster(output_path)
    assert output_path.exists()
