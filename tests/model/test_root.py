from pathlib import Path

import pytest

from hydromt.model.mode import ModelMode
from hydromt.model.root import ModelRoot


def test_model_root(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=Path(tmp_path, "foo"), mode="w")

    # Assert some basic stuff
    p = Path(tmp_path, "foo")
    assert root.path == p
    assert root.path.exists()
    assert root.mode == ModelMode("w")


def test_model_root__assert_read(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r")

    # Asserting read should be fine
    root._assert_read_mode()

    # Asserting write mode should error
    with pytest.raises(
        IOError,
        match="Model opened in read-only mode",
    ):
        root._assert_write_mode()


def test_model_root__assert_write(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="w")

    # Asserting write mode should be fine
    root._assert_write_mode()

    # Asserting read mode should error
    with pytest.raises(
        IOError,
        match="Model opened in write-only mode",
    ):
        root._assert_read_mode()


def test_model_root__assert_append(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r+")

    # Asserting both modes should be fine
    root._assert_read_mode()
    root._assert_write_mode()


def test_model_root__clean_up(tmp_path: Path):
    # Set up the root
    p = Path(tmp_path, "foo")
    root = ModelRoot(path=p, mode="w")
    # Assert it's there
    assert p.exists()

    # Call the method
    root._cleanup()
    # Assert the directory is gone
    assert not p.exists()


def test_model_root__clean_up_file(tmp_path: Path):
    # A model root can point to a file, e.g. a model config file
    p = Path(tmp_path, "model.toml")
    p.touch()
    root = ModelRoot(path=p, mode="r")
    assert root.path == p

    # Cleaning up must leave the file alone instead of trying to list it
    root._cleanup()
    assert p.is_file()


def test_model_root_set_from_file(tmp_path: Path):
    # Set up the root on a file in read mode
    p1 = Path(tmp_path, "model.toml")
    p1.touch()
    root = ModelRoot(path=p1, mode="r")

    # Moving the root away from the file should work
    p2 = Path(tmp_path, "foo")
    _ = root.set(path=p2, mode="w")
    assert root.path == p2
    assert p2.is_dir()
    assert p1.is_file()


def test_model_root_read_check(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r")

    # Assert the mode
    assert root.is_reading_mode()
    assert not root.is_writing_mode()
    assert not root.is_override_mode()


def test_model_root_write_check(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="w")

    # Assert the mode
    assert not root.is_reading_mode()
    assert root.is_writing_mode()
    assert not root.is_override_mode()


def test_model_root_append_check(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r+")

    # Assert the mode
    assert root.is_reading_mode()
    assert root.is_writing_mode()
    assert root.is_override_mode()


def test_model_root_overwrite_check(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="w+")

    # Assert the mode
    assert not root.is_reading_mode()
    assert root.is_writing_mode()
    assert root.is_override_mode()


def test_model_root_set(tmp_path: Path):
    # Create a new directory
    p = Path(tmp_path, "foo")
    p.mkdir(parents=True)
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r")
    # Assert current root
    assert root.path == tmp_path
    assert root.mode == ModelMode("r")

    # Set a new root, also in read mode
    _ = root.set(path=p)
    # Assert new root
    assert root.path == p
    assert root.mode == ModelMode("r")


def test_model_root_set_clean(tmp_path: Path):
    # Create a new directory
    p1 = Path(tmp_path, "foo")
    # Set up the root
    root = ModelRoot(path=p1, mode="w")
    # Assert it's there
    assert root.path == p1
    assert p1.exists()

    # Change while foo is still empty
    p2 = Path(tmp_path, "bar")
    root.set(path=p2, mode="w")
    # Assert p2 exists but p1 is deleted
    assert root.path == p2
    assert p2.exists()
    assert not p1.exists()


def test_model_root_set_mode(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="r")
    # Assert current root
    assert root.path == tmp_path
    assert root.mode == ModelMode("r")

    # Set a new root, also in read mode
    p = Path(tmp_path, "foo")
    _ = root.set(path=p, mode="w")
    # Assert new root
    assert root.path == p
    assert root.mode == ModelMode("w")


def test_model_root_set_errors(tmp_path: Path):
    # Set up the root
    root = ModelRoot(path=tmp_path, mode="w")
    # Assert current root
    assert root.path == tmp_path
    assert root.mode == ModelMode("w")

    # Set the root to a directory that does not exist in read mode
    p = Path(tmp_path, "foo")
    with pytest.raises(
        IOError,
        match=f"{p.as_posix()} does not exist",
    ):
        _ = root.set(path=p, mode="r")


def test_model_root__assert_write_existing_non_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    (existing_dir / "config.yaml").write_text("key: value\n", encoding="utf-8")

    # Non-empty root in write-only mode must reject writes
    root = ModelRoot(path=existing_dir, mode="w")
    with pytest.raises(IOError, match="already exists and is not empty"):
        root._assert_write_mode()
    with pytest.raises(IOError, match="already exists and is not empty"):
        ModelRoot._assert_path_writable(existing_dir, override=False)
    ModelRoot._assert_path_writable(existing_dir, override=True)

    # Override modes (w+ and r+) allow writing into an existing non-empty root
    root.mode = "w+"
    root._assert_write_mode()
    root.mode = "r+"
    root._assert_write_mode()

    # Switching from read mode (including after files appear or on a file root) to 'w' rejects writes
    empty_then_filled = tmp_path / "empty_then_filled"
    empty_then_filled.mkdir()
    root_from_read = ModelRoot(path=empty_then_filled, mode="r")
    (empty_then_filled / "data.txt").write_text("x", encoding="utf-8")
    root_from_read.mode = "w"
    with pytest.raises(IOError, match="already exists and is not empty"):
        root_from_read._assert_write_mode()

    existing_file = tmp_path / "model.toml"
    existing_file.write_text("k = 1\n", encoding="utf-8")
    root_file = ModelRoot(path=existing_file, mode="r")
    root_file.mode = "w"
    with pytest.raises(IOError, match="already exists and is not empty"):
        root_file._assert_write_mode()

    # Relative path pointing to a non-empty directory is also rejected in write-only mode
    monkeypatch.chdir(tmp_path)
    with pytest.raises(IOError, match="already exists and is not empty"):
        ModelRoot(path=Path("existing"), mode="w")._assert_write_mode()

    # Moving to a fresh directory clears the pre-existing-files flag
    root.set(path=tmp_path / "fresh", mode="w")
    root._assert_write_mode()
