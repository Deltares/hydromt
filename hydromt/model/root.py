"""the new model root class."""

import logging
from pathlib import Path

from hydromt.model.mode import ModelMode

logger = logging.getLogger(__name__)

__all__ = ["ModelRoot"]


class ModelRoot:
    """Handle model roots in a cross platform manner.

    Parameters
    ----------
    path : Path
        The path to the root of the model.
    mode : ModelMode | str, optional
        The mode of the model ('r' for reading, 'r+' for append/overwrite,
        'w' for writing to a new or empty root, 'w+' for forced overwrite),
        by default "w".
    """

    def __init__(
        self,
        path: Path,
        mode: ModelMode | str = "w",
    ):
        self._mode: ModelMode | None = None
        self._path: Path | None = None
        self._has_existing_files: bool = False

        # Set the Root
        self.set(path=path, mode=mode)

    def __del__(self):
        self._cleanup()

    def __repr__(self):
        return f"ModelRoot(path={self.path}, mode={self._mode})"

    ## Private methods
    @staticmethod
    def _path_has_content(path: Path) -> bool:
        return path.is_file() or (path.is_dir() and any(path.iterdir()))

    @classmethod
    def _assert_path_writable(cls, path: Path, *, override: bool) -> None:
        if not override and cls._path_has_content(path):
            raise IOError(
                f"Model root {path.as_posix()} already exists and is not empty. "
                "Use mode='w+' to force overwrite existing files."
            )

    def _assert_write_mode(self) -> None:
        if not self.mode.is_writing_mode():
            raise IOError("Model opened in read-only mode")
        if self._has_existing_files and not self.is_override_mode():
            raise IOError(
                f"Model root {self.path.as_posix()} already exists and is not empty. "
                "Use mode='w+' to force overwrite existing files."
            )

    def _assert_read_mode(self) -> None:
        if not self.mode.is_reading_mode():
            raise IOError("Model opened in write-only mode")

    def _cleanup(self) -> None:
        """Clean up the afterwards."""
        # Only an empty directory is removed. The root can also be a file (e.g. a
        # model config file), which must be left alone.
        if self.path is None or not self.path.is_dir():
            return
        if len(list(self.path.iterdir())) == 0:
            self.path.rmdir()

    ## Properties
    @property
    def mode(self) -> ModelMode:
        """The mode of the model this object belongs to."""
        return self._mode

    @mode.setter
    def mode(self, mode: ModelMode | str) -> ModelMode:
        """Set the mode of the model."""
        new_mode: ModelMode = ModelMode.from_str_or_mode(mode)
        if (
            self._path is not None
            and self._mode != new_mode
            and new_mode.is_writing_mode()
            and not new_mode.is_override_mode()
        ):
            self._has_existing_files = self._path_has_content(self._path)
        self._mode = new_mode
        return self._mode

    @property
    def path(self) -> Path:
        """Return the path of the model root."""
        return self._path

    @path.setter
    def path(self, path: Path | str):
        """Set the path of the model."""
        path = Path(path).resolve()
        if self.is_reading_mode() and not path.exists():
            raise IOError(f"{path.as_posix()} does not exist")
        has_existing_files = self._path_has_content(path)
        if self.is_writing_mode():
            path.mkdir(parents=True, exist_ok=True)
        self._cleanup()
        self._path = path
        self._has_existing_files = has_existing_files

    ## Checks
    def is_reading_mode(self) -> bool:
        """Test whether we are in reading mode or not."""
        return self._mode.is_reading_mode()

    def is_writing_mode(self) -> bool:
        """Test whether we are in writing mode or not."""
        return self._mode.is_writing_mode()

    def is_override_mode(self) -> bool:
        """Test whether we are in override mode or not."""
        return self._mode.is_override_mode()

    ## Mutating methods
    def set(
        self,
        path: Path,
        mode: ModelMode | str | None = None,
    ) -> Path:
        """Set a new model root and mode.

        Parameters
        ----------
        path : Path
            The path to the root of the model.
        mode : ModelMode | str | None, optional
            The mode of the model. If not provided, the mode currently defined in the
            `ModelRoot` is used. By default None.

        Returns
        -------
        Path
            The path to the new model root.
        """
        if mode is not None:
            self.mode = mode
        self.path = path

        return self.path
