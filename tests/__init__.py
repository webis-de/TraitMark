from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def temporary_working_directory(parent=None):
    """Run a test in a temporary working directory and restore it afterward."""

    with TemporaryDirectory(dir=parent) as directory, chdir(directory):
        yield Path(directory)
