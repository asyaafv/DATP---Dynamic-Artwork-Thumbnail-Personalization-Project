import pytest

from datp.testing import make_tiny_dataset


@pytest.fixture
def tiny(tmp_path):
    """Paths to a freshly generated tiny dataset that follows docs/CONTRACTS.md."""
    return make_tiny_dataset(tmp_path)
