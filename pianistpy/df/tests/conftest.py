"""Settings for the tests of the distribution function."""

import mpmath as mp
import pytest


@pytest.fixture(autouse=True)
def _mpmath_precision_restored():
    """Restore mpmath's working precision after every test, so that a test
    that raises it leaves no change for the tests after it in the process."""
    dps = mp.mp.dps
    yield
    mp.mp.dps = dps
