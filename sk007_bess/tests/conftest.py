import pytest

from engine.data import generate_synthetic, typical_day
from engine.networks import FEEDER15_NAME, get_network


@pytest.fixture(scope="module")
def syn():
    return generate_synthetic(years=1, seed=3)


@pytest.fixture(scope="module")
def day(syn):
    return typical_day(syn[0], mode="mean")


@pytest.fixture(scope="module")
def feeder():
    return get_network(FEEDER15_NAME)
