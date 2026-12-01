"""Shared pytest fixtures.

The simulated multi-cohort corpus is generated once per test module (it also
exercises the real MLRepo loaders), so it lives here instead of in a single
test file.
"""

import pytest

from mbxai.simulate import simulate


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    truth = simulate(d, n_taxa=60, n_per_cohort=60, seed=3)
    return d, truth
