"""Load expensive model fixtures only for tests that request them."""

import pytest


@pytest.fixture
def prepared(tmp_path):
    from quiblet_fixtures.checkpoints import build_prepared

    return build_prepared(tmp_path)


@pytest.fixture
def public(tmp_path):
    from quiblet_fixtures.scores import build_public

    return build_public(tmp_path)


@pytest.fixture
def catalog(tmp_path):
    from quiblet_fixtures.screens import build_catalog

    return build_catalog(tmp_path)


@pytest.fixture
def pilot(catalog, tmp_path, monkeypatch):
    from quiblet_fixtures.harness import build_pilot

    return build_pilot(catalog, tmp_path, monkeypatch)


@pytest.fixture
def public_case(tmp_path, monkeypatch):
    from quiblet_fixtures.patches import build_public_case

    return build_public_case(tmp_path, monkeypatch)


@pytest.fixture
def collect(tmp_path, monkeypatch):
    from quiblet_fixtures.lessons import build_collect

    return build_collect(tmp_path, monkeypatch)


@pytest.fixture
def case(tmp_path, monkeypatch):
    from quiblet_fixtures.evaluation import build_case

    return build_case(tmp_path, monkeypatch)


@pytest.fixture
def update(tmp_path, monkeypatch):
    from quiblet_fixtures.checkpoints_sft import build_update

    return build_update(tmp_path, monkeypatch)


@pytest.fixture
def generation(tmp_path, monkeypatch):
    from quiblet_fixtures.generation import build_generation

    return build_generation(tmp_path, monkeypatch)
