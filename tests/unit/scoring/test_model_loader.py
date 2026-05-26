"""Tests for ``cae.scoring.model_loader``."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from unittest.mock import patch

import pytest

from cae.core.exceptions import ModelLoadException
from cae.scoring.feature_order import ACTIVE_FEATURE_NAMES
from cae.scoring.model_loader import ModelLoader, get_model_loader, reset_model_loader


@pytest.fixture(autouse=True)
def _reset_singleton():
    reset_model_loader()
    yield
    reset_model_loader()


def test_loader_loads_active_stub_model():
    """The stub model trained by scripts/train_stub_model.py is loadable."""
    loader = get_model_loader()
    model = loader.load_active()
    assert model.version  # non-empty
    assert len(model.feature_names) == len(ACTIVE_FEATURE_NAMES)
    assert model.feature_names == ACTIVE_FEATURE_NAMES
    assert model.metrics  # metrics.json was loaded
    # Booster has a predict method.
    assert hasattr(model.booster, "predict")


def test_loader_caches_until_reload():
    loader = get_model_loader()
    first = loader.load_active()
    second = loader.load_active()
    assert first is second  # same singleton until reload()

    third = loader.reload()
    assert third is not first
    assert third.version == first.version


def test_loader_missing_active_dir_raises(tmp_path: Path):
    """Pointing at an empty registry raises ModelLoadException."""
    from cae.core.config import Settings

    fake_settings = Settings.model_construct(
        app_env="development",
        log_level="INFO",
        db_app_dsn=None,  # type: ignore[arg-type]
        db_features_dsn=None,  # type: ignore[arg-type]
        redis_url=None,  # type: ignore[arg-type]
        jwt_signing_key=None,  # type: ignore[arg-type]
        nik_hash_pepper=None,  # type: ignore[arg-type]
        slik_base_url=None,  # type: ignore[arg-type]
        slik_api_key=None,  # type: ignore[arg-type]
        model_registry_path=tmp_path / "models",
        model_active_symlink="active",
    )
    loader = ModelLoader(fake_settings)
    with pytest.raises(ModelLoadException) as excinfo:
        loader.load_active()
    assert "pointer missing" in str(excinfo.value).lower() or "missing" in str(excinfo.value).lower()


def test_loader_feature_schema_mismatch_fails_closed(tmp_path: Path):
    """Schema with different feature ordering must trigger ModelLoadException."""
    active_dir = tmp_path / "models" / "active"
    active_dir.mkdir(parents=True)

    # Garbage but valid json/pickle so the schema check is the real failure.
    (active_dir / "model.pkl").write_bytes(pickle.dumps({"placeholder": True}))
    (active_dir / "explainer.pkl").write_bytes(pickle.dumps({"placeholder": True}))
    (active_dir / "feature_schema.json").write_text(
        json.dumps(
            {
                "feature_names": ["wrong_feature_one", "wrong_feature_two"],
                "n_features": 2,
            }
        )
    )

    from cae.core.config import Settings

    fake_settings = Settings.model_construct(
        app_env="development",
        log_level="INFO",
        db_app_dsn=None,  # type: ignore[arg-type]
        db_features_dsn=None,  # type: ignore[arg-type]
        redis_url=None,  # type: ignore[arg-type]
        jwt_signing_key=None,  # type: ignore[arg-type]
        nik_hash_pepper=None,  # type: ignore[arg-type]
        slik_base_url=None,  # type: ignore[arg-type]
        slik_api_key=None,  # type: ignore[arg-type]
        model_registry_path=tmp_path / "models",
        model_active_symlink="active",
    )
    loader = ModelLoader(fake_settings)
    with pytest.raises(ModelLoadException) as excinfo:
        loader.load_active()
    assert "mismatch" in str(excinfo.value).lower()
