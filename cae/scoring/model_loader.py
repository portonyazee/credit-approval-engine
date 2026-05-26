"""LightGBM model registry loader.

Spec reference: tech-spec.md section 3.6 (Model Loading) and 3.8 (Model Registry).

The loader is a process-wide singleton. On startup the application calls
:func:`get_model_loader().load_active()` which:

* Resolves ``MODEL_REGISTRY_PATH/active/`` to a concrete version directory.
* Reads ``feature_schema.json`` and verifies its feature names match
  :data:`cae.scoring.feature_order.ACTIVE_FEATURE_NAMES`. A mismatch is a
  :class:`ModelLoadException` so the readiness probe fails closed.
* Loads ``model.pkl`` and ``explainer.pkl`` via :mod:`joblib`.
* Reads ``metrics.json`` so the audit log can record artefact metadata.

The result is cached in memory; live model swaps are implemented as
container restarts (spec 3.6 *single-version active*).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import shap

from cae.core.config import Settings, get_settings
from cae.core.exceptions import ModelLoadException
from cae.core.logging import get_logger
from cae.scoring.feature_order import ACTIVE_FEATURE_NAMES

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Loaded artefact bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """In-memory bundle returned by :class:`ModelLoader`."""

    version: str
    booster: lgb.Booster
    explainer: shap.TreeExplainer
    feature_names: tuple[str, ...]
    metrics: dict[str, Any]
    loaded_at: datetime
    artefact_path: Path


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class ModelLoader:
    """Process-wide singleton wrapping the active model artefacts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.RLock()
        self._loaded: LoadedModel | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def active(self) -> LoadedModel | None:
        return self._loaded

    @property
    def is_ready(self) -> bool:
        return self._loaded is not None

    def load_active(self, *, force: bool = False) -> LoadedModel:
        """Load (or reload) the active model artefact set."""
        with self._lock:
            if self._loaded is not None and not force:
                return self._loaded
            self._loaded = self._load_from_disk()
            return self._loaded

    def reload(self) -> LoadedModel:
        return self.load_active(force=True)

    def clear(self) -> None:
        with self._lock:
            self._loaded = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_active_dir(self) -> Path:
        active = self._settings.model_active_path
        if not active.exists():
            raise ModelLoadException(
                f"Model registry pointer missing at {active}",
                details={"registry_path": str(self._settings.model_registry_path)},
            )
        # Follow symlink if present so version label can be derived.
        return active.resolve()

    def _load_from_disk(self) -> LoadedModel:
        active_dir = self._resolve_active_dir()
        logger.info("model_loading_started", path=str(active_dir))

        model_path = active_dir / "model.pkl"
        explainer_path = active_dir / "explainer.pkl"
        schema_path = active_dir / "feature_schema.json"
        metrics_path = active_dir / "metrics.json"

        for required in (model_path, explainer_path, schema_path):
            if not required.exists():
                raise ModelLoadException(
                    f"Missing model artefact: {required.name}",
                    details={"path": str(active_dir)},
                )

        # Validate feature schema parity with the codebase before paying
        # the load cost (cheaper to fail fast).
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        schema_features = tuple(schema.get("feature_names") or ())
        if schema_features != ACTIVE_FEATURE_NAMES:
            raise ModelLoadException(
                "Feature schema mismatch between codebase and model artefact",
                details={
                    "codebase_count": len(ACTIVE_FEATURE_NAMES),
                    "artefact_count": len(schema_features),
                    "first_diff_index": _first_diff_index(
                        schema_features, ACTIVE_FEATURE_NAMES
                    ),
                },
            )

        try:
            booster: lgb.Booster = joblib.load(model_path)
            explainer: shap.TreeExplainer = joblib.load(explainer_path)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadException(
                "Failed to deserialise model artefact",
                details={"error": exc.__class__.__name__, "path": str(active_dir)},
            ) from exc

        metrics: dict[str, Any] = {}
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("model_metrics_corrupt_skipped", path=str(metrics_path))

        loaded = LoadedModel(
            version=schema.get("version_tag") or active_dir.name,
            booster=booster,
            explainer=explainer,
            feature_names=schema_features,
            metrics=metrics,
            loaded_at=datetime.now(tz=timezone.utc),
            artefact_path=active_dir,
        )
        logger.info(
            "model_loaded",
            version=loaded.version,
            n_features=len(loaded.feature_names),
            metrics=metrics,
        )
        return loaded


# ---------------------------------------------------------------------------
# Module singleton helpers
# ---------------------------------------------------------------------------


_loader_lock = threading.Lock()
_loader_instance: ModelLoader | None = None


def get_model_loader(settings: Settings | None = None) -> ModelLoader:
    """Return the process-wide :class:`ModelLoader`. Idempotent."""
    global _loader_instance
    with _loader_lock:
        if _loader_instance is None:
            _loader_instance = ModelLoader(settings)
        return _loader_instance


def reset_model_loader() -> None:
    """Test helper to drop the singleton."""
    global _loader_instance
    with _loader_lock:
        _loader_instance = None


def _first_diff_index(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


__all__ = [
    "LoadedModel",
    "ModelLoader",
    "get_model_loader",
    "reset_model_loader",
]
