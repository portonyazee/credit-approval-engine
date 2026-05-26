"""Rule engine: loads ``definitions.yaml`` and runs the evaluators.

Spec reference: tech-spec.md section 3.4.

* **Startup parsing** - YAML is parsed once into an immutable ``RuleConfig``.
* **Sequential short-circuiting** - evaluators run in declared order; the
  first ``hard_reject`` failure stops execution and remaining rules are
  reported as ``skipped`` in the audit payload.
* **Hot reload** - :class:`RuleEngine` exposes ``start_hot_reload()`` which
  watches the YAML file via :mod:`watchfiles`. Invalid YAML is rejected and
  the previous config remains active.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from cae.core.logging import get_logger
from cae.rules.contracts import (
    RuleContext,
    RuleEvalResult,
    RuleEvaluator,
    RuleExecutionReport,
)
from cae.rules.evaluators import EVALUATOR_REGISTRY
from cae.schemas.credit import CreditApplyRequest

logger = get_logger(__name__)

DEFAULT_DEFINITIONS_PATH = Path(__file__).parent / "definitions.yaml"


# ---------------------------------------------------------------------------
# Config schema (validates the YAML)
# ---------------------------------------------------------------------------


class RuleDefinition(BaseModel):
    id: str
    name: str
    framework: str = "Hard Policy"
    evaluator: str
    severity: str = "hard_reject"
    reason_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class RuleConfig(BaseModel):
    version: str
    rules: list[RuleDefinition]


@dataclass(frozen=True, slots=True)
class _ResolvedRule:
    """Definition + bound evaluator instance, ready for execution."""

    definition: RuleDefinition
    evaluator: RuleEvaluator


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _resolve_rules(config: RuleConfig) -> list[_ResolvedRule]:
    resolved: list[_ResolvedRule] = []
    for rule in config.rules:
        if not rule.enabled:
            logger.info("rule_disabled_skipped", rule_id=rule.id)
            continue
        evaluator = EVALUATOR_REGISTRY.get(rule.evaluator)
        if evaluator is None:
            raise ValueError(
                f"Rule {rule.id!r} references unknown evaluator {rule.evaluator!r}; "
                f"check cae.rules.evaluators.EVALUATOR_REGISTRY"
            )
        if getattr(evaluator, "rule_id", None) != rule.id:
            logger.warning(
                "rule_id_mismatch",
                yaml_rule_id=rule.id,
                evaluator_rule_id=getattr(evaluator, "rule_id", None),
                evaluator=rule.evaluator,
            )
        resolved.append(_ResolvedRule(definition=rule, evaluator=evaluator))
    return resolved


def load_rule_config(path: Path | None = None) -> RuleConfig:
    """Parse + validate the YAML definition file."""
    p = path or DEFAULT_DEFINITIONS_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    try:
        return RuleConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid rules YAML at {p}: {exc}") from exc


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class RuleEngine:
    """Async rule executor with hot-reload support."""

    def __init__(
        self,
        config: RuleConfig,
        *,
        definitions_path: Path = DEFAULT_DEFINITIONS_PATH,
    ) -> None:
        self._config = config
        self._resolved = _resolve_rules(config)
        self._lock = asyncio.Lock()
        self._definitions_path = definitions_path
        self._watch_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> "RuleEngine":
        cfg_path = path or DEFAULT_DEFINITIONS_PATH
        return cls(load_rule_config(cfg_path), definitions_path=cfg_path)

    @property
    def config_version(self) -> str:
        return self._config.version

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(r.definition.id for r in self._resolved)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute(
        self, request: CreditApplyRequest, ctx: RuleContext
    ) -> RuleExecutionReport:
        """Run rules sequentially with hard-reject short-circuiting."""
        async with self._lock:
            resolved_snapshot = list(self._resolved)
            version_snapshot = self._config.version

        results: list[RuleEvalResult] = []
        short_circuit = False

        for resolved in resolved_snapshot:
            definition = resolved.definition

            if short_circuit:
                results.append(
                    RuleEvalResult(
                        rule_id=definition.id,
                        rule_name=definition.name,
                        framework=definition.framework,
                        severity=definition.severity,
                        passed=False,
                        skipped=True,
                        reason_id=None,
                        details={"reason": "short_circuited_after_prior_hard_reject"},
                    )
                )
                continue

            try:
                result = await resolved.evaluator.evaluate(
                    request, ctx, definition.params
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "rule_evaluator_error",
                    rule_id=definition.id,
                    evaluator=definition.evaluator,
                )
                # Spec 1.5 (failure modes): rule errors are non-fatal but must
                # surface in the audit log. Treat as "passed=False, skipped"
                # so the pipeline keeps moving but marks the issue.
                result = RuleEvalResult(
                    rule_id=definition.id,
                    rule_name=definition.name,
                    framework=definition.framework,
                    severity=definition.severity,
                    passed=False,
                    skipped=True,
                    reason_id="EVALUATOR_ERROR",
                    details={"error": exc.__class__.__name__, "message": str(exc)},
                )
            else:
                # Backfill metadata from definition so audit log carries
                # framework/severity even if the evaluator omitted them.
                if not result.rule_name:
                    result = result.model_copy(
                        update={"rule_name": definition.name}
                    )
                result = result.model_copy(
                    update={
                        "framework": definition.framework,
                        "severity": definition.severity,
                    }
                )

            results.append(result)

            if (
                not result.passed
                and not result.skipped
                and definition.severity == "hard_reject"
            ):
                short_circuit = True

        return RuleExecutionReport(results=results, config_version=version_snapshot)

    # ------------------------------------------------------------------
    # Hot reload
    # ------------------------------------------------------------------

    async def reload(self, path: Path | None = None) -> str:
        """Manually reload the YAML config. Returns the new version string."""
        target = path or self._definitions_path
        new_config = load_rule_config(target)
        new_resolved = _resolve_rules(new_config)
        async with self._lock:
            old_version = self._config.version
            self._config = new_config
            self._resolved = new_resolved
            self._definitions_path = target
        logger.info(
            "rules_reloaded",
            old_version=old_version,
            new_version=new_config.version,
            path=str(target),
        )
        return new_config.version

    async def start_hot_reload(self) -> None:
        """Spawn a background task that watches the YAML file for edits.

        Validation errors are logged but do NOT replace the active config -
        the engine keeps serving the last good version (spec 3.4).
        """
        if self._watch_task is not None and not self._watch_task.done():
            return

        async def _watcher() -> None:
            try:
                from watchfiles import awatch
            except ImportError:  # pragma: no cover
                logger.warning("watchfiles_not_installed_hot_reload_disabled")
                return

            target = self._definitions_path
            logger.info("rules_hot_reload_started", path=str(target))
            async for changes in awatch(target):
                logger.info("rules_yaml_change_detected", changes=str(changes))
                try:
                    await self.reload(target)
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "rules_reload_failed_keeping_previous_config",
                        error=str(exc),
                    )

        loop = asyncio.get_running_loop()
        self._watch_task = loop.create_task(_watcher(), name="rules-hot-reload")

    async def stop_hot_reload(self) -> None:
        if self._watch_task is None:
            return
        self._watch_task.cancel()
        try:
            await self._watch_task
        except (asyncio.CancelledError, Exception):
            pass
        self._watch_task = None


__all__ = [
    "DEFAULT_DEFINITIONS_PATH",
    "RuleConfig",
    "RuleDefinition",
    "RuleEngine",
    "load_rule_config",
]
