from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..adapters.lmstudio.models import LMStudioModel
from ..domain.contracts import LMStudioReadiness, ModelProfile
from ..domain.errors import (
    LMStudioAuthenticationError,
    LMStudioTimeoutError,
    LMStudioUnavailableError,
    ModelIncompatibleError,
    ModelMissingError,
)
from ..domain.readiness import (
    LocalModelChoice,
    ReadinessReport,
    RequiredModels,
    ROLE_FEATURES,
    SUPPORTED_EMBEDDING_DIMENSIONS,
)
from ..adapters.lmstudio.urls import DEFAULT_LM_STUDIO_BASE_URL
from ..persistence.models import ModelProfileRecord
from .benchmarks import BenchmarkResult, run_model_benchmark
from .benchmarks import ReadinessReuseCache


class LMStudioReadinessService:
    def __init__(
        self,
        gateway: Any,
        *,
        session: Session | None = None,
        reuse_cache: ReadinessReuseCache | None = None,
        provider_generation: int = 0,
        selections_generation: int = 0,
    ) -> None:
        self.gateway = gateway
        self.session = session
        self.reuse_cache = reuse_cache
        self.provider_generation = provider_generation
        self.selections_generation = selections_generation

    @staticmethod
    def _base_url(gateway: Any) -> str:
        base_url = getattr(gateway, "base_url", None)
        return (
            base_url
            if isinstance(base_url, str) and base_url
            else DEFAULT_LM_STUDIO_BASE_URL
        )

    @staticmethod
    def _blocked_features(roles: set[str]) -> tuple[str, ...]:
        features = {
            feature
            for role in roles
            for feature in ROLE_FEATURES.get(role, ())
        }
        return tuple(sorted(features))

    @staticmethod
    def _profile_digest(
        catalog: LMStudioModel,
        role: str,
        dimensions: int | None,
    ) -> str:
        identity = (
            catalog.type,
            catalog.key,
            catalog.quantization or "",
            catalog.size_bytes or 0,
            catalog.format or "",
            catalog.variant or "",
            dimensions or 0,
            role,
        )
        canonical = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"

    @staticmethod
    def _catalog_choice(model: LMStudioModel) -> LocalModelChoice:
        role = {
            "llm": "generation",
            "embedding": "embedding",
            "decision": "decision",
        }[model.type]
        return LocalModelChoice(
            role=role,
            model=model.key,
            display_name=model.display_name,
            loaded=model.loaded,
        )

    def _available_choices(
        self,
        catalog: tuple[LMStudioModel, ...],
    ) -> dict[str, list[LMStudioModel]]:
        choices: dict[str, list[LMStudioModel]] = {
            "generation": [],
            "decision": [],
            "embedding": [],
        }
        for model in catalog:
            role = {
                "llm": "generation",
                "embedding": "embedding",
                "decision": "decision",
            }.get(model.type)
            if role is not None:
                choices[role].append(model)
        for role in choices:
            choices[role].sort(key=lambda item: item.key.lower())
        return choices

    async def check(
        self,
        selections: Mapping[str, str | None],
        *,
        slow_threshold_ms: float = 10_000,
    ) -> ReadinessReport:
        base_url = self._base_url(self.gateway)
        blocked_model_roles: set[str] = set()
        missing_roles: set[str] = set()
        missing_models: list[str] = []
        incompatible_models: list[str] = []
        instructions: list[str] = []
        warnings: list[str] = []
        errors: list[str] = []
        profiles: list[ModelProfile] = []
        benchmarks: list[BenchmarkResult] = []

        try:
            catalog_result = await self.gateway.list_models()
        except (
            LMStudioUnavailableError,
            LMStudioTimeoutError,
            LMStudioAuthenticationError,
        ) as exc:
            lmstudio = LMStudioReadiness(
                available=False,
                base_url=base_url,
                missing_roles=("embedding", "decision", "generation"),
                missing_models=(),
                incompatible_models=(),
                errors=(str(exc),),
            )
            blocked_model_roles.update({"embedding", "decision", "generation"})
            instructions.append(
                "Start LM Studio 0.4.0 or newer and start its local API server."
            )
            return ReadinessReport(
                ready=False,
                provider="lmstudio",
                blocked_roles=self._blocked_features(blocked_model_roles),
                blocked_model_roles=tuple(sorted(blocked_model_roles)),
                instructions=tuple(dict.fromkeys(instructions)),
                warnings=(),
                errors=(str(exc),),
                profiles=(),
                benchmarks=(),
                lm_studio=lmstudio,
                available_models=(),
                selected_models=RequiredModels(),
            )
        except Exception:
            lmstudio = LMStudioReadiness(
                available=False,
                base_url=base_url,
                missing_roles=("embedding", "decision", "generation"),
                missing_models=(),
                incompatible_models=(),
                errors=("LM Studio catalog discovery failed.",),
            )
            blocked_model_roles.update({"embedding", "decision", "generation"})
            instructions.append(
                "Start LM Studio 0.4.0 or newer and start its local API server."
            )
            return ReadinessReport(
                ready=False,
                provider="lmstudio",
                blocked_roles=self._blocked_features(blocked_model_roles),
                blocked_model_roles=tuple(sorted(blocked_model_roles)),
                instructions=tuple(dict.fromkeys(instructions)),
                warnings=(),
                errors=("LM Studio catalog discovery failed.",),
                profiles=(),
                benchmarks=(),
                lm_studio=lmstudio,
                available_models=(),
                selected_models=RequiredModels(),
            )

        catalog: tuple[LMStudioModel, ...] = tuple(
            item
            for item in catalog_result
            if isinstance(item, LMStudioModel)
        )
        choices = self._available_choices(catalog)
        available_models = tuple(
            self._catalog_choice(model)
            for role in ("generation", "embedding", "decision")
            for model in choices[role]
        )

        selected_values: dict[str, str | None] = {
            "generation": None,
            "decision": None,
            "embedding": None,
        }

        for role in ("generation", "decision", "embedding"):
            embedding_failures_start = (
                len(missing_models),
                len(incompatible_models),
                len(errors),
                len(instructions),
            )
            role_choices = choices[role]
            if not role_choices:
                blocked_model_roles.add(role)
                missing_roles.add(role)
                instructions.append(
                    f"No compatible LM Studio {role} model is installed."
                )
                continue

            saved = selections.get(role)
            if isinstance(saved, str) and saved.strip():
                saved = saved.strip()
                selected_catalog = next(
                    (item for item in role_choices if item.key == saved),
                    None,
                )
                if selected_catalog is None:
                    saved_role = next(
                        (
                            candidate_role
                            for candidate_role, candidate_models in choices.items()
                            if candidate_role != role
                            and any(item.key == saved for item in candidate_models)
                        ),
                        None,
                    )
                    if saved_role is not None:
                        selected_catalog = role_choices[0]
                    else:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        missing_models.append(saved)
                        instructions.append(
                            f"Select an available LM Studio {role} model in Settings; "
                            f"the saved model {saved} is not installed."
                        )
                        continue
            else:
                selected_catalog = role_choices[0]

            selected_values[role] = selected_catalog.key

            if role == "embedding":
                embedding_candidates = [selected_catalog]
                embedding_candidates.extend(
                    candidate
                    for candidate in role_choices
                    if candidate.key != selected_catalog.key
                )
                successful_profile: ModelProfile | None = None
                attempted_incompatible: set[str] = set()
                for candidate in embedding_candidates:
                    try:
                        candidate_profile = await self.gateway.model_profile(
                            "embedding",
                            candidate.key,
                        )
                        embed_method = getattr(self.gateway, "embed", None)
                        if not callable(embed_method):
                            raise LMStudioUnavailableError(
                                "LM Studio embedding operation is unavailable."
                            )
                        reused_embedding = (
                            self.reuse_cache.lookup_by_model(
                                "embedding",
                                model=candidate.key,
                                provider_generation=self.provider_generation,
                                selections_generation=self.selections_generation,
                            )
                            if self.reuse_cache is not None
                            else None
                        )
                        if reused_embedding is not None:
                            probed_dimensions = reused_embedding.dimensions
                            if probed_dimensions in SUPPORTED_EMBEDDING_DIMENSIONS:
                                reused_profile_digest = self._profile_digest(
                                    candidate,
                                    "embedding",
                                    probed_dimensions,
                                )
                                if reused_embedding.digest == reused_profile_digest:
                                    successful_profile = candidate_profile.model_copy(
                                        update={
                                            "dimensions": probed_dimensions,
                                            "digest": reused_profile_digest,
                                        }
                                    )
                                    selected_values[role] = candidate.key
                                    blocked_model_roles.discard(role)
                                    missing_roles.discard(role)
                                    benchmarks.append(
                                        reused_embedding.model_copy(
                                            update={
                                                "detail": "reused successful readiness probe",
                                                "digest": reused_profile_digest,
                                            }
                                        )
                                    )
                                    break
                        probed = await embed_method(
                            candidate.key,
                            "File Tagger LM Studio embedding readiness probe.",
                            dimensions=candidate_profile.dimensions,
                        )
                    except ModelMissingError:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        missing_models.append(candidate.key)
                        instructions.append(
                            f"Select an available LM Studio {role} model in Settings."
                        )
                        continue
                    except ModelIncompatibleError as exc:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        incompatible_models.append(candidate.key)
                        errors.append(str(exc))
                        continue
                    except (
                        LMStudioUnavailableError,
                        LMStudioTimeoutError,
                        LMStudioAuthenticationError,
                    ) as exc:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        errors.append(str(exc))
                        continue
                    except Exception as exc:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        errors.append(
                            f"{exc.__class__.__name__}: embedding readiness probe failed."
                        )
                        continue

                    vectors = tuple(probed) if isinstance(probed, (tuple, list)) else ()
                    if len(vectors) != 1:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        errors.append(
                            "LM Studio returned an invalid embedding vector count."
                        )
                        continue
                    vector = vectors[0]
                    if not isinstance(vector, (tuple, list)):
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        errors.append(
                            "LM Studio returned an invalid embedding vector."
                        )
                        continue
                    values: list[float] = []
                    valid = True
                    for value in vector:
                        if (
                            isinstance(value, bool)
                            or not isinstance(value, (int, float))
                            or not math.isfinite(float(value))
                        ):
                            valid = False
                            break
                        values.append(float(value))
                    if not valid:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        errors.append(
                            "LM Studio returned a non-numeric or non-finite embedding vector."
                        )
                        continue
                    probed_dimensions = len(values)
                    if probed_dimensions not in SUPPORTED_EMBEDDING_DIMENSIONS:
                        blocked_model_roles.add(role)
                        missing_roles.add(role)
                        incompatible_models.append(candidate.key)
                        attempted_incompatible.add(candidate.key)
                        errors.append(
                            f"LM Studio embedding model returned unsupported dimensions "
                            f"{probed_dimensions}; expected 256, 512, or 768."
                        )
                        instructions.append(
                            "Select a different LM Studio embedding model with "
                            "256, 512, or 768 dimensions."
                        )
                        continue
                    successful_profile = candidate_profile.model_copy(
                        update={
                            "dimensions": probed_dimensions,
                            "digest": self._profile_digest(
                                candidate,
                                "embedding",
                                probed_dimensions,
                            ),
                        }
                    )
                    if self.reuse_cache is not None:
                        probe = BenchmarkResult(
                            role="embedding",
                            model=candidate.key,
                            elapsed_ms=0,
                            success=True,
                            digest=successful_profile.digest,
                            dimensions=probed_dimensions,
                        )
                        self.reuse_cache.publish(
                            probe,
                            provider_generation=self.provider_generation,
                            selections_generation=self.selections_generation,
                        )
                    selected_values[role] = candidate.key
                    blocked_model_roles.discard(role)
                    missing_roles.discard(role)
                    if role == "embedding":
                        (
                            missing_count,
                            incompatible_count,
                            errors_count,
                            instructions_count,
                        ) = embedding_failures_start
                        missing_models[:] = missing_models[:missing_count]
                        incompatible_models[:] = incompatible_models[
                            :incompatible_count
                        ]
                        errors[:] = errors[:errors_count]
                        instructions[:] = instructions[:instructions_count]
                    break

                if successful_profile is None:
                    continue
                profile = successful_profile
                profiles.append(profile)
                continue

            try:
                profile = await self.gateway.model_profile(role, selected_catalog.key)
            except ModelMissingError:
                blocked_model_roles.add(role)
                missing_roles.add(role)
                missing_models.append(selected_catalog.key)
                instructions.append(
                    f"Select an available LM Studio {role} model in Settings."
                )
                continue
            except ModelIncompatibleError as exc:
                blocked_model_roles.add(role)
                missing_roles.add(role)
                incompatible_models.append(selected_catalog.key)
                errors.append(str(exc))
                continue
            except (
                LMStudioUnavailableError,
                LMStudioTimeoutError,
                LMStudioAuthenticationError,
            ) as exc:
                blocked_model_roles.add(role)
                missing_roles.add(role)
                errors.append(str(exc))
                continue

            if profile.role != role or profile.model != selected_catalog.key:
                blocked_model_roles.add(role)
                missing_roles.add(role)
                incompatible_models.append(selected_catalog.key)
                errors.append(
                    f"LM Studio returned an incompatible {role} profile."
                )
                continue

            if role == "embedding":
                dimensions = profile.dimensions
                try:
                    embed_method = getattr(self.gateway, "embed", None)
                    if not callable(embed_method):
                        raise LMStudioUnavailableError(
                            "LM Studio embedding operation is unavailable."
                        )
                    probed = await embed_method(
                        selected_catalog.key,
                        "File Tagger LM Studio embedding readiness probe.",
                        dimensions=dimensions,
                    )
                except (
                    LMStudioUnavailableError,
                    LMStudioTimeoutError,
                    LMStudioAuthenticationError,
                ) as exc:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(str(exc))
                    continue
                except Exception as exc:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(
                        f"{exc.__class__.__name__}: embedding readiness probe failed."
                    )
                    continue

                vectors = tuple(probed) if isinstance(probed, (tuple, list)) else ()
                if len(vectors) != 1:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(
                        "LM Studio returned an invalid embedding vector count."
                    )
                    continue
                vector = vectors[0]
                if not isinstance(vector, (tuple, list)):
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(
                        "LM Studio returned an invalid embedding vector."
                    )
                    continue
                values: list[float] = []
                valid = True
                for value in vector:
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        valid = False
                        break
                    values.append(float(value))
                if not valid:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(
                        "LM Studio returned a non-numeric or non-finite embedding vector."
                    )
                    continue
                probed_dimensions = len(values)
                if probed_dimensions not in SUPPORTED_EMBEDDING_DIMENSIONS:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    incompatible_models.append(selected_catalog.key)
                    errors.append(
                        f"LM Studio embedding model returned unsupported dimensions "
                        f"{probed_dimensions}; expected 256, 512, or 768."
                    )
                    instructions.append(
                        "Select a different LM Studio embedding model with "
                        "256, 512, or 768 dimensions."
                    )
                    continue
                profile = profile.model_copy(
                    update={
                        "dimensions": probed_dimensions,
                        "digest": self._profile_digest(
                            selected_catalog,
                            "embedding",
                            probed_dimensions,
                        ),
                    }
                )

            profiles.append(profile)

            if role in ("generation", "decision"):
                reusable = (
                    self.reuse_cache.lookup(
                        role,
                        model=profile.model,
                        digest=profile.digest,
                        provider_generation=self.provider_generation,
                        selections_generation=self.selections_generation,
                    )
                    if self.reuse_cache is not None
                    else None
                )
                if reusable is not None:
                    benchmark = reusable
                else:
                    benchmark = await run_model_benchmark(
                        self.gateway,
                        profile,
                        slow_threshold_ms=slow_threshold_ms,
                        reuse_cache=self.reuse_cache,
                        provider_generation=self.provider_generation,
                        selections_generation=self.selections_generation,
                    )
                    if self.reuse_cache is not None:
                        if benchmark.success:
                            benchmark = self.reuse_cache.publish(
                                benchmark,
                                digest=profile.digest,
                                provider_generation=self.provider_generation,
                                selections_generation=self.selections_generation,
                                dimensions=profile.dimensions,
                            )
                        else:
                            self.reuse_cache.discard(
                                role,
                                model=profile.model,
                                digest=profile.digest,
                                provider_generation=self.provider_generation,
                                selections_generation=self.selections_generation,
                            )
                benchmarks.append(benchmark)
                if not benchmark.success:
                    blocked_model_roles.add(role)
                    missing_roles.add(role)
                    errors.append(
                        benchmark.detail
                        or f"LM Studio {role} readiness probe failed."
                    )
                elif benchmark.slow:
                    warnings.append(
                        f"{profile.role} benchmark for {profile.model} was slow "
                        f"({benchmark.elapsed_ms:.0f} ms)."
                    )

        lmstudio = LMStudioReadiness(
            available=True,
            base_url=base_url,
            missing_roles=tuple(sorted(missing_roles)),
            missing_models=tuple(sorted(set(missing_models))),
            incompatible_models=tuple(sorted(set(incompatible_models))),
            errors=tuple(dict.fromkeys(errors)),
        )

        if self.session is not None:
            self._persist_profiles(profiles, benchmarks)

        return ReadinessReport(
            ready=not blocked_model_roles and not errors,
            provider="lmstudio",
            blocked_roles=self._blocked_features(blocked_model_roles),
            blocked_model_roles=tuple(sorted(blocked_model_roles)),
            instructions=tuple(dict.fromkeys(instructions)),
            warnings=tuple(warnings),
            errors=tuple(dict.fromkeys(errors)),
            profiles=tuple(profiles),
            benchmarks=tuple(benchmarks),
            lm_studio=lmstudio,
            available_models=available_models,
            selected_models=RequiredModels.model_validate(selected_values),
        )

    def _persist_profiles(
        self,
        profiles: list[ModelProfile],
        benchmarks: list[BenchmarkResult],
    ) -> None:
        if self.session is None:
            return
        benchmark_by_model = {
            (result.role, result.model): result for result in benchmarks
        }
        for profile in profiles:
            record = self.session.scalar(
                select(ModelProfileRecord).where(
                    ModelProfileRecord.role == profile.role,
                    ModelProfileRecord.model == profile.model,
                    ModelProfileRecord.digest == profile.digest,
                    ModelProfileRecord.dimensions == profile.dimensions,
                )
            )
            benchmark = benchmark_by_model.get((profile.role, profile.model))
            benchmark_data: Mapping[str, Any] = (
                benchmark.model_dump(mode="json") if benchmark else {}
            )
            index_version = (
                f"{profile.model}@{profile.digest}:{profile.dimensions}"
                if profile.role == "embedding"
                else f"{profile.model}@{profile.digest}"
            )
            if record is None:
                record = ModelProfileRecord(
                    role=profile.role,
                    model=profile.model,
                    digest=profile.digest,
                    dimensions=profile.dimensions,
                    context_length=profile.context_length,
                    index_version=index_version,
                    capabilities=list(profile.capabilities),
                    benchmark_data=dict(benchmark_data),
                )
                self.session.add(record)
            else:
                record.context_length = profile.context_length
                record.index_version = index_version
                record.capabilities = list(profile.capabilities)
                record.benchmark_data = dict(benchmark_data)
        self.session.flush()
