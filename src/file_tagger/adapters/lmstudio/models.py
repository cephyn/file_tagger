from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LMStudioModel(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    key: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    type: Literal["llm", "embedding", "decision"]
    size_bytes: int | None = Field(default=None, ge=0)
    max_context_length: int | None = Field(default=None, gt=0)
    quantization: str | None = None
    capabilities: tuple[str, ...] = ()
    loaded_instances: Any = ()
    format: str | None = None
    variant: str | None = None
    dimensions: int | None = Field(default=None, gt=0)

    @property
    def loaded_instance_ids(self) -> tuple[str, ...]:
        identifiers: list[str] = []
        seen: set[str] = set()

        def visit(entry: Any) -> None:
            if isinstance(entry, Mapping):
                for field in ("id", "instance_id"):
                    value = entry.get(field)
                    if isinstance(value, str) and value.strip():
                        identifier = value.strip()
                        if identifier not in seen:
                            seen.add(identifier)
                            identifiers.append(identifier)
                        return
                for value in entry.values():
                    if isinstance(value, (Mapping, list, tuple)):
                        visit(value)
                return
            if isinstance(entry, Sequence) and not isinstance(
                entry, (str, bytes, bytearray)
            ):
                for value in entry:
                    visit(value)

        visit(self.loaded_instances)
        return tuple(identifiers)

    @property
    def loaded(self) -> bool:
        if isinstance(self.loaded_instances, int):
            return self.loaded_instances > 0
        if isinstance(self.loaded_instances, (tuple, list)):
            return bool(self.loaded_instances)
        if isinstance(self.loaded_instances, dict):
            return bool(self.loaded_instances)
        return bool(self.loaded_instances)
