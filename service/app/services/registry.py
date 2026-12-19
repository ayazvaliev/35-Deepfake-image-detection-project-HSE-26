from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Annotated, cast

from fastapi import Depends, Request

from app.services.inference import Predictor


@dataclass(frozen=True)
class ModelEntry:
    predictor: Predictor | None
    threshold: float
    architecture: str = "ResNet-18"

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Model threshold must be finite and between 0 and 1")
        if not self.architecture.strip():
            raise ValueError("Model architecture must be nonempty")


class ModelRegistry:
    def __init__(self, entries: Mapping[str, ModelEntry], default_version: str) -> None:
        self._entries: dict[str, ModelEntry] = {}
        for version, entry in entries.items():
            self.register(version, entry)
        if default_version not in self._entries:
            raise ValueError("The default model must be registered")
        self.default_version = default_version

    @property
    def default(self) -> ModelEntry:
        return self._entries[self.default_version]

    def register(self, version: str, entry: ModelEntry) -> None:
        if not version.strip() or len(version) > 100:
            raise ValueError("Model version must contain between 1 and 100 characters")
        if version in self._entries:
            raise ValueError("The model version is already registered")
        self._entries[version] = entry

    def resolve(self, version: str | None = None) -> tuple[str, ModelEntry] | None:
        selected = self.default_version if version is None else version
        entry = self._entries.get(selected)
        return None if entry is None else (selected, entry)

    def items(self) -> list[tuple[str, ModelEntry]]:
        versions = [self.default_version, *sorted(set(self._entries) - {self.default_version})]
        return [(version, self._entries[version]) for version in versions]


def get_model_registry(request: Request) -> ModelRegistry:
    return cast(ModelRegistry, request.app.state.model_registry)


ModelRegistryDep = Annotated[ModelRegistry, Depends(get_model_registry)]
