"""Explicit registry for instantiated torch modules."""

from __future__ import annotations

from collections.abc import Iterator
from torch import nn


class ModelRegistry:
    """Stores named model instances without loading or downloading artifacts."""

    def __init__(self) -> None:
        self._models: dict[str, nn.Module] = {}

    def register(self, name: str, model: nn.Module, *, replace: bool = False) -> None:
        if not name or not name.strip():
            raise ValueError("model name must be a non-empty string")
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instance of torch.nn.Module")
        if name in self._models and not replace:
            raise KeyError(f"model already registered: {name}")
        self._models[name] = model

    def get(self, name: str) -> nn.Module:
        try:
            return self._models[name]
        except KeyError as exc:
            raise KeyError(f"unknown model: {name}") from exc

    def remove(self, name: str) -> nn.Module:
        try:
            return self._models.pop(name)
        except KeyError as exc:
            raise KeyError(f"unknown model: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
