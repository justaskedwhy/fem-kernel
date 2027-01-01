"""Base classes of the generated models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, PrivateAttr


class _Model(BaseModel):
    def to_json(self) -> dict[str, Any]:
        """As JSON data, without the fields that were not given."""
        return self.model_dump(mode="json", by_alias=True, exclude_unset=True)


class Closed(_Model):
    """A type that refuses unknown keys: they are almost always typing errors."""

    model_config = ConfigDict(strict=True, extra="forbid", populate_by_name=True)


class Open(_Model):
    """A type that keeps unknown keys, such as fields of a newer minor version."""

    model_config = ConfigDict(strict=True, extra="allow", populate_by_name=True)


class StepResult(Closed):
    """What a time step answers (D-101, D-103)."""

    status: Literal["accepted", "rejected", "stop"]
    dt_next: float | None = None
    dt_taken: float | None = None
    reason: str | None = None
    _keep_step: bool = PrivateAttr(default=True)

    @property
    def keep_step(self) -> bool:
        """False for a stop at the state that the step began with."""
        return self._keep_step
