from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

@dataclass(slots=True)
class ModelMetadata:
    model_id: str
    version: str = "0"
    config: dict[str, Any] | None = None
    checkpoint: str | None = None
    checkpoint_sha256: str | None = None
    device: str | None = None
    registered_at: str = ""
    initialized_at: str | None = None
    last_execution_at: str | None = None
    health: str = "unknown"

    def __post_init__(self):
        if not self.model_id.strip() or not self.version.strip():
            raise ValueError("model_id and version must be non-empty")
        if not self.registered_at:
            self.registered_at = datetime.now(timezone.utc).isoformat()
        if self.config is None:
            self.config = {}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
