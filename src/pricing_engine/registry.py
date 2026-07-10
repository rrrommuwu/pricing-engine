"""A minimal but real model registry backed by the local filesystem.

Each registered model gets a monotonically increasing integer version, its serialized
artifact, and a metadata record (metrics, params, created_at, git-free content hash). A
named alias ("production") can be pointed at a version, so serving can always resolve
"the current production model" without hardcoding a version. This is the same shape as a
hosted registry (MLflow, SageMaker Model Registry), kept dependency-light so it runs
anywhere.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

from .config import settings
from .demand_model import DemandModel


@dataclass
class ModelVersion:
    version: int
    created_at: str
    metrics: dict
    params: dict
    artifact_path: str
    content_hash: str


class ModelRegistry:
    def __init__(self, root: str | None = None):
        self.root = Path(root or settings.registry_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"
        if not self._index_path.exists():
            self._write_index({"versions": [], "aliases": {}})

    def _read_index(self) -> dict:
        return json.loads(self._index_path.read_text())

    def _write_index(self, data: dict) -> None:
        self._index_path.write_text(json.dumps(data, indent=2))

    def register(self, model: DemandModel, metrics: dict, params: dict) -> ModelVersion:
        index = self._read_index()
        version = len(index["versions"]) + 1
        artifact_path = self.root / f"model_v{version}.joblib"
        joblib.dump(model, artifact_path)
        content_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()[:16]
        mv = ModelVersion(
            version=version,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            metrics=metrics,
            params=params,
            artifact_path=str(artifact_path),
            content_hash=content_hash,
        )
        index["versions"].append(asdict(mv))
        self._write_index(index)
        return mv

    def promote(self, version: int, alias: str = "production") -> None:
        index = self._read_index()
        known = {v["version"] for v in index["versions"]}
        if version not in known:
            raise ValueError(f"version {version} is not registered")
        index["aliases"][alias] = version
        self._write_index(index)

    def resolve(self, alias: str = "production") -> int | None:
        return self._read_index()["aliases"].get(alias)

    def load(self, version: int | None = None, alias: str = "production") -> DemandModel:
        index = self._read_index()
        if version is None:
            version = index["aliases"].get(alias)
            if version is None:
                raise ValueError(f"no model promoted to alias '{alias}'")
        record = next((v for v in index["versions"] if v["version"] == version), None)
        if record is None:
            raise ValueError(f"version {version} not found")
        return joblib.load(record["artifact_path"])

    def list_versions(self) -> list[dict]:
        return self._read_index()["versions"]
