"""Declarative checkpoint selection, independent of GPU libraries and scoring."""
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/lsf_confirm.yaml"


class _UniqueKeys(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep)
        if len(values) != len(node.value):
            raise ValueError(f"duplicate YAML key near {node.start_mark}")
        return values


def _load(path):
    obj = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeys)
    if not isinstance(obj, dict):
        raise ValueError(f"expected mapping in {path}")
    return obj


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    adapter: str
    gpus: int
    dtype: str = "bfloat16"

    def __post_init__(self):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model_id):
            raise ValueError("expected a Hub model ID")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("model revision must be a full commit SHA")
        if self.adapter not in {"huggingface", "mistral"}:
            raise ValueError(f"unsupported adapter {self.adapter}")
        if self.dtype != "bfloat16" or type(self.gpus) is not int or self.gpus not in (1, 2, 8):
            raise ValueError("expected one, two or eight BF16 GPUs")


@dataclass(frozen=True)
class Suite:
    primary: str
    replicas: tuple[str, ...]
    models: dict[str, ModelSpec]

    @property
    def keys(self):
        return (self.primary, *self.replicas)

    def manifest(self):
        return dict(primary=self.primary, replicas=list(self.replicas),
                    models={key: asdict(self.models[key]) for key in self.keys})


def load_suite(path=DEFAULT_CONFIG):
    from direct_followup import MODELS
    from lsf_confirm_data import CONFIG

    path = Path(path)
    cfg = _load(path)
    registry = _load(path.parent / cfg.pop("registry"))
    primary = cfg.pop("primary_model")
    replicas = cfg.pop("replication_models")
    expected = dict(experiment="lsf-confirmatory-v1", seed=CONFIG["seed"], blocks=CONFIG["blocks"],
                    bootstrap_seed=CONFIG["bootstrap_seed"], bootstrap_draws=CONFIG["draws"],
                    execution=dict(sequential=True, resume=True, independent_gates=True))
    if cfg != expected or primary != "qwen32" or not isinstance(replicas, list):
        raise ValueError("changed LSF protocol or primary model")
    if set(registry) != {"models"}:
        raise ValueError("expected a models registry")
    models = {}
    for key, item in registry["models"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", key) or key in ("shared", "comparison"):
            raise ValueError(f"invalid model key {key!r}")
        spec = ModelSpec(**item)
        if key in MODELS and (spec.model_id, spec.revision) != MODELS[key]:
            raise ValueError(f"{key} must match the historical checkpoint")
        if key == primary and (spec.gpus != 1 or spec.adapter != "huggingface"):
            raise ValueError("changed primary model adapter or placement")
        models[key] = spec
    keys = [primary, *replicas]
    if len(set(keys)) != len(keys) or not set(keys) <= models.keys():
        raise ValueError("unknown or repeated model key")
    if len({(models[k].model_id, models[k].revision) for k in keys}) != len(keys):
        raise ValueError("repeated checkpoint in suite")
    return Suite(primary, tuple(replicas), models)


def binding(key, spec, shared_hash):
    """The model manifests bind raw IDs to a checkpoint and a particular shared design."""
    return dict(key=key, model=asdict(spec), shared=shared_hash)
