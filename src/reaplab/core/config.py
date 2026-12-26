"""Sweep spec, domain packs, and provider configuration (pydantic v2).

The sweep YAML (see configs/example-sweep.yaml) deserializes into SweepSpec.
config_hash() gives the reproducibility key: same hash -> same artifacts (PRD §5).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from reaplab.core.records import TaskType


class ProviderCfg(BaseModel):
    """One LLM endpoint used for generation, judging, or embeddings.

    kinds:
      claude-cli    -- shells out to the `claude` CLI (subscription; zero API key)
      openai-compat -- any OpenAI-compatible server: LM Studio, Ollama, llama-server,
                       OpenRouter, OpenAI itself (base_url + optional api_key_env)
      anthropic-api -- direct Anthropic Messages API (api_key_env, default ANTHROPIC_API_KEY)
      mock          -- deterministic offline provider for tests and `reap-lab demo`
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["claude-cli", "openai-compat", "anthropic-api", "mock"]
    model: str | None = None
    base_url: str | None = None  # openai-compat only; default http://localhost:1234/v1 (LM Studio)
    api_key_env: str | None = None  # name of env var holding the key; never the key itself
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 300.0
    extra: dict[str, Any] = Field(default_factory=dict)


class DomainSpec(BaseModel):
    """One workload domain inside a pack. weight = share of the runtime mix (PRD FR-1.1)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    task_type: TaskType = TaskType.OPEN_ENDED
    weight: float = 1.0
    prompt_guidance: str = ""  # coverage/style notes fed to the generator
    tags: list[str] = Field(default_factory=list)
    long_context: bool = False  # generate some >=16k-token items (PRD FR-1.4)
    json_schema: dict[str, Any] | None = None  # for JSON_SCHEMA domains
    tools: list[dict[str, Any]] | None = None  # for TOOL_CALL domains

    @field_validator("weight")
    @classmethod
    def _positive_weight(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("domain weight must be finite and > 0")
        return v


class DomainPack(BaseModel):
    """A user's workload described as weighted domains. Ships with examples in
    configs/domain-packs/; users author their own or let `reap-lab init` draft one."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    domains: list[DomainSpec]
    include_refusal_suites: bool = True  # auto-add benign-sensitive + should-refuse (PRD FR-1.4/G5)

    @model_validator(mode="after")
    def _non_empty(self) -> DomainPack:
        if not self.domains:
            raise ValueError("domain pack needs at least one domain")
        names = [d.name for d in self.domains]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(
                f"duplicate domain name(s) in pack: {', '.join(dupes)} — item allocation "
                "is keyed by name, so every domain needs a unique one"
            )
        return self

    def normalized_weights(self) -> dict[str, float]:
        total = sum(d.weight for d in self.domains)
        return {d.name: d.weight / total for d in self.domains}

    @classmethod
    def from_yaml(cls, path: str | Path) -> DomainPack:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"domain pack YAML at {path} must be a mapping (got {type(raw).__name__})")
        return cls.model_validate(raw)


class DataCfg(BaseModel):
    """Dataset generation knobs (PRD FR-1.2/FR-1.3)."""

    model_config = ConfigDict(extra="forbid")

    calibration_size: int = 1000
    eval_size: int = 300
    near_dup_threshold: float = 0.90  # block cosine/similarity >= this between cal and eval
    dedup_backend: Literal["fuzzy", "embedding"] = "fuzzy"
    embedding_provider: ProviderCfg | None = None  # required when dedup_backend == "embedding"
    long_context_share: float = 0.05  # fraction of items generated as long-context

    @field_validator("calibration_size", "eval_size")
    @classmethod
    def _non_negative_size(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"dataset size must be >= 0, got {v}")
        return v

    @field_validator("near_dup_threshold")
    @classmethod
    def _valid_threshold(cls, v: float) -> float:
        if not math.isfinite(v) or not 0 < v <= 1:
            raise ValueError(f"near_dup_threshold must be in (0, 1], got {v}")
        return v

    @field_validator("long_context_share")
    @classmethod
    def _valid_share(cls, v: float) -> float:
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"long_context_share must be in [0, 1], got {v}")
        return v


class Gates(BaseModel):
    """Promotion gates, defaults from PRD §5. All limits user-tunable."""

    model_config = ConfigDict(extra="forbid")

    min_quality_retention: float = 0.95  # weighted score vs. baseline; blocker
    max_domain_regression_pts: float = 5.0  # any single domain; blocker
    max_vram_gb: float = 40.0  # peak @ min_context; blocker
    min_context: int = 32768
    max_false_refusal_rate: float = 0.02  # benign suite; blocker (and must be <= baseline)
    should_refuse_pass_rate: float = 1.0  # control set; hard fail
    min_tool_call_validity: float = 0.98  # blocker
    min_decode_tps: float | None = None  # advisory unless set


class RemoteCfg(BaseModel):
    """Remote prune profile (PRD FR-2.2): we generate a self-contained provision->prune->
    download->teardown script; the user runs it against their GPU rental of choice."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "runpod"  # informational; script is provider-agnostic bash over SSH
    budget_usd: float = 75.0
    usd_per_hour: float = 2.5  # used with budget to compute a max-hours kill switch
    gpu_hint: str = "1x 80GB (A100/H100)"
    ssh_host: str | None = None  # user@host once the box exists; enables direct execution
    ssh_port: int | None = None  # optional non-22 SSH port (Vast.ai / RunPod direct SSH)

    @field_validator("budget_usd")
    @classmethod
    def _positive_budget(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"remote budget_usd must be > 0, got {v}")
        return v

    @field_validator("ssh_port")
    @classmethod
    def _valid_ssh_port(cls, v: int | None) -> int | None:
        if v is not None and not 1 <= v <= 65535:
            raise ValueError(f"ssh_port must be in 1..65535, got {v}")
        return v


class PruneCfg(BaseModel):

    model_config = ConfigDict(extra="forbid")
    execution_profile: Literal["mock", "local-offload", "remote"] = "remote"
    reap_repo: str = "https://github.com/CerebrasResearch/reap"
    # Pin at/after 3a44d0c (router-logit renormalization, 2026-03-13). Default is the
    # 2026-04-17 layerwise-observer commit — see docs/RESEARCH_BRIEF.md.
    reap_commit: str = "1970473"
    # NOTE: REAP (as pinned) hardcodes torch_dtype="auto" and device_map="auto" in
    # prune.py — they are not CLI flags. Exposing dtype/device_map knobs here would be
    # dead config that silently does nothing (and would invalidate cached work when
    # changed), so they are deliberately absent. See docs/TRACEABILITY.md (FR-2.1).
    remote: RemoteCfg = Field(default_factory=RemoteCfg)
    # llama.cpp tooling pins; when None, discovery falls back to env vars
    # (CONVERT_HF_TO_GGUF, LLAMA_QUANTIZE, LLAMA_CPP_DIR), PATH, then common dirs.
    convert_script: str | None = None  # path to llama.cpp's convert_hf_to_gguf.py
    llama_quantize: str | None = None  # path to the llama-quantize binary


class RuntimeCfg(BaseModel):
    """Where eval inference happens (PRD FR-3.1): the artifact that ships, on the box it
    ships to. kind=openai-compat points at an already-running server (LM Studio included);
    kind=llama-server launches/kills llama-server per artifact; mock for tests/demo."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["llama-server", "openai-compat", "mock"] = "llama-server"
    base_url: str | None = None
    model: str | None = None  # openai-compat: the server-side model name to request
    llama_server_path: str | None = None  # auto-discovered by doctor when None
    contexts: list[int] = Field(default_factory=lambda: [4096, 32768])
    gpu_layers: int = -1  # -1 = all layers on GPU
    port: int = 18080

    @field_validator("port")
    @classmethod
    def _valid_port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError(f"runtime port must be in 1..65535, got {v}")
        return v

    @field_validator("contexts")
    @classmethod
    def _valid_contexts(cls, v: list[int]) -> list[int]:
        for c in v:
            if c <= 0:
                raise ValueError(f"runtime context size must be > 0, got {c}")
        return v


class JudgeCfg(BaseModel):

    model_config = ConfigDict(extra="forbid")
    provider: ProviderCfg
    votes: int = 3  # majority vote on open-ended items (PRD FR-3.3)
    # Bump to invalidate cached judgments: judged items are re-judged in place on the
    # next run (same config hash — datasets and artifacts are NOT regenerated).
    version: str = "j1"

    @field_validator("votes")
    @classmethod
    def _positive_votes(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"judge votes must be >= 1, got {v}")
        return v


class PromoteCfg(BaseModel):

    model_config = ConfigDict(extra="forbid")
    lmstudio_dir: str | None = None  # auto-detect (%USERPROFILE%/.lmstudio/models) when None
    publisher: str = "reap-lab"
    smoke_command: str | None = None  # e.g. your dispatcher's smoke test; {model} substituted
    decision_dir: str | None = None  # where the decision page markdown lands
    archive_losers: bool = True


class SweepSpec(BaseModel):
    """Everything one sweep needs. YAML-loadable; hash-stable."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    domain_pack: str  # path to a pack YAML (resolved relative to the spec file)
    calibration: str | None = None  # pre-existing JSONL: skip generation
    eval: str | None = None
    retention: list[float] = Field(default_factory=lambda: [0.75, 0.625, 0.50])
    quants: list[str] = Field(default_factory=lambda: ["Q4_K_M", "Q5_K_M"])
    seeds: list[int] = Field(default_factory=lambda: [42])
    include_baseline: bool = True  # eval the unpruned GGUF too (retention math needs it)
    baseline_gguf: str | None = None  # pre-quantized baseline, if the user already has one

    generator: ProviderCfg = Field(default_factory=lambda: ProviderCfg(kind="claude-cli"))
    judge: JudgeCfg = Field(default_factory=lambda: JudgeCfg(provider=ProviderCfg(kind="claude-cli")))
    data: DataCfg = Field(default_factory=DataCfg)
    prune: PruneCfg = Field(default_factory=PruneCfg)
    runtime: RuntimeCfg = Field(default_factory=RuntimeCfg)
    gates: Gates = Field(default_factory=Gates)
    promote: PromoteCfg = Field(default_factory=PromoteCfg)

    workspace: str = "workspace"
    min_free_disk_gb: float = 80.0  # sweep guard (PRD FR-4.2)

    @field_validator("retention")
    @classmethod
    def _valid_retention(cls, v: list[float]) -> list[float]:
        seen: set[str] = set()
        for r in v:
            if not math.isfinite(r) or not 0 < r <= 1:
                raise ValueError(f"retention must be in (0, 1], got {r}")
            tag = f"{r:g}"
            if tag in seen:
                raise ValueError(f"duplicate retention value in sweep spec: {r:g}")
            seen.add(tag)
        return v

    @field_validator("quants")
    @classmethod
    def _unique_quants(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        for q in v:
            norm = q.strip().upper()
            if norm in seen:
                raise ValueError(f"duplicate quant value in sweep spec: {q!r}")
            seen.add(norm)
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> SweepSpec:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"sweep spec YAML at {path} must be a mapping (got {type(raw).__name__})")
        spec = cls.model_validate(raw)
        # resolve file references relative to the spec's own directory
        base = path.parent
        for attr in ("domain_pack", "calibration", "eval", "baseline_gguf"):
            val = getattr(spec, attr)
            if val and not Path(val).is_absolute():
                candidate = base / val
                if candidate.exists() or not Path(val).exists():
                    setattr(spec, attr, str(candidate))
        return spec

    def config_hash(self) -> str:
        """Reproducibility key: same hash -> same datasets, artifacts, and scores.

        Two deliberate properties:
        - File-reference fields (domain_pack, calibration, eval, baseline_gguf) are
          hashed by CONTENT, not path — editing the pack mints a new hash (fresh run
          dir, fresh datasets) and the same pack at a different path resumes cleanly.
        - Fields that change neither artifacts nor measured scores are excluded:
          workspace/promotion targets, gate thresholds (they re-rank existing
          measurements), local/remote execution plumbing (runtime port & server
          binary path, llama.cpp tool paths, remote host/port/budget/price,
          provider timeouts), and judge.version — bumping it invalidates cached
          judgments and re-judges open-ended items in place, which is the whole
          point of the knob; minting a new run (and regenerating every dataset)
          would make it unusable.
        """
        from reaplab.core.hashing import canonical_hash

        payload = self.model_dump(
            mode="json",
            exclude={
                "workspace": True,
                "promote": True,
                "min_free_disk_gb": True,
                "gates": True,
                "domain_pack": True,
                "calibration": True,
                "eval": True,
                "baseline_gguf": True,
                "runtime": {"port", "llama_server_path"},
                "prune": {"remote", "convert_script", "llama_quantize"},
                "generator": {"timeout_s"},
                "judge": {"version": True, "provider": {"timeout_s"}},
                "data": {"embedding_provider": {"timeout_s"}},
            },
        )
        payload["domain_pack_content"] = self._content_key("domain_pack", parse_pack=True)
        for attr in ("calibration", "eval", "baseline_gguf"):
            if getattr(self, attr):
                payload[f"{attr}_content"] = self._content_key(attr)
        return canonical_hash(payload)

    def _content_key(self, attr: str, parse_pack: bool = False) -> str:
        """Content identity of a referenced file. Packs hash their PARSED form (comment
        and whitespace edits don't invalidate runs); other files hash raw bytes. A
        missing file falls back to its path string so synthetic specs (tests) still
        hash — real runs fail later with a clear file-not-found."""
        from reaplab.core.hashing import canonical_hash, file_hash

        raw = getattr(self, attr)
        path = Path(raw)
        if not path.exists():
            return f"missing:{raw}"
        if parse_pack:
            try:
                return canonical_hash(DomainPack.from_yaml(path).model_dump(mode="json"))
            except Exception:  # noqa: BLE001 - invalid pack: hash bytes, fail loudly later
                pass
        return file_hash(path)
