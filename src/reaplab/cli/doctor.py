"""`reap-lab doctor` — environment checks with fix-it guidance for each finding.

Levels: OK (ready), WARN (works for some paths, e.g. mock/demo, but a real sweep
will hit this), FAIL (spec explicitly requires something that is missing).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

from reaplab import __version__
from reaplab.core.config import DomainPack, ProviderCfg, SweepSpec
from reaplab.core.paths import free_disk_gb

Check = tuple[str, str, str]  # (name, level, message)

_LLAMA_RELEASES = "https://github.com/ggml-org/llama.cpp/releases (win-cuda zip + cudart zip)"


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=False
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _check_python() -> Check:
    v = sys.version_info
    return ("python / reap-lab", "OK", f"python {v.major}.{v.minor}.{v.micro}, reap-lab {__version__}")


def _check_claude_cli() -> Check:
    path = shutil.which("claude")
    if not path:
        return (
            "claude CLI",
            "WARN",
            "not on PATH - the default generator/judge provider needs it. Install Claude Code "
            "(https://claude.com/claude-code) or switch providers to openai-compat/anthropic-api.",
        )
    version = _run([path, "--version"]) or "version unknown"
    return ("claude CLI", "OK", f"{version.splitlines()[0]} ({path})")


def _check_llamacpp(spec: SweepSpec | None) -> Check:
    from reaplab.prune import LlamaCppTools, ToolNotFoundError  # noqa: PLC0415

    convert = spec.prune.convert_script if spec else None
    quantize = spec.prune.llama_quantize if spec else None
    try:
        tools = LlamaCppTools.discover(convert_script=convert, quantize_bin=quantize)
    except ToolNotFoundError as e:
        level = "FAIL" if spec and spec.prune.execution_profile != "mock" else "WARN"
        return ("llama.cpp", level, str(e))
    return ("llama.cpp", "OK", f"convert={tools.convert_script} quantize={tools.quantize_bin}")


def _check_llama_server(spec: SweepSpec | None = None) -> Check:
    from reaplab.prune import ToolNotFoundError, discover_llama_server  # noqa: PLC0415

    explicit = spec.runtime.llama_server_path if spec else None
    try:
        path = discover_llama_server(explicit=explicit)
    except ToolNotFoundError as e:
        needed = spec is not None and spec.runtime.kind == "llama-server"
        summary = e.args[0].splitlines()[0].rstrip(".")
        return (
            "llama-server",
            "FAIL" if needed else "WARN",
            f"{summary} - needed for runtime kind 'llama-server'. Install "
            f"({_LLAMA_RELEASES}), set runtime.llama_server_path / LLAMA_SERVER / LLAMA_CPP_DIR, "
            "or point runtime at a running server (kind: openai-compat, e.g. LM Studio at "
            "http://localhost:1234/v1).",
        )
    return ("llama-server", "OK", str(path))


def _check_gpu() -> Check:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    if not out:
        return (
            "GPU",
            "WARN",
            "nvidia-smi not available - VRAM gates will read 'not measured'. Fine for the demo; "
            "real evals want the GPU box.",
        )
    return ("GPU", "OK", out.splitlines()[0].strip())


def _check_lmstudio(spec: SweepSpec | None) -> Check:
    configured = spec.promote.lmstudio_dir if spec and spec.promote.lmstudio_dir else None
    models_dir = Path(configured) if configured else Path.home() / ".lmstudio" / "models"
    bits: list[str] = []
    level = "OK"
    if models_dir.exists():
        bits.append(f"models dir {models_dir}")
    else:
        level = "WARN"
        bits.append(
            f"models dir {models_dir} missing - promotion will create it, but check LM Studio "
            "is installed if you expect the model to appear in its UI"
        )
    try:
        resp = httpx.get(
            "http://localhost:1234/v1/models",
            timeout=httpx.Timeout(2.0, connect=0.4),
        )
        if resp.status_code < 400:
            bits.append("server responding on :1234")
        else:
            bits.append(f"server on :1234 returned HTTP {resp.status_code}")
    except httpx.HTTPError:
        bits.append("server not responding on :1234 (fine unless runtime/base_url points at it)")
    return ("LM Studio", level, "; ".join(bits))


def _check_disk(spec: SweepSpec | None) -> Check:
    target = Path(spec.workspace) if spec else Path.cwd()
    free = free_disk_gb(target)
    need = spec.min_free_disk_gb if spec else 80.0
    if free < need:
        return (
            "disk",
            "FAIL" if spec else "WARN",
            f"{free:.0f} GB free at {target.resolve()}, sweep guard wants {need:g} GB "
            "(candidates weigh 15-35 GB each). Point `workspace:` at a larger drive.",
        )
    return ("disk", "OK", f"{free:.0f} GB free (guard: {need:g} GB)")


#: Base models whose licenses permit modification + local commercial use. Pruning a
#: model IS modification, so this is a real constraint, not paperwork (PRD §8).
_KNOWN_PERMISSIVE = {
    "qwen": "Apache-2.0",
    "mistral": "Apache-2.0",
    "mixtral": "Apache-2.0",
    "glm": "MIT (GLM-4.5/4.6 series)",
    "deepseek": "MIT (V3 series)",
    "granite": "Apache-2.0",
    "olmo": "Apache-2.0",
}


def _check_license(spec: SweepSpec | None) -> Check:
    """PRD §8: the base model must permit modification and local commercial use.
    We can't adjudicate a license — we can make sure the user looked."""
    if spec is None:
        return (
            "base model license",
            "WARN",
            "no sweep spec given. Pruning is MODIFICATION: confirm your base model's license "
            "allows it (and local commercial use) before you ship a pruned checkpoint.",
        )
    model = spec.model_id.lower()
    for needle, license_name in _KNOWN_PERMISSIVE.items():
        if needle in model:
            return (
                "base model license",
                "OK",
                f"{spec.model_id} is commonly {license_name} — permits modification + local "
                "commercial use. Verify the specific checkpoint's card; licenses change per release.",
            )
    return (
        "base model license",
        "WARN",
        f"{spec.model_id}: license not recognized. Pruning is MODIFICATION — check the model card "
        "permits it (and local commercial use, if that's your use case) before promoting.",
    )


def _check_git_uv(spec: SweepSpec | None = None) -> Check:
    missing = [t for t in ("git", "uv") if not shutil.which(t)]
    if missing:
        level = "FAIL" if spec and spec.prune.execution_profile == "local-offload" else "WARN"
        return (
            "git/uv",
            level,
            f"missing: {', '.join(missing)} - needed for the local-offload/remote prune profiles "
            "(cloning + building the REAP repo).",
        )
    return ("git/uv", "OK", "both on PATH")


def _check_prune_profile(spec: SweepSpec) -> Check | None:
    from reaplab.prune.profiles import ALLOW_LOCAL_OFFLOAD_ENV, is_windows  # noqa: PLC0415

    profile = spec.prune.execution_profile
    if profile == "local-offload" and is_windows() and os.environ.get(ALLOW_LOCAL_OFFLOAD_ENV) != "1":
        return (
            "prune profile",
            "FAIL",
            "local-offload cannot run on Windows (REAP pins vllm, which has no Windows wheels). "
            "Switch to prune.execution_profile: remote, run from Linux/WSL, or set "
            f"{ALLOW_LOCAL_OFFLOAD_ENV}=1.",
        )
    if profile == "remote" and spec.prune.remote.ssh_host:
        missing = [t for t in ("ssh", "scp") if not shutil.which(t)]
        if missing:
            return (
                "remote ssh",
                "FAIL",
                f"prune.remote.ssh_host is set but {', '.join(missing)} not on PATH. "
                "Install OpenSSH Client or unset ssh_host to use manual remote steps.",
            )
        return ("remote ssh", "OK", f"ssh/scp on PATH (host {spec.prune.remote.ssh_host})")
    return None


def _check_provider(name: str, cfg: ProviderCfg) -> Check:
    if cfg.kind == "mock":
        return (name, "OK", "mock (offline)")
    if cfg.kind == "claude-cli":
        ok = shutil.which("claude") is not None
        return (name, "OK" if ok else "FAIL", "claude CLI " + ("found" if ok else "NOT on PATH"))
    if cfg.kind == "anthropic-api":
        env = cfg.api_key_env or "ANTHROPIC_API_KEY"
        ok = bool(os.environ.get(env))
        return (name, "OK" if ok else "FAIL", f"${env} " + ("set" if ok else "is empty"))
    headers: dict[str, str] = {}
    if cfg.api_key_env:
        key = os.environ.get(cfg.api_key_env)
        if not key:
            return (name, "FAIL", f"api_key_env=${cfg.api_key_env} is empty")
        headers["Authorization"] = f"Bearer {key}"
    base = (cfg.base_url or "http://localhost:1234/v1").rstrip("/")
    try:
        resp = httpx.get(f"{base}/models", headers=headers, timeout=3.0)
        resp.raise_for_status()
        return (name, "OK", f"{base} reachable")
    except httpx.HTTPStatusError as e:
        return (name, "FAIL", f"{base} returned HTTP {e.response.status_code}")
    except httpx.HTTPError as e:
        return (name, "FAIL", f"{base} unreachable ({type(e).__name__}) - start the server first")


def _check_embedding_provider(spec: SweepSpec) -> Check:
    cfg = spec.data.embedding_provider or spec.generator
    if cfg.kind in ("claude-cli", "anthropic-api"):
        return (
            "embedding provider",
            "FAIL",
            f"dedup_backend=embedding cannot use {cfg.kind!r} (no embeddings API). Set "
            "data.embedding_provider to an openai-compat endpoint or switch dedup_backend to 'fuzzy'.",
        )
    return _check_provider("embedding provider", cfg)


def _check_spec(spec_path: Path) -> tuple[SweepSpec | None, Check]:
    spec: SweepSpec | None = None
    try:
        from reaplab.datagen.planning import validate_pack_for_generation  # noqa: PLC0415
        from reaplab.prune.baseline import user_baseline_quant  # noqa: PLC0415
        from reaplab.prune.runner import validated_quants  # noqa: PLC0415

        spec = SweepSpec.from_yaml(spec_path)
        pack = DomainPack.from_yaml(spec.domain_pack)
        validate_pack_for_generation(pack)
        quants = validated_quants(spec)
        for field_name in ("calibration", "eval", "baseline_gguf"):
            val = getattr(spec, field_name)
            if val and not Path(val).exists():
                raise FileNotFoundError(f"spec.{field_name} not found at {val}")
        if spec.include_baseline and spec.baseline_gguf:
            bquant, _ = user_baseline_quant(spec)
            uncovered = [q for q in quants if q != bquant]
            if uncovered:
                raise ValueError(
                    f"baseline_gguf covers {bquant} only, not {', '.join(uncovered)}"
                )
        return spec, (
            "sweep spec",
            "OK",
            f"{spec_path} (pack '{pack.name}', {len(pack.domains)} domains)",
        )
    except Exception as e:  # noqa: BLE001 - any spec error is a finding, not a crash
        return spec, ("sweep spec", "FAIL", f"{spec_path}: {e}")


def run_doctor(console: Console, spec_path: Path | None = None, strict: bool = False) -> int:
    """Print the checkup table; returns the exit code (1 when strict and any FAIL)."""
    spec: SweepSpec | None = None
    checks: list[Check] = [_check_python()]

    if spec_path is not None:
        spec, spec_check = _check_spec(spec_path)
        checks.append(spec_check)

    checks.extend([
        _check_claude_cli(),
        _check_llamacpp(spec),
        _check_llama_server(spec),
        _check_gpu(),
        _check_lmstudio(spec),
        _check_disk(spec),
        _check_git_uv(spec),
        _check_license(spec),
    ])
    if spec is not None:
        profile_check = _check_prune_profile(spec)
        if profile_check is not None:
            checks.append(profile_check)
        checks.append(_check_provider("generator provider", spec.generator))
        checks.append(_check_provider("judge provider", spec.judge.provider))
        if spec.data.dedup_backend == "embedding":
            checks.append(_check_embedding_provider(spec))
        if spec.runtime.kind == "openai-compat":
            checks.append(
                _check_provider(
                    "eval runtime", ProviderCfg(kind="openai-compat", base_url=spec.runtime.base_url)
                )
            )

    table = Table(title="reap-lab doctor", show_lines=False)
    table.add_column("check", style="bold")
    table.add_column("status")
    table.add_column("detail", overflow="fold")
    styles = {"OK": "green", "WARN": "yellow", "FAIL": "red"}
    for name, level, message in checks:
        table.add_row(name, f"[{styles[level]}]{level}[/{styles[level]}]", message)
    console.print(table)

    fails = [c for c in checks if c[1] == "FAIL"]
    warns = [c for c in checks if c[1] == "WARN"]
    if fails:
        console.print(f"[red]{len(fails)} FAIL[/red], [yellow]{len(warns)} WARN[/yellow] - fix FAILs before a real sweep.")
    elif warns:
        console.print(f"[yellow]{len(warns)} WARN[/yellow] - the demo runs fine; real sweeps may need attention above.")
    else:
        console.print("[green]All clear.[/green]")
    return 1 if (strict and fails) else 0
