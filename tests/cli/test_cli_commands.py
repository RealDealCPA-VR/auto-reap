"""CLI surface tests: every command answers --help; core flows run offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from typer.testing import CliRunner

from reaplab.cli.main import app

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(result) -> str:
    """CLI output with ANSI codes stripped and wrapping collapsed.

    Rich picks its width from the terminal and its color mode from the environment,
    so rendered output differs between a dev box, Docker, and a CI runner: it wraps
    mid-phrase and injects escape codes between tokens. Assertions on raw `.output`
    therefore test Rich's layout, not our text. Normalize first.
    """
    text = getattr(result, "output", result)
    return " ".join(_ANSI.sub("", text).split())


ALL_COMMANDS = [
    "version", "demo", "init", "doctor", "generate", "audit",
    "sweep", "report", "promote", "prune", "convert", "eval", "status",
]


def test_root_help_lists_every_command():
    """Registered commands are checked by introspection, not by scraping rendered
    help — Rich wraps/truncates by terminal width, so the text is environment-
    dependent while the command registry is not."""
    import typer

    assert set(typer.main.get_command(app).commands) == set(ALL_COMMANDS)

    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0


def test_every_command_help_exits_zero():
    for cmd in ALL_COMMANDS:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0, f"{cmd} --help failed: {result.output}"


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "reap-lab" in plain(result)


def test_init_yes_mock_writes_loadable_yamls(tmp_path):
    result = runner.invoke(
        app,
        [
            "init", "--yes", "--out", str(tmp_path), "--name", "Support Bot!",
            "--describe", "customer support chatbot", "--provider", "mock",
        ],
    )
    assert result.exit_code == 0, result.output
    pack_path = tmp_path / "support-bot-pack.yaml"
    sweep_path = tmp_path / "support-bot-sweep.yaml"
    assert pack_path.exists() and sweep_path.exists()

    from reaplab.core.config import DomainPack, SweepSpec

    spec = SweepSpec.from_yaml(sweep_path)
    pack = DomainPack.from_yaml(spec.domain_pack)
    assert pack.name == "support-bot"
    assert spec.generator.kind == "mock"
    assert pack.domains


def test_init_rejects_unknown_provider(tmp_path):
    result = runner.invoke(
        app, ["init", "--yes", "--out", str(tmp_path), "--provider", "gpt-nine"]
    )
    assert result.exit_code != 0


def test_doctor_runs():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "reap-lab doctor" in plain(result)


def test_doctor_with_bad_spec_reports_fail(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("model_id: [not, a, string]\ndomain_pack: 42\n", encoding="utf-8")
    result = runner.invoke(app, ["doctor", str(bad)])
    assert result.exit_code == 0  # non-strict never hard-exits
    assert "FAIL" in plain(result)
    strict = runner.invoke(app, ["doctor", str(bad), "--strict"])
    assert strict.exit_code == 1


def _mini_spec(tmp_path, **overrides) -> str:
    """A tiny all-mock sweep spec on disk; returns its path as str."""
    pack = {
        "name": "mini",
        "description": "mini pack",
        "domains": [
            {
                "name": "classify",
                "description": "classify a request",
                "task_type": "exact",
                "weight": 2.0,
            },
            {
                "name": "chat",
                "description": "general chat",
                "task_type": "open_ended",
                "weight": 1.0,
            },
        ],
    }
    pack_path = tmp_path / "mini-pack.yaml"
    pack_path.write_text(yaml.safe_dump(pack), encoding="utf-8")
    spec = {
        "model_id": "mini/moe",
        "domain_pack": "mini-pack.yaml",
        "retention": [0.75],
        "quants": ["Q4_K_M"],
        "generator": {"kind": "mock"},
        "judge": {"provider": {"kind": "mock"}},
        "data": {"calibration_size": 30, "eval_size": 30},
        "prune": {"execution_profile": "mock"},
        "runtime": {"kind": "mock"},
        # sandboxed LM Studio dir: `promote` must never touch the real ~/.lmstudio
        "promote": {"lmstudio_dir": str(tmp_path / "lms-models")},
        "workspace": str(tmp_path / "ws"),
        "min_free_disk_gb": 0.5,
    }
    spec.update(overrides)
    spec_path = tmp_path / "mini-sweep.yaml"
    spec_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return str(spec_path)


def _load(spec_path: str):
    from reaplab.core.config import SweepSpec

    return SweepSpec.from_yaml(Path(spec_path))


def _data_dir(spec_path: str) -> Path:
    from reaplab.core.paths import Workspace

    spec = _load(spec_path)
    return Workspace(spec.workspace).data_dir(spec.config_hash())


def test_generate_then_audit(tmp_path):
    spec_path = _mini_spec(tmp_path)
    gen = runner.invoke(app, ["generate", spec_path])
    assert gen.exit_code == 0, gen.output
    assert "calibration" in plain(gen)
    # datasets are per-sweep: they live under runs/<config_hash>/data (C1)
    data_dir = _data_dir(spec_path)
    assert (data_dir / "eval_v1.jsonl").exists()
    assert (data_dir / "calibration_v1.jsonl").exists()
    audit = runner.invoke(app, ["audit", spec_path])
    assert audit.exit_code == 0, audit.output


def test_audit_before_generate_instructs(tmp_path):
    spec_path = _mini_spec(tmp_path)
    result = runner.invoke(app, ["audit", spec_path])
    assert result.exit_code == 1
    assert "generate" in plain(result)


def _sentinel_eval_set(spec_path: str) -> None:
    """Replace the generated eval set with one recognizable item, so any command that
    silently REGENERATES datasets is caught red-handed ([15]/[28])."""
    item = {
        "id": "sentinel-1",
        "domain": "classify",
        "prompt": "Which category?",
        "task_type": "exact",
        "gold": "billing",
    }
    (_data_dir(spec_path) / "eval_v1.jsonl").write_text(
        json.dumps(item) + "\n", encoding="utf-8"
    )


def test_eval_reuses_the_audited_dataset(tmp_path):
    spec_path = _mini_spec(tmp_path)
    assert runner.invoke(app, ["generate", spec_path]).exit_code == 0
    _sentinel_eval_set(spec_path)

    gguf = tmp_path / "candidate-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    result = runner.invoke(app, ["eval", spec_path, "--gguf", str(gguf)])
    assert result.exit_code == 0, result.output
    flat = plain(result)
    assert "(1 items)" in flat, "eval regenerated the dataset instead of reusing it"
    assert (_data_dir(spec_path) / "eval_v1.jsonl").read_text(
        encoding="utf-8"
    ).count("\n") == 1


def test_prune_reuses_the_audited_dataset(tmp_path):
    spec_path = _mini_spec(tmp_path)
    assert runner.invoke(app, ["generate", spec_path]).exit_code == 0
    _sentinel_eval_set(spec_path)

    prune = runner.invoke(app, ["prune", spec_path, "--retention", "0.75"])
    assert prune.exit_code == 0, prune.output
    kept = (_data_dir(spec_path) / "eval_v1.jsonl").read_text(encoding="utf-8")
    assert "sentinel-1" in kept, "prune regenerated (and overwrote) the audited eval set"


def test_sweep_report_status_flow(tmp_path):
    spec_path = _mini_spec(tmp_path)
    sweep = runner.invoke(app, ["sweep", spec_path])
    assert sweep.exit_code == 0, sweep.output
    assert "Report:" in plain(sweep)

    report = runner.invoke(app, ["report", spec_path])
    assert report.exit_code == 0, report.output

    status = runner.invoke(app, ["status", spec_path])
    assert status.exit_code == 0, status.output


def test_report_runs_no_new_work(tmp_path, monkeypatch):
    """[34]/[m3]: `report` promises 'no new work' — it must not resume the sweep."""
    spec_path = _mini_spec(tmp_path)
    assert runner.invoke(app, ["sweep", spec_path]).exit_code == 0

    import reaplab.orchestrate as orch

    def boom(*args, **kwargs):
        raise AssertionError("report must not run the sweep")

    monkeypatch.setattr(orch, "run_sweep", boom)
    result = runner.invoke(app, ["report", spec_path])
    assert result.exit_code == 0, result.output
    assert "Report:" in plain(result)


def test_report_before_any_sweep_is_instructive(tmp_path):
    spec_path = _mini_spec(tmp_path)
    result = runner.invoke(app, ["report", spec_path])
    assert result.exit_code == 1
    assert "Nothing has been evaluated yet" in plain(result)
    assert "reap-lab sweep" in plain(result)


def test_promote_places_the_winner_and_accepts_an_artifact_override(tmp_path):
    spec_path = _mini_spec(tmp_path)
    assert runner.invoke(app, ["sweep", spec_path]).exit_code == 0

    result = runner.invoke(app, ["promote", spec_path])
    assert result.exit_code == 0, result.output
    promoted = list((tmp_path / "lms-models").rglob("*.gguf"))
    assert len(promoted) == 1
    assert "r0.75-q4_k_m" in promoted[0].name

    override = runner.invoke(app, ["promote", spec_path, "--artifact", "r0.75-q4_k_m"])
    assert override.exit_code == 0, override.output


def test_promote_unknown_artifact_exits_one(tmp_path):
    spec_path = _mini_spec(tmp_path)
    assert runner.invoke(app, ["sweep", spec_path]).exit_code == 0
    result = runner.invoke(app, ["promote", spec_path, "--artifact", "nope-q4_k_m"])
    assert result.exit_code == 1
    assert "nope-q4_k_m" in plain(result)


def test_promote_before_any_sweep_exits_one(tmp_path):
    spec_path = _mini_spec(tmp_path)
    result = runner.invoke(app, ["promote", spec_path])
    assert result.exit_code == 1
    assert "reap-lab sweep" in plain(result)


def test_prune_and_convert_commands(tmp_path):
    spec_path = _mini_spec(tmp_path)
    prune = runner.invoke(app, ["prune", spec_path, "--retention", "0.75"])
    assert prune.exit_code == 0, prune.output
    assert "r0.75-q4_k_m" in plain(prune)
    convert = runner.invoke(app, ["convert", spec_path])
    assert convert.exit_code == 0, convert.output
    assert "baseline-q4_k_m" in plain(convert)


def test_eval_standalone_gguf(tmp_path):
    spec_path = _mini_spec(tmp_path)
    gguf = tmp_path / "candidate-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    result = runner.invoke(app, ["eval", spec_path, "--gguf", str(gguf)])
    assert result.exit_code == 0, result.output
    assert "classify" in plain(result)


def test_invalid_spec_fails_cleanly(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("retention: [2.0]\n", encoding="utf-8")
    result = runner.invoke(app, ["sweep", str(bad)])
    assert result.exit_code == 1
    assert "Invalid sweep spec" in plain(result)


def test_eval_standalone_gguf_resumes_by_artifact_hash(tmp_path):
    from reaplab.core.jsonl import read_jsonl
    from reaplab.core.paths import Workspace
    from reaplab.core.records import ItemResult

    spec_path = _mini_spec(tmp_path)
    gguf = tmp_path / "candidate-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x01" * 64)

    r1 = runner.invoke(app, ["eval", spec_path, "--gguf", str(gguf)])
    assert r1.exit_code == 0, r1.output
    spec = _load(spec_path)
    results_path = Workspace(spec.workspace).results_jsonl(spec.config_hash())
    rows1 = read_jsonl(results_path, ItemResult)
    assert rows1 and all(r.artifact_hash is not None for r in rows1)

    # Second invocation resumes without duplicating rows
    r2 = runner.invoke(app, ["eval", spec_path, "--gguf", str(gguf)])
    assert r2.exit_code == 0, r2.output
    rows2 = read_jsonl(results_path, ItemResult)
    assert len(rows2) == len(rows1)


def test_cli_error_messages_with_brackets_do_not_crash_rich(tmp_path):
    """Error messages containing brackets like `[Q5_K_M]` or `[/foo]` must not be
    interpreted as Rich markup."""
    gguf = tmp_path / "Qwen3-Q5_K_M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    spec_path = _mini_spec(
        tmp_path,
        quants=["Q4_K_M", "Q5_K_M"],
        baseline_gguf=str(gguf),
    )
    result = runner.invoke(app, ["convert", spec_path])
    assert result.exit_code == 1
    assert "quants: [Q5_K_M]" in plain(result)


def test_doctor_checks_runtime_and_provider_failures(tmp_path, monkeypatch):
    import httpx
    import respx

    from reaplab.cli import doctor as doctor_mod
    from reaplab.core.config import ProviderCfg

    with respx.mock:
        respx.get("http://localhost:1234/v1/models").mock(return_value=httpx.Response(401))
        _, level, msg = doctor_mod._check_provider(
            "gen", ProviderCfg(kind="openai-compat", base_url="http://localhost:1234/v1")
        )
        assert level == "FAIL" and "401" in msg

    monkeypatch.delenv("MISSING_KEY_XYZ", raising=False)
    _, level, msg = doctor_mod._check_provider(
        "gen",
        ProviderCfg(
            kind="openai-compat", base_url="http://localhost:1234/v1", api_key_env="MISSING_KEY_XYZ"
        ),
    )
    assert level == "FAIL" and "MISSING_KEY_XYZ" in msg

    # llama-server missing when spec requires llama-server -> FAIL (not WARN)
    from reaplab.prune import gguf as gguf_mod

    monkeypatch.delenv("LLAMA_SERVER", raising=False)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setattr(gguf_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(gguf_mod, "_common_dirs", lambda: [])
    spec_path = _mini_spec(tmp_path, runtime={"kind": "llama-server"})
    _, level, _ = doctor_mod._check_llama_server(_load(spec_path))
    assert level == "FAIL"


def test_wizard_downgrades_json_schema_without_schema_and_renames_reserved():
    from rich.console import Console

    from reaplab.cli.wizard import _draft_pack_via_provider
    from reaplab.core.config import ProviderCfg

    draft = {
        "name": "drafted",
        "description": "test",
        "domains": [
            {"name": "extract", "description": "no schema", "task_type": "json_schema", "weight": 1.0},
            {"name": "should_refuse", "description": "reserved", "task_type": "should_refuse", "weight": 1.0},
        ],
    }
    cfg = ProviderCfg(kind="mock", extra={"responses": {"Workload description": json.dumps(draft)}})
    pack = _draft_pack_via_provider(Console(quiet=True), cfg, "drafted", "test")
    assert pack is not None
    assert pack.domains[0].task_type.value == "open_ended"
    assert pack.domains[1].name == "should_refuse_custom"
    assert pack.domains[1].task_type.value == "open_ended"


def test_doctor_flags_local_offload_on_windows_bad_quant_and_bad_embedding(tmp_path, monkeypatch):
    from reaplab.cli import doctor as doctor_mod
    from reaplab.prune import profiles

    # Isolate spec-validation checks from live localhost/GPU/CLI probes
    monkeypatch.setattr(doctor_mod, "_check_lmstudio", lambda spec: ("LM Studio", "OK", "stub"))
    monkeypatch.setattr(doctor_mod, "_check_claude_cli", lambda: ("claude CLI", "OK", "stub"))
    monkeypatch.setattr(doctor_mod, "_check_gpu", lambda: ("GPU", "OK", "stub"))

    # Bad quant typo in sweep spec -> doctor reports FAIL
    q_dir = tmp_path / "q"
    q_dir.mkdir()
    bad_quant = _mini_spec(q_dir, quants=["q4km"])
    res_q = runner.invoke(app, ["doctor", bad_quant, "--strict"])
    assert res_q.exit_code == 1
    assert "Q4_K_M" in plain(res_q)

    # embedding dedup with claude-cli -> FAIL
    e_dir = tmp_path / "e"
    e_dir.mkdir()
    bad_emb = _mini_spec(
        e_dir,
        data={
            "calibration_size": 20,
            "eval_size": 20,
            "dedup_backend": "embedding",
            "embedding_provider": {"kind": "claude-cli"},
        },
    )
    res_e = runner.invoke(app, ["doctor", bad_emb, "--strict"])
    assert res_e.exit_code == 1
    assert "embedding provider" in plain(res_e)

    # local-offload on Windows -> FAIL
    monkeypatch.setattr(profiles, "is_windows", lambda: True)
    monkeypatch.delenv(profiles.ALLOW_LOCAL_OFFLOAD_ENV, raising=False)
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    win_local = _mini_spec(w_dir, prune={"execution_profile": "local-offload"})
    res_w = runner.invoke(app, ["doctor", win_local, "--strict"])
    assert res_w.exit_code == 1
    assert "local-offload cannot run on Windows" in plain(res_w)

    # Missing baseline_gguf or quant mismatch -> FAIL in doctor
    b_dir = tmp_path / "b"
    b_dir.mkdir()
    missing_base = _mini_spec(b_dir, baseline_gguf=str(b_dir / "ghost.gguf"))
    res_b = runner.invoke(app, ["doctor", missing_base, "--strict"])
    assert res_b.exit_code == 1
    assert "baseline_gguf" in plain(res_b)

    bm_dir = tmp_path / "bm"
    bm_dir.mkdir()
    q5 = bm_dir / "model-Q5_K_M.gguf"
    q5.write_bytes(b"GGUF" + b"\x00" * 16)
    mismatch_base = _mini_spec(bm_dir, quants=["Q4_K_M", "Q5_K_M"], baseline_gguf=str(q5))
    res_bm = runner.invoke(app, ["doctor", mismatch_base, "--strict"])
    assert res_bm.exit_code == 1
    assert "Q5_K_M" in plain(res_bm) and "Q4_K_M" in plain(res_bm)

    # Post-parse spec failure (bad quant) must NOT suppress downstream spec-dependent checks
    combo_dir = tmp_path / "combo"
    combo_dir.mkdir()
    combo = _mini_spec(
        combo_dir,
        quants=["q4km"],
        prune={"execution_profile": "local-offload"},
    )
    res_combo = runner.invoke(app, ["doctor", combo, "--strict"])
    assert res_combo.exit_code == 1
    out_combo = plain(res_combo)
    assert "Q4_K_M" in out_combo
    assert "local-offload cannot run on Windows" in out_combo
