from __future__ import annotations

import pytest

from reaplab.core.config import DomainPack, ProviderCfg, SweepSpec
from reaplab.core.records import TaskType


def test_example_sweep_loads_and_resolves_paths(example_sweep_path):
    spec = SweepSpec.from_yaml(example_sweep_path)
    assert spec.model_id == "Qwen/Qwen3-30B-A3B"
    assert spec.retention == [0.75, 0.625, 0.50]
    # domain_pack path resolved relative to the spec file
    pack = DomainPack.from_yaml(spec.domain_pack)
    assert pack.name == "cpa-firm"


def test_config_hash_stable_and_ignores_workspace(example_sweep_path):
    a = SweepSpec.from_yaml(example_sweep_path)
    b = SweepSpec.from_yaml(example_sweep_path)
    assert a.config_hash() == b.config_hash()
    b.workspace = "elsewhere"
    assert a.config_hash() == b.config_hash()
    b.retention = [0.5]
    assert a.config_hash() != b.config_hash()


def test_retention_validation():
    with pytest.raises(ValueError):
        SweepSpec(model_id="m", domain_pack="p.yaml", retention=[1.5])
    with pytest.raises(ValueError):
        SweepSpec(model_id="m", domain_pack="p.yaml", retention=[0.0])


def test_cpa_pack_weights_and_tools(cpa_pack_path):
    pack = DomainPack.from_yaml(cpa_pack_path)
    weights = pack.normalized_weights()
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert weights["qbo_categorization"] == max(weights.values())
    tool_domains = [d for d in pack.domains if d.task_type is TaskType.TOOL_CALL]
    assert tool_domains and all(d.tools for d in tool_domains)
    long_ctx = [d for d in pack.domains if d.long_context]
    assert long_ctx, "pack must exercise long-context items (PRD FR-1.4)"


def test_provider_cfg_defaults():
    cfg = ProviderCfg(kind="openai-compat")
    assert cfg.temperature == 0.0
    assert cfg.api_key_env is None  # local servers need no key


def test_config_hash_tracks_pack_content(tmp_path, example_sweep_path, cpa_pack_path):
    import shutil

    from reaplab.core.config import SweepSpec as SS

    cfg_dir = tmp_path / "configs"
    shutil.copytree(example_sweep_path.parent, cfg_dir)
    spec_path = cfg_dir / example_sweep_path.name
    h1 = SS.from_yaml(spec_path).config_hash()

    pack = cfg_dir / "domain-packs" / "cpa-firm.yaml"
    pack.write_text(
        pack.read_text(encoding="utf-8").replace("weight: 3.0", "weight: 9.0"), encoding="utf-8"
    )
    h2 = SS.from_yaml(spec_path).config_hash()
    assert h1 != h2, "editing pack content must mint a new hash (fresh datasets/artifacts)"

    # comment-only edits don't invalidate completed work
    pack.write_text("# tuning note\n" + pack.read_text(encoding="utf-8"), encoding="utf-8")
    assert SS.from_yaml(spec_path).config_hash() == h2


def test_config_hash_ignores_gates_and_runtime_plumbing(example_sweep_path):
    a = SweepSpec.from_yaml(example_sweep_path)
    b = SweepSpec.from_yaml(example_sweep_path)
    b.gates.max_vram_gb = 24
    b.runtime.port = 19999
    b.runtime.llama_server_path = "C:/tools/llama-server.exe"
    assert a.config_hash() == b.config_hash()
    b.runtime.base_url = "http://localhost:5555/v1"  # selects which server answers -> matters
    assert a.config_hash() != b.config_hash()


def test_unknown_yaml_keys_fail_loudly():
    with pytest.raises(ValueError, match="wieght|extra"):
        DomainPack.model_validate(
            {
                "name": "p",
                "domains": [{"name": "d", "description": "x", "wieght": 2.0}],
            }
        )


def test_duplicate_domain_names_rejected():
    dom = {"name": "d", "description": "x"}
    with pytest.raises(ValueError, match="duplicate domain name"):
        DomainPack.model_validate({"name": "p", "domains": [dom, dict(dom)]})


def test_judge_version_is_outside_the_config_hash(example_sweep_path):
    """Bumping judge.version must re-judge in place, not mint a new run (which would
    regenerate every dataset). The judge PROVIDER still counts — it changes scores."""
    a = SweepSpec.from_yaml(example_sweep_path)
    b = SweepSpec.from_yaml(example_sweep_path)
    b.judge.version = "j2"
    assert a.config_hash() == b.config_hash()
    b.judge.votes = 5
    assert a.config_hash() != b.config_hash()


def test_prune_cfg_has_no_dead_dtype_knobs():
    """REAP hardcodes torch_dtype/device_map — exposing them would be config that
    silently does nothing while invalidating cached work."""
    from reaplab.core.config import PruneCfg

    assert "dtype" not in PruneCfg.model_fields
    assert "device_map" not in PruneCfg.model_fields


def test_config_hash_ignores_remote_and_tool_plumbing(example_sweep_path):
    """Setting ssh_host/ssh_port, adjusting budget/price, moving llama.cpp tool paths,
    or changing provider timeouts must NOT orphan audited datasets or paid prune runs."""
    a = SweepSpec.from_yaml(example_sweep_path)
    b = SweepSpec.from_yaml(example_sweep_path)
    b.prune.remote.ssh_host = "root@198.51.100.42"
    b.prune.remote.ssh_port = 41234
    b.prune.remote.budget_usd = 120.0
    b.prune.remote.usd_per_hour = 1.49
    b.prune.convert_script = "/opt/llama.cpp/convert_hf_to_gguf.py"
    b.prune.llama_quantize = "/opt/llama.cpp/llama-quantize"
    b.generator.timeout_s = 600.0
    b.judge.provider.timeout_s = 900.0
    assert a.config_hash() == b.config_hash()

    # Material changes still mint a new hash
    b.prune.reap_commit = "3a44d0c"
    assert a.config_hash() != b.config_hash()


def test_config_validators_reject_invalid_values(tmp_path):
    from reaplab.core.config import DataCfg, DomainSpec, JudgeCfg, RemoteCfg, RuntimeCfg

    with pytest.raises(ValueError, match="finite"):
        DomainSpec(name="d", description="x", weight=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        DomainSpec(name="d", description="x", weight=float("inf"))
    with pytest.raises(ValueError, match="dataset size"):
        DataCfg(calibration_size=-1)
    with pytest.raises(ValueError, match="near_dup_threshold"):
        DataCfg(near_dup_threshold=1.5)
    with pytest.raises(ValueError, match="long_context_share"):
        DataCfg(long_context_share=-0.1)
    with pytest.raises(ValueError, match="votes"):
        JudgeCfg(provider=ProviderCfg(kind="mock"), votes=0)
    with pytest.raises(ValueError, match="ssh_port"):
        RemoteCfg(ssh_port=70000)
    with pytest.raises(ValueError, match="budget_usd"):
        RemoteCfg(budget_usd=0)
    with pytest.raises(ValueError, match="port"):
        RuntimeCfg(port=0)
    with pytest.raises(ValueError, match="context"):
        RuntimeCfg(contexts=[0])
    with pytest.raises(ValueError, match="duplicate retention"):
        SweepSpec(model_id="m", domain_pack="p.yaml", retention=[0.5, 0.50])
    with pytest.raises(ValueError, match="duplicate quant"):
        SweepSpec(model_id="m", domain_pack="p.yaml", quants=["Q4_K_M", "q4_k_m"])

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        SweepSpec.from_yaml(empty)
    with pytest.raises(ValueError, match="mapping"):
        DomainPack.from_yaml(empty)
