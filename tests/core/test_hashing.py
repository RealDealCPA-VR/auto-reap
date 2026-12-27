from __future__ import annotations

from reaplab.core.hashing import artifact_hash, canonical_hash, canonical_json, dir_hash, file_hash


def test_canonical_json_key_order_independent():
    assert canonical_json({"b": 1, "a": [2, {"z": 3, "y": 4}]}) == canonical_json(
        {"a": [2, {"y": 4, "z": 3}], "b": 1}
    )


def test_canonical_hash_stable_and_short():
    h1 = canonical_hash({"retention": [0.5, 0.75], "model": "qwen"})
    h2 = canonical_hash({"model": "qwen", "retention": [0.5, 0.75]})
    assert h1 == h2
    assert len(h1) == 12


def test_canonical_hash_changes_on_content():
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})


def test_file_and_dir_hash(tmp_path):
    f1 = tmp_path / "a.bin"
    f1.write_bytes(b"hello" * 1000)
    assert file_hash(f1) == file_hash(f1)

    sub = tmp_path / "ckpt"
    sub.mkdir()
    (sub / "model.safetensors").write_bytes(b"weights")
    (sub / "config.json").write_text('{"num_experts": 64}')
    h = dir_hash(sub)
    assert h == dir_hash(sub)
    assert artifact_hash(sub) == h
    assert artifact_hash(f1) == file_hash(f1)

    (sub / "config.json").write_text('{"num_experts": 96}')
    assert dir_hash(sub) != h


def test_large_file_hash_caches_and_invalidates_on_change(tmp_path):
    big = tmp_path / "model.gguf"
    payload = b"GGUF" + (b"\xab" * (1024 * 1024 + 128))
    big.write_bytes(payload)
    h1 = file_hash(big)
    assert file_hash(big) == h1  # cache hit returns identical digest

    # Same-size head mutation must invalidate even within the same mtime tick
    mutated = b"DIFF" + payload[4:]
    big.write_bytes(mutated)
    h2 = file_hash(big)
    assert h2 != h1
    assert file_hash(big) == h2

    # Same-size middle mutation must also invalidate
    mid = len(mutated) // 2
    mid_mutated = mutated[:mid] + b"MID!" + mutated[mid + 4 :]
    big.write_bytes(mid_mutated)
    h3 = file_hash(big)
    assert h3 != h2
    assert file_hash(big) == h3
