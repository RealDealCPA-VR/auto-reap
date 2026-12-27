from __future__ import annotations

from reaplab.core.state import StateDB


def test_job_lifecycle_and_resume(tmp_path):
    db_path = tmp_path / "state.db"
    with StateDB(db_path) as db:
        assert db.status("prune", "r0.50") is None
        db.mark_running("prune", "r0.50")
        assert db.status("prune", "r0.50") == "running"
        db.mark_done("prune", "r0.50", meta={"path": "artifacts/r0.50"})
        assert db.is_done("prune", "r0.50")
        assert db.meta("prune", "r0.50") == {"path": "artifacts/r0.50"}

    # resume: a fresh connection sees completed work
    with StateDB(db_path) as db:
        assert db.is_done("prune", "r0.50")
        assert not db.is_done("prune", "r0.625")


def test_failure_isolation(tmp_path):
    with StateDB(tmp_path / "s.db") as db:
        db.mark_running("eval", "r0.50-q4")
        db.mark_failed("eval", "r0.50-q4", "server crashed")
        assert db.status("eval", "r0.50-q4") == "failed"
        jobs = db.jobs("eval")
        assert jobs[0]["error"] == "server crashed"
        # retry transitions back to running then done
        db.mark_running("eval", "r0.50-q4")
        db.mark_done("eval", "r0.50-q4")
        assert db.is_done("eval", "r0.50-q4")


def test_metrics(tmp_path):
    with StateDB(tmp_path / "s.db") as db:
        db.record_metric("r0.50-q4_k_m", "weighted_score", 0.91)
        db.record_metric("r0.50-q4_k_m", "weighted_score", 0.93)  # upsert
        db.record_metric("r0.50-q4_k_m", "gate_status", "pass")
        assert db.metrics_for("r0.50-q4_k_m") == {"weighted_score": 0.93, "gate_status": "pass"}
        assert db.all_artifacts() == ["r0.50-q4_k_m"]


def test_manual_status(tmp_path):
    with StateDB(tmp_path / "s.db") as db:
        db.mark_manual("prune", "r0.5", "run the remote script: workspace/prune/prune_remote_r0.5.sh")
        assert db.status("prune", "r0.5") == "manual"
        job = db.jobs("prune")[0]
        assert "remote script" in job["error"]
        db.mark_done("prune", "r0.5")
        assert db.is_done("prune", "r0.5")


def test_clear_job_and_mark_running_clears_finished_at(tmp_path):
    with StateDB(tmp_path / "s.db") as db:
        db.mark_failed("sweep", "r0.5", "insufficient disk")
        assert db.status("sweep", "r0.5") == "failed"
        db.mark_running("sweep", "r0.5")
        job = db.jobs("sweep")[0]
        assert job["status"] == "running"
        assert job["finished_at"] is None
        assert job["error"] is None
        db.clear_job("sweep", "r0.5")
        assert db.status("sweep", "r0.5") is None
        assert db.jobs("sweep") == []


def test_record_metrics_batches_and_upserts(tmp_path):
    with StateDB(tmp_path / "s.db") as db:
        db.record_metrics("art-1", {"weighted_score": 0.92, "gates": "PASS", "decode_tps": 44.5})
        db.record_metrics("art-1", {"gates": "FAIL", "weighted_score": 0.88})
        assert db.metrics_for("art-1") == {
            "weighted_score": 0.88,
            "gates": "FAIL",
            "decode_tps": 44.5,
        }


def test_record_metrics_rolls_back_atomically_on_error(tmp_path):
    import pytest

    with StateDB(tmp_path / "s.db") as db:
        with pytest.raises(TypeError):
            db.record_metrics("art-bad", {"ok_metric": 1.0, "bad_metric": object()})  # type: ignore[dict-item]
        assert not db._conn.in_transaction
        assert db.metrics_for("art-bad") == {}
