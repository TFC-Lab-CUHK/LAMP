import subprocess
from pathlib import Path

import pytest

from lamp.common.model_io import load_model_bundle, set_model_threads
from lamp.feature_extraction import alignment
from lamp.feature_extraction.alignment import allocate_mapping_threads

DATA = Path(__file__).resolve().parents[1] / "lamp" / "data"


def _busy_threads(plan):
    """minimap2 threads + parser processes, plus the coordinating parent when parsing is not inline."""
    return plan.minimap2_threads + plan.parser_workers + (1 if plan.parser_workers > 1 else 0)


@pytest.mark.parametrize("total", range(1, 129))
def test_mapping_never_uses_more_threads_than_requested(total):
    plan = allocate_mapping_threads(total)

    assert 1 <= plan.parallel_jobs <= 3
    assert plan.minimap2_threads >= 1 and plan.parser_workers >= 1
    assert plan.parallel_jobs * _busy_threads(plan) <= max(total, 2)


@pytest.mark.parametrize("total, expected", [
    (1, (1, 1, 1)),
    (6, (1, 5, 1)),
    (8, (1, 7, 1)),
    (14, (1, 11, 2)),
    (16, (2, 7, 1)),
    (24, (3, 7, 1)),
    (64, (3, 17, 3)),
])
def test_mapping_thread_plan(total, expected):
    plan = allocate_mapping_threads(total)

    assert (plan.parallel_jobs, plan.minimap2_threads, plan.parser_workers) == expected


def test_mapping_thread_plan_rejects_non_positive_totals():
    with pytest.raises(ValueError):
        allocate_mapping_threads(0)


def test_set_model_threads_overrides_saved_thread_counts():
    models = load_model_bundle(DATA / "ont_drna.zip")

    for key in ("met_model", "set_model"):
        set_model_threads(models[key], 2)
        for member in models[key].model_primary.members:
            assert member.get_params()["n_jobs"] == 2


def test_index_build_passes_thread_count(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "-d" in cmd:
            Path(cmd[cmd.index("-d") + 1]).write_text("index")
        return subprocess.CompletedProcess(cmd, 0, stdout="2.30", stderr="")

    monkeypatch.setattr(alignment.subprocess, "run", fake_run)
    fasta = tmp_path / "transcripts.fasta"
    fasta.write_text(">t1\nACGT\n")

    alignment.Minimap2Mapper(threads=2).create_index(str(fasta), "map-ont", threads=5)

    index_cmd = calls[-1]
    assert index_cmd[index_cmd.index("-t") + 1] == "5"
