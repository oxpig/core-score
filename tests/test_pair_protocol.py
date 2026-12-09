"""Every ensemble is compared once with full search, including on failure."""

from unittest.mock import patch

import pytest

from core_score.analysis.pairs import compare_groups


@pytest.mark.parametrize("successful_stage", [0, None])
def test_full_search_runs_once_and_keeps_failures(tmp_path, successful_stage):
    groups = [dict(ensemble=name, site="1", poses=[dict(pose_id=p) for p in "abcd"])
              for name in ("good", "retry")]
    calls = []

    def run(tasks, workers, **options):
        stage = len(calls)
        calls.append((tasks, options))
        result = []
        for i, (group, a, b) in enumerate(tasks):
            failed = group["ensemble"] == "retry" and stage != successful_stage and i == len(tasks) - 1
            row = dict(ensemble=group["ensemble"], site="1", pose_i=a["pose_id"], pose_j=b["pose_id"],
                       rmsd=None if failed else stage + 0.25, n_assigned=0 if failed else 1,
                       error="missing" if failed else "")
            result.append((row, dict(row)))
        return result

    with patch("core_score.analysis.pairs.run_pair_tasks", side_effect=run):
        rows = compare_groups(groups, tmp_path, workers=2)
    assert len(calls) == 1
    assert len(calls[0][0]) == 12
    assert [options["full_bs_search"] for _, options in calls] == [True]
    assert len(rows) == 12
    assert {r["rmsd"] for r in rows if r["ensemble"] == "good"} == {0.25}
    retry = [r for r in rows if r["ensemble"] == "retry"]
    assert {r["rmsd"] for r in retry if not r["error"]} == {0.25}
    assert sum(bool(r["error"]) for r in retry) == (successful_stage is None)
    assert (tmp_path / "failed_pairs.json").exists() == (successful_stage is None)


def test_coordinate_bond_conversion_preserves_atoms_and_edges(tmp_path):
    from core_score.analysis.ost import _ost_ligand_files

    source = tmp_path / "ligand.sdf"
    original = "M  V30 1 N 1.2345 2.3456 3.4567 0\nM  V30 BEGIN BOND\nM  V30 1 9 1 2\nM  V30 2 1 2 3\nM  V30 END BOND\n"
    source.write_text(original)
    [converted] = _ost_ligand_files([str(source)], tmp_path, "compatible")
    from pathlib import Path
    assert Path(converted).read_text() == original.replace("1 9 1 2", "1 8 1 2")
    assert source.read_text() == original
