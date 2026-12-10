import json
import shutil
from pathlib import Path
import pytest
from core_score.analysis.posebusters import run_posebusters
from core_score.inputs.inputs import load_inputs
from core_score.inputs.prepare import prepare_groups

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def ensembles(tmp_path):
    """Two ensembles of four poses each, from the two fixture structures."""
    smiles = json.loads((FIXTURES / "manifest.json").read_text())["smiles"]
    lines = ["ensemble,ligand,predictions,ligand_chain"]
    for name in ("a", "b"):
        for i in range(4):
            shutil.copy(FIXTURES / f"7wl4_pose{i % 2}.cif", tmp_path / f"{name}{i}.cif")
        lines.append(f"{name},{smiles},{name}*.cif,B")
    (tmp_path / "in.csv").write_text("\n".join(lines) + "\n")
    return load_inputs([tmp_path / "in.csv"])


def strip_paths(value, root):
    return json.loads(json.dumps(value, default=str).replace(str(root), "<root>"))


def test_parallel_preparation_matches_serial(ensembles, tmp_path):
    serial = prepare_groups(ensembles, tmp_path / "s", workers=1)
    parallel = prepare_groups(ensembles, tmp_path / "p", workers=2)
    assert strip_paths(serial, tmp_path / "s") == strip_paths(parallel, tmp_path / "p")


def test_parallel_posebusters_matches_serial(ensembles, tmp_path):
    prepared = prepare_groups(ensembles, tmp_path, workers=1)
    (tmp_path / "s").mkdir(), (tmp_path / "p").mkdir()
    serial = run_posebusters(prepared, tmp_path / "s", workers=1)
    parallel = run_posebusters(prepared, tmp_path / "p", workers=2)
    assert serial == parallel
    assert [r["pose_id"] for r in parallel] == [p["pose_id"] for g in prepared for p in g["poses"]]
