"""Run OpenStructure's command-line actions. `ost` is found on PATH, and its chemical
library through OST's own discovery or OST_COMPOUNDS_CHEMLIB."""

import json
from functools import lru_cache
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from core_score.analysis import transport


INSTALL = "conda install -c conda-forge -c bioconda openstructure"
SYMMETRY_RETRY_LIMITS = (100_000, 1_000_000)


def require_ost():
    """Stop before any work when OpenStructure is not installed, saying how to install it."""
    if shutil.which("ost") is None:
        raise RuntimeError(f"OpenStructure's ost command was not found. Install it with: {INSTALL}")


class OSTError(RuntimeError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


@lru_cache(maxsize=4)
def contact_flag(executable):
    """OST 2.8 and later releases spell the added-contact option differently."""
    help_result = subprocess.run([executable, "compare-ligand-structures", "--help"],
                                 capture_output=True, text=True, check=True)
    for flag in ("--lddt-pli-add-mdl-contacts", "--lddt-pli-amc"):
        if flag in help_result.stdout:
            return flag
    raise RuntimeError("Installed OST does not expose the added-model-contact lDDT-PLI option")


def _ost_ligand_files(paths, directory, prefix):
    """Make OST-readable copies of V3000 ligands containing coordinate bonds.

    OpenStructure 2.8's SDF reader accepts bond codes 1-8 but not MDL V3000
    coordinate-bond code 9. Represent those edges as V3000 'any' bonds for
    atom-graph matching; coordinates and atom order are unchanged. Other
    files are passed through unchanged.
    """
    converted = []
    for index, path in enumerate(paths or []):
        source = Path(path)
        lines = source.read_text().splitlines()
        in_bonds = False
        changed = False
        output = []
        for line in lines:
            if line.startswith("M  V30 BEGIN BOND"):
                in_bonds = True
            elif line.startswith("M  V30 END BOND"):
                in_bonds = False
            if in_bonds and line.startswith("M  V30 "):
                fields = line[len("M  V30 "):].split()
                if len(fields) >= 4 and fields[1] == "9":
                    fields[1] = "8"
                    line = "M  V30 " + " ".join(fields)
                    changed = True
            output.append(line)
        if changed:
            destination = Path(directory) / (prefix + "_%d.sdf" % index)
            destination.write_text("\n".join(output) + "\n")
            converted.append(str(destination))
        else:
            converted.append(str(source))
    return converted


def execute(arguments, timeout=None):
    """Run `ost <arguments> -o <file>` and return its JSON output with the execution record."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "ost.json"
        try:
            execution = transport.run(arguments, output, timeout)
        except subprocess.TimeoutExpired as exc:
            raise OSTError(f"TimeoutExpired: {exc}", dict(arguments=list(map(str, arguments)), timeout=timeout)) from exc
        if not output.exists():
            raise OSTError(execution["stderr"].strip() or
                           f"OST exited with code {execution['returncode']}", execution)
        try:
            result = json.loads(output.read_text())
        except (ValueError, OSError) as exc:
            raise OSTError(f"Invalid OST output: {exc}", execution) from exc
        return result, execution


def compare_ligands(model, reference, timeout=None, radius=4.0, lddt_pli=False,
                    full_results=False, *, full_bs_search=False):
    """`ost compare-ligand-structures` result for one model/reference pair of prepared structures.
    lDDT-PLI is only computed when asked for, since CORE uses RMSD alone."""
    with tempfile.TemporaryDirectory(prefix="core_ost_ligands_") as directory:
        model_ligands = _ost_ligand_files(model["ligand_sdfs"], directory, "model")
        reference_ligands = _ost_ligand_files(reference["ligand_sdfs"], directory, "reference")
        arguments = ["compare-ligand-structures", "-m", model["path"]]
        if model_ligands:
            arguments += ["-ml", *model_ligands]
        arguments += ["-r", reference["path"]]
        if reference_ligands:
            arguments += ["-rl", *reference_ligands]
        arguments += ["--fault-tolerant", "--rmsd"]
        if full_results:
            arguments.append("--full-results")
        if lddt_pli:
            arguments += ["--lddt-pli", contact_flag(shutil.which("ost") or "ost")]
        if full_bs_search and not lddt_pli:
            arguments.append("--full-bs-search")
        if radius != 4.0:
            arguments += ["--radius", radius]
        symmetry_attempts = []
        for limit in (None, *SYMMETRY_RETRY_LIMITS):
            command = arguments if limit is None else [*arguments, "--max-symmetries", str(limit)]
            result, execution = execute(command, timeout)
            if execution["returncode"] or result.get("status") != "SUCCESS":
                result["status"] = "FAILURE"
                result.setdefault("exception", execution["stderr"][-2000:] or "OST did not report success")
            limited = result.get("status") == "SUCCESS" and symmetry_limit_reached(result)
            symmetry_attempts.append(dict(max_symmetries=limit, limit_reached=limited, execution=dict(execution)))
            if not limited:
                break
    if len(symmetry_attempts) > 1:
        execution["symmetry_attempts"] = symmetry_attempts
    # Keep ligand identities stable when a compatibility copy was used. Reference
    # evaluation joins RMSD and lDDT-PLI assignments by the original ligand path.
    originals = dict(zip(model_ligands + reference_ligands,
                         model["ligand_sdfs"] + reference["ligand_sdfs"]))
    for metric in ("rmsd", "lddt_pli"):
        scores = result.get(metric, {})
        for collection in ("assigned_scores", "full_results"):
            for score in scores.get(collection, []):
                for field in ("model_ligand", "reference_ligand"):
                    if field in score:
                        score[field] = originals.get(score[field], score[field])
        for field in ("model_ligand_unassigned_reason", "reference_ligand_unassigned_reason"):
            if field in scores:
                scores[field] = {originals.get(path, path): reason for path, reason in scores[field].items()}
    result["_execution"] = execution
    return result


def symmetry_limit_reached(result):
    """Retry only OST's explicit symmetry-limit reason, never a graph/pocket error."""
    for metric in ("rmsd", "lddt_pli"):
        scores = result.get(metric, {})
        for field in ("model_ligand_unassigned_reason", "reference_ligand_unassigned_reason"):
            if any(isinstance(reason, (list, tuple)) and reason and reason[0] == "symmetries"
                   for reason in scores.get(field, {}).values()):
                return True
    return False


def superpose(model_path, reference_path, timeout=None):
    """OST rigid superposition of matched protein C-alpha atoms, model onto reference."""
    result, execution = execute(
        ["compare-structures", "-m", model_path, "-r", reference_path,
         "--rigid-scores", "--fault-tolerant"], timeout
    )
    if execution["returncode"] or result.get("status") != "SUCCESS" or result.get("transform") is None:
        raise OSTError(
            f"OST rigid superposition failed (status {result.get('status')}); chains may not map",
            dict(execution, ost_results=result),
        )
    return dict(transform=np.asarray(result["transform"], dtype=float),
                rmsd=result.get("rmsd"), chain_mapping=result.get("chain_mapping") or {})
