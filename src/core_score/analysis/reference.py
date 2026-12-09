"""Optional comparison of every prediction against its ensemble's ground-truth structure.
The ligand RMSD and lDDT-PLI are reported as they are, and never enter CORE."""

import math
from core_score.outputs.files import diagnostic, fingerprint, write_json
from core_score.analysis.pairs import run_pair_tasks
from core_score.inputs.prepare import prepare
from core_score.inputs.structures import filter_records, ligand_residues, read_document


def evaluate_groups(groups, output, *, workers=1, timeout=None, radius_fallback=True):
    """Ligand RMSD and lDDT-PLI of each prepared prediction to its reference. Ensembles
    without a reference are skipped."""
    groups = [group for group in groups if "reference" in group]
    tasks, records, poses = [], [], {}
    for group in groups:
        destination = output / "references" / fingerprint(group["ensemble"])[:20] / "reference.cif"
        reference = prepare_reference(group["reference"], destination, timeout=timeout)
        for pose in group["poses"]:
            error = reference.get("error") or pose.get("error")
            if error:
                records.append(dict(ensemble=group["ensemble"], pose_id=pose["pose_id"], rmsd=None, error=error))
            else:
                tasks.append((dict(group, site="reference"), pose, reference))
                poses[(group["ensemble"], pose["pose_id"])] = pose
    for row, detail in run_pair_tasks(tasks, workers, timeout=timeout, radius_fallback=radius_fallback, lddt_pli=True):
        pose = poses[(row["ensemble"], row["pose_i"])]
        if pose["prepared"]["copies"] > 1:
            records.extend(copy_results(row, detail, pose))
        else:
            records.append(dict(row, pose_id=row["pose_i"], detail=detail))
    write_json(output / "reference_details.json", records)
    return [reference_result(record) for record in records]


def prepare_reference(reference, destination, timeout=None):
    """Preserve explicitly supplied benchmark ligand coordinates and connectivity."""
    if reference.get("ligand_path"):
        try:
            doc = read_document(reference["path"])
            filter_records(doc, set(ligand_residues(doc)), destination)
        except Exception as exc:
            return dict(reference, error=diagnostic("reference_preparation", exc, structure=reference["path"]))
        return dict(reference, prepared=dict(path=str(destination),
                    ligand_sdfs=[reference["ligand_path"]], copies=1))
    return prepare(reference, destination, timeout=timeout)


def copy_results(row, detail, pose):
    """Report each model copy, pairing RMSD and contacts to the same reference copy."""
    results = detail.get("ost_results", [])
    result = results[0] if results else {}
    rmsds = result.get("rmsd", {})
    contacts = result.get("lddt_pli", {})
    contact_scores = contacts.get("full_results", []) + contacts.get("assigned_scores", [])
    for copy in pose["prepared"]["copy_records"]:
        path = copy["pb_sdf"]
        matches = [s for s in rmsds.get("assigned_scores", []) if s.get("model_ligand") == path]
        record = dict(row, pose_id=row["pose_i"], copy_id=copy["copy_id"],
                      rmsd=None, lddt_pli=None, detail=detail)
        if len(matches) != 1 or not usable(matches[0].get("score")):
            reason = rmsds.get("model_ligand_unassigned_reason", {}).get(path)
            record["error"] = row.get("error") or f"No unique reference assignment for ligand copy {copy['copy_id']}: {reason}"
        else:
            match = matches[0]
            paired = [s for s in contact_scores if s.get("model_ligand") == path
                      and s.get("reference_ligand") == match.get("reference_ligand")
                      and usable(s.get("score"))]
            record.update(rmsd=match["score"], reference_ligand=match.get("reference_ligand"),
                          bb_rmsd=match.get("bb_rmsd"), lddt_lp=match.get("lddt_lp"), n_assigned=1)
            if paired:
                record.update(lddt_pli=paired[0]["score"], error="")
            else:
                record["error"] = "No lDDT-PLI result for the RMSD-assigned reference copy"
        yield record


def usable(value):
    return value is not None and math.isfinite(value)


def reference_result(record):
    """A pose's RMSD and lDDT-PLI to the reference. A failed or ambiguous comparison leaves
    both blank, with the reason."""
    error = record.get("error")
    def known(value):
        return value if not error and value is not None and math.isfinite(value) else None
    result = dict(ensemble=record["ensemble"], pose_id=record["pose_id"], rmsd=known(record.get("rmsd")),
                lddt_pli=known(record.get("lddt_pli")),
                error=(error["error"] if isinstance(error, dict) else error) or None)
    if "copy_id" in record:
        result["copy_id"] = record["copy_id"]
    return result
