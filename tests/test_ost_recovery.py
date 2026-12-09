"""Recover missing CIF metadata and explicit symmetry limits without masking other errors."""
import copy
import json
from unittest.mock import patch
import numpy as np
import pytest
from core_score.analysis import ost


def reply(reason=None):
    return dict(status="SUCCESS", rmsd=dict(
        assigned_scores=[] if reason else [dict(score=0.3)],
        model_ligand_unassigned_reason={"ligand": [reason, "diagnostic"]} if reason else {}))


def run_replies(results, tmp_path):
    calls = []
    def execute(args, timeout):
        calls.append(args)
        return copy.deepcopy(results[len(calls)-1]), dict(returncode=0, stdout="", stderr="")
    ligand=tmp_path / "verified.sdf"
    ligand.write_text("verified test molecule\n")
    pose=dict(path="pose.cif", ligand_sdfs=[str(ligand)])
    with patch.object(ost, "execute", execute):
        result=ost.compare_ligands(pose, pose, 12)
    return result, calls


def test_symmetry_retry_preserves_input_and_stops_after_success(tmp_path):
    result,calls=run_replies([reply("symmetries"),reply()], tmp_path)
    assert len(calls)==2
    assert calls[1]==calls[0]+["--max-symmetries","100000"]
    assert result['rmsd']['assigned_scores'][0]['score']==0.3
    assert len(result['_execution']['symmetry_attempts'])==2
    json.dumps(result)  # Nested execution evidence must stay serializable.


def test_symmetry_retry_is_bounded_and_keeps_unknown_result(tmp_path):
    result,calls=run_replies([reply("symmetries")]*3, tmp_path)
    assert len(calls)==3 and calls[-1][-1]=='1000000'
    assert not result['rmsd']['assigned_scores']


@pytest.mark.parametrize('reason',[None,'identity','target_binding_site','model_binding_site'])
def test_other_results_do_not_trigger_symmetry_retry(reason, tmp_path):
    result,calls=run_replies([reply(reason)], tmp_path)
    assert len(calls)==1
    assert 'symmetry_attempts' not in result['_execution']


def test_alignment_requests_fault_tolerant_metadata_reader():
    def execute(args,timeout):
        assert '--fault-tolerant' in args and '--rigid-scores' in args
        return dict(status='SUCCESS',transform=np.eye(4).tolist(),rmsd=0.2), dict(returncode=0)
    with patch.object(ost,'execute',execute):
        result=ost.superpose('a.cif','b.cif',10)
    np.testing.assert_array_equal(result['transform'],np.eye(4))


def test_alignment_still_rejects_unusable_transform():
    with patch.object(ost,'execute',return_value=(dict(status='SUCCESS',transform=None),dict(returncode=0))):
        with pytest.raises(ost.OSTError):
            ost.superpose('a.cif','b.cif',10)


def test_full_search_is_explicit_and_not_used_for_reference_scoring(tmp_path):
    calls = []
    def execute(args, timeout):
        calls.append(args)
        return reply(), dict(returncode=0, stdout='', stderr='')
    ligand=tmp_path / 'ligand.sdf'
    ligand.write_text('verified test molecule\n')
    pose = dict(path='pose.cif', ligand_sdfs=[str(ligand)])
    with patch.object(ost, 'execute', execute), patch.object(ost, 'contact_flag', return_value='--lddt-pli-add-mdl-contacts'):
        ost.compare_ligands(pose, pose)
        ost.compare_ligands(pose, pose, lddt_pli=True)
        ost.compare_ligands(pose, pose, full_bs_search=True)
    assert '--full-bs-search' not in calls[0]
    assert '--full-bs-search' in calls[2]
    assert '--full-bs-search' not in calls[1]
    assert '--full-results' not in calls[0] and '--full-results' not in calls[1]
    assert '--lddt-pli-add-mdl-contacts' in calls[1]


@pytest.mark.parametrize('flag', ['--lddt-pli-amc', '--lddt-pli-add-mdl-contacts'])
def test_reference_contact_penalty_supported_for_both_ost_clis(flag, tmp_path):
    from subprocess import CompletedProcess
    ost.contact_flag.cache_clear()
    help_result = CompletedProcess([], 0, stdout='options: ' + flag)
    with patch.object(ost.subprocess, 'run', return_value=help_result), patch.object(
            ost, 'execute', return_value=(reply(), dict(returncode=0, stdout='', stderr=''))) as execute:
        ligand=tmp_path / 'ligand.sdf'
        ligand.write_text('verified test molecule\n')
        pose = dict(path='pose.cif', ligand_sdfs=[str(ligand)])
        ost.compare_ligands(pose, pose, lddt_pli=True)
    arguments = execute.call_args.args[0]
    assert flag in arguments and '--lddt-pli' in arguments
    ost.contact_flag.cache_clear()


def test_reference_scoring_does_not_silently_omit_contact_penalty():
    from subprocess import CompletedProcess
    ost.contact_flag.cache_clear()
    with patch.object(ost.subprocess, 'run', return_value=CompletedProcess([], 0, stdout='--lddt-pli')):
        with pytest.raises(RuntimeError, match='added-model-contact'):
            ost.contact_flag('ost')


def test_compatibility_ligand_keeps_original_identity_in_reference_results(tmp_path):
    ligand = tmp_path / 'coordinate_bond.sdf'
    ligand.write_text('M  V30 BEGIN BOND\nM  V30 1 9 1 2\nM  V30 END BOND\n')
    pose = dict(path='pose.cif', ligand_sdfs=[str(ligand)])

    def execute(args, timeout):
        model_path, reference_path = args[args.index('-ml') + 1], args[args.index('-rl') + 1]
        assert model_path != str(ligand) and reference_path != str(ligand)
        score = dict(model_ligand=model_path, reference_ligand=reference_path, score=0.3)
        return dict(status='SUCCESS', rmsd=dict(assigned_scores=[dict(score)]),
                    lddt_pli=dict(full_results=[dict(score)],
                                  model_ligand_unassigned_reason={model_path: ['reason']})), dict(returncode=0, stderr='')

    with patch.object(ost, 'execute', execute), patch.object(ost, 'contact_flag', return_value='--lddt-pli-amc'):
        result = ost.compare_ligands(pose, pose, lddt_pli=True, full_results=True)
    for score in [result['rmsd']['assigned_scores'][0], result['lddt_pli']['full_results'][0]]:
        assert score['model_ligand'] == score['reference_ligand'] == str(ligand)
    assert result['lddt_pli']['model_ligand_unassigned_reason'] == {str(ligand): ['reason']}
