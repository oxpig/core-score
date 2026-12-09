from core_score.analysis.reference import copy_results, reference_result
from core_score.outputs.report import pose_row


def test_reference_copies_match_metrics_by_ligand_identity_not_list_order():
    pose = dict(ensemble="e", pose_id="p", prepared=dict(copy_records=[
        dict(copy_id="0", pb_sdf="a.sdf"), dict(copy_id="1", pb_sdf="b.sdf")]))
    row = dict(ensemble="e", pose_i="p", error="", rmsd=None, lddt_pli=None)
    result = dict(rmsd=dict(assigned_scores=[
        dict(model_ligand="a.sdf", reference_ligand="x.sdf", score=0.4),
        dict(model_ligand="b.sdf", reference_ligand="y.sdf", score=3.2)]),
        lddt_pli=dict(assigned_scores=[
            dict(model_ligand="b.sdf", reference_ligand="y.sdf", score=0.3),
            dict(model_ligand="a.sdf", reference_ligand="x.sdf", score=0.9)]))
    records = [reference_result(r) for r in copy_results(row, dict(ost_results=[result]), pose)]
    assert [(r['copy_id'], r['rmsd'], r['lddt_pli']) for r in records] == [('0', 0.4, 0.9), ('1', 3.2, 0.3)]
    measured = {(r['ensemble'], r['pose_id'], r['copy_id']): r for r in records}
    site_pose = dict(pose, prepared=dict(copy_records=[pose['prepared']['copy_records'][1]]))
    output = pose_row(dict(name="e_site_2"), site_pose, dict(core_score=0.8, _error=None), None, measured, False)
    assert (output['rmsd'], output['lddt_pli']) == (3.2, 0.3)


def test_reference_copies_do_not_mix_different_reference_assignments():
    pose = dict(prepared=dict(copy_records=[dict(copy_id="0", pb_sdf="a.sdf")]))
    row = dict(ensemble="e", pose_i="p", error="")
    result = dict(rmsd=dict(assigned_scores=[dict(model_ligand="a.sdf", reference_ligand="x.sdf", score=0.4)]),
                  lddt_pli=dict(assigned_scores=[dict(model_ligand="a.sdf", reference_ligand="y.sdf", score=0.9)]))
    [record] = copy_results(row, dict(ost_results=[result]), pose)
    assert reference_result(record)['rmsd'] is None
    assert 'RMSD-assigned' in record['error']
    result['lddt_pli']['full_results'] = [dict(model_ligand="a.sdf", reference_ligand="x.sdf", score=0.5)]
    [record] = copy_results(row, dict(ost_results=[result]), pose)
    assert reference_result(record)['lddt_pli'] == 0.5


def test_unassigned_copy_remains_unknown_with_reason():
    pose = dict(prepared=dict(copy_records=[dict(copy_id="0", pb_sdf="a.sdf")]))
    row = dict(ensemble="e", pose_i="p", error="")
    result = dict(rmsd=dict(assigned_scores=[], model_ligand_unassigned_reason={'a.sdf': ['identity', 'no match']}))
    [record] = copy_results(row, dict(ost_results=[result]), pose)
    assert reference_result(record)['rmsd'] is None
    assert 'identity' in record['error']
