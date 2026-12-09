import pytest
from core_score.inputs.structures import (
    atom_rows,
    filter_records,
    ligand_residues,
    read_document,
)


ATOMS = '''data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 C CA ALA A 1 1 A 1 1.123456 2 3
HETATM 2 N N UNK A 1 2 A 2 2.123456 2 3
HETATM 3 C C1 LIG B 2 . B 1 3.123456 2 3
HETATM 4 Na NA NA C 3 . C 1 4.123456 2 3
'''


@pytest.mark.parametrize('metadata', [
    '''loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
3 non-polymer
''',
    '''loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 UNK
''',
])
def test_polymer_heteroatoms_survive_without_entity_poly(tmp_path, metadata):
    source = tmp_path / 'source.cif'
    source.write_text(ATOMS + metadata)
    original = source.read_bytes()
    doc = read_document(source)
    ligands = ligand_residues(doc)
    assert {key[3] for key in ligands} == {'LIG', 'NA'}

    chosen = {key for key in ligands if key[3] == 'LIG'}
    destination = tmp_path / 'prepared.cif'
    before = atom_rows(doc)
    filter_records(doc, chosen, destination)
    after = atom_rows(read_document(destination))
    assert after == before[:3]
    assert source.read_bytes() == original
