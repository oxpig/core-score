"""Exercise the 2.8 chain-grouping fix inside OST's own interpreter."""

import os
from pathlib import Path
import shutil
import subprocess
import textwrap

from core_score.analysis import ost_worker


def test_minimum_overlap_and_restoration(tmp_path):
    executable = shutil.which(os.environ.get("CORE_SCORE_TEST_OST", "ost"))
    assert executable, "OST is required for the chain-grouping regression"
    script = tmp_path / "check_overlap.py"
    script.write_text(textwrap.dedent('''\
        import runpy
        import sys
        import ost
        from ost import geom, mol, seq
        from ost.mol.alg import chain_mapping

        guard = runpy.run_path(sys.argv[1])["minimum_chain_overlap"]
        if ost.VERSION != "2.8.0":
            before = dict(vars(chain_mapping))
            with guard(ost.VERSION):
                assert vars(chain_mapping) == before
            assert vars(chain_mapping) == before
            sys.exit(0)

        native_groups = chain_mapping._GroupSequences
        native_properties = chain_mapping._GetAlnPropsOne
        aligner = chain_mapping._Aligner(pep_gap_open=-11, pep_gap_ext=-1)

        def sequences(letters):
            result = []
            for i, text in enumerate(letters):
                name = str(i)
                sequence = seq.CreateSequence(name, text)
                entity = mol.CreateEntity()
                editor = entity.EditXCS()
                chain = editor.InsertChain(name)
                for j in range(len(text)):
                    residue = editor.AppendResidue(chain, "ALA")
                    editor.InsertAtom(residue, "CA", geom.Vec3(j, 0, 0))
                sequence.AttachView(entity.CreateFullView())
                result.append(sequence)
            return result

        peptide = mol.ChemType.AMINOACIDS
        # These unrelated peptides share a one-residue terminal overlap.
        unrelated = sequences(["MQLLDSSNLARRRRRRR", "RPPVKFIFPPPPLS"])
        assert len(native_groups(unrelated, 95, .1, aligner, peptide)) == 1
        with guard(ost.VERSION):
            assert len(chain_mapping._GroupSequences(unrelated, 95, .1, aligner, peptide)) == 2
            for kind, text in [(peptide, "ACDEFG"), (mol.ChemType.NUCLEOTIDES, "ACGT")]:
                groups = chain_mapping._GroupSequences(sequences([text, text]), 95, .1, aligner, kind)
                assert len(groups) == 1 and groups[0].GetCount() == 2

        class BrokenAligner:
            def Align(self, *args):
                raise RuntimeError("alignment failed")

        try:
            with guard(ost.VERSION):
                chain_mapping._GroupSequences(unrelated, 95, .1, BrokenAligner(), peptide)
        except RuntimeError as exc:
            assert str(exc) == "alignment failed"
        else:
            raise AssertionError("Alignment failure did not propagate")
        assert chain_mapping._GroupSequences is native_groups
        assert chain_mapping._GetAlnPropsOne is native_properties
        assert len(native_groups(unrelated, 95, .1, aligner, peptide)) == 1
        '''))
    result = subprocess.run(
        [executable, str(script), str(Path(ost_worker.__file__).resolve())],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
