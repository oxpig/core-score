from types import SimpleNamespace
import sys
from unittest.mock import patch
import pytest

from core_score.analysis.ost_worker import (
    enable_float_binding_site_radius,
    enable_full_bs_search,
    enable_tuple_residue_notation,
)


@pytest.mark.parametrize("full", [False, True])
def test_stock_ost_scorer_respects_full_bs_search(full):
    calls = []

    class Scorer:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    module = SimpleNamespace(SCRMSDScorer=Scorer)
    assert enable_full_bs_search({"ligand_scoring_scrmsd": module})
    with patch.object(sys, "argv", ["ost"] + (["--full-bs-search"] if full else [])):
        scorer = module.SCRMSDScorer("model", "target")
    assert isinstance(scorer, Scorer)
    assert calls == [(('model', 'target'), {"full_bs_search": full})]


def test_ost_worker_leaves_unknown_scorer_api_untouched():
    assert not enable_full_bs_search({})


def test_ost_280_tuple_residue_metadata_is_serializable():
    namespace = {"_QualifiedResidueNotation": lambda residue: residue.qualified_name}
    main = SimpleNamespace(__globals__=namespace)
    api = {"_Main": main, "_QualifiedResidueNotation": namespace["_QualifiedResidueNotation"]}
    assert enable_tuple_residue_notation(api)
    residue_a = SimpleNamespace(qualified_name="A.12.")
    residue_b = SimpleNamespace(qualified_name="B.18.")
    assert api["_QualifiedResidueNotation"]((residue_a, residue_b)) == ("A.12.", "B.18.")
    assert api["_QualifiedResidueNotation"](residue_a) == "A.12."
    assert namespace["_QualifiedResidueNotation"]((residue_a, residue_b)) == ("A.12.", "B.18.")


def test_ost_worker_leaves_unknown_residue_formatter_untouched():
    assert not enable_tuple_residue_notation({})


def test_ost_280_radius_argument_is_converted_to_float():
    calls = []
    namespace = {"_SetupSCRMSDScorer": lambda *args: calls.append(args) or "scorer"}
    api = {"_Main": SimpleNamespace(__globals__=namespace)}
    assert enable_float_binding_site_radius(api)
    args = SimpleNamespace(radius="6.0")
    result = namespace["_SetupSCRMSDScorer"]("model", [], "reference", [], args)
    assert result == "scorer"
    assert args.radius == 6.0
    assert calls[0][-1].radius == 6.0


def test_ost_worker_leaves_unknown_radius_setup_untouched():
    assert not enable_float_binding_site_radius({})
