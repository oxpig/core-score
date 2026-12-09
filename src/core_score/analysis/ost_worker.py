"""Worker launched by `ost`, executing that installation's original ligand CLI.

Keep this file independent of the rest of core_score: OST may use a separate Python.
"""

import contextlib
import io
from multiprocessing.connection import Connection
import os
from pathlib import Path
import runpy
import sys
import traceback


def enable_full_bs_search(api):
    """Make the 2.8.0 CLI's full-search flag reach SCRMSDScorer.

    OpenStructure 2.8.0 accepts ``--full-bs-search`` but its stock CLI omits
    the corresponding constructor argument. The scorer itself supports the
    option, so set it at the class boundary inside OST's own Python process.
    """
    scoring_module = api.get("ligand_scoring_scrmsd")
    scorer = getattr(scoring_module, "SCRMSDScorer", None)
    if not callable(scorer):
        return False

    class SearchSCRMSDScorer(scorer):
        def __init__(self, *args, **kwargs):
            kwargs["full_bs_search"] = "--full-bs-search" in sys.argv
            super().__init__(*args, **kwargs)

    scoring_module.SCRMSDScorer = SearchSCRMSDScorer
    return True


@contextlib.contextmanager
def minimum_chain_overlap(version):
    """Backport OST's minimum alignment length for 2.8 chemical grouping.

    One or two matching residues can otherwise merge unrelated chains. The
    ligand scorer uses minimum chain lengths of six peptide or four nucleotide
    residues; OST 2.12 also applies these minima to the grouping alignments.
    """
    if version != "2.8.0":
        yield
        return
    from ost import mol
    from ost.mol.alg import chain_mapping
    native_groups = chain_mapping._GroupSequences
    native_properties = chain_mapping._GetAlnPropsOne

    def groups(sequences, identity, gaps, aligner, kind):
        minimum = 6 if kind == mol.ChemType.AMINOACIDS else 4

        def properties(alignment):
            identity, first_gaps, second_gaps = native_properties(alignment)
            if sum(a != "-" and b != "-" for a, b in alignment) < minimum:
                identity = float("-inf")
            return identity, first_gaps, second_gaps

        chain_mapping._GetAlnPropsOne = properties
        try:
            return native_groups(sequences, identity, gaps, aligner, kind)
        finally:
            chain_mapping._GetAlnPropsOne = native_properties

    chain_mapping._GroupSequences = groups
    try:
        yield
    finally:
        chain_mapping._GroupSequences = native_groups


def run_cli(api, ost, script, arguments):
    sys.argv = [str(script), *arguments]
    with minimum_chain_overlap(ost.VERSION):
        api["_Main"]()


def enable_tuple_residue_notation(api):
    """Keep OST 2.8's inconsistent residue pairs from breaking result output.

    The scorer returns ``inconsistent_residues`` as ``(reference, model)``
    tuples, while the stock CLI formats every item as if it were one residue.
    Preserve the pair as two qualified residue strings in the JSON result.
    """
    main = api.get("_Main")
    namespace = getattr(main, "__globals__", api)
    formatter = namespace.get("_QualifiedResidueNotation", api.get("_QualifiedResidueNotation"))
    if not callable(formatter):
        return False

    def qualified_residue(value):
        if isinstance(value, tuple) and len(value) == 2:
            return tuple(formatter(residue) for residue in value)
        return formatter(value)

    namespace["_QualifiedResidueNotation"] = qualified_residue
    api["_QualifiedResidueNotation"] = qualified_residue
    return True


def enable_float_binding_site_radius(api):
    """Convert OST 2.8's untyped ``--radius`` argument before scorer setup."""
    main = api.get("_Main")
    namespace = getattr(main, "__globals__", api)
    setup = namespace.get("_SetupSCRMSDScorer", api.get("_SetupSCRMSDScorer"))
    if not callable(setup):
        return False

    def setup_with_float_radius(model, model_ligands, reference, reference_ligands, args):
        args.radius = float(args.radius)
        return setup(model, model_ligands, reference, reference_ligands, args)

    namespace["_SetupSCRMSDScorer"] = setup_with_float_radius
    api["_SetupSCRMSDScorer"] = setup_with_float_radius
    return True


def serve(connection, ost, script, api):
    while True:
        try:
            arguments = connection.recv()
        except EOFError:
            break
        if arguments is None:
            break
        stdout, stderr = io.StringIO(), io.StringIO()
        original_argv = sys.argv
        had_traceback = hasattr(sys, "tracebacklimit")
        original_traceback = getattr(sys, "tracebacklimit", None)
        push_sink, pop_sink = ost.PushLogSink, ost.PopLogSink
        push_level, pop_level = ost.PushVerbosityLevel, ost.PopVerbosityLevel
        depths = [0, 0]

        def sink(value):
            push_sink(value)
            depths[0] += 1

        def unsink():
            pop_sink()
            depths[0] -= 1

        def level(value):
            push_level(value)
            depths[1] += 1

        def unlevel():
            pop_level()
            depths[1] -= 1

        ost.PushLogSink, ost.PopLogSink = sink, unsink
        ost.PushVerbosityLevel, ost.PopVerbosityLevel = level, unlevel
        code = 0
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                run_cli(api, ost, script, arguments)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            if code:
                print(str(exc), file=stderr)
        except BaseException:
            code = 1
            traceback.print_exc(file=stderr)
        finally:
            for _ in range(max(0, depths[0])):
                pop_sink()
            for _ in range(max(0, depths[1])):
                pop_level()
            ost.PushLogSink, ost.PopLogSink = push_sink, pop_sink
            ost.PushVerbosityLevel, ost.PopVerbosityLevel = push_level, pop_level
            sys.argv = original_argv
            if had_traceback:
                sys.tracebacklimit = original_traceback
            elif hasattr(sys, "tracebacklimit"):
                del sys.tracebacklimit
        connection.send((code, stdout.getvalue(), stderr.getvalue()))


def load_api():
    import ost
    root = Path(os.environ.get("OST_EXEC_DIR", Path(sys.prefix) / "libexec/openstructure"))
    script = root / "ost-compare-ligand-structures"
    api = runpy.run_path(str(script), init_globals={
        name: getattr(ost, name) for name in ("LogScript", "LogInfo", "LogWarning", "LogError")})
    if not callable(api.get("_Main")):
        raise RuntimeError("Installed OST ligand CLI has no callable _Main")
    enable_full_bs_search(api)
    if ost.VERSION == "2.8.0":
        enable_tuple_residue_notation(api)
        enable_float_binding_site_radius(api)
    return ost, script, api


def main():
    if sys.argv[1] == "--once":
        arguments = sys.argv[2:]
        ost, script, api = load_api()
        run_cli(api, ost, script, arguments)
        return
    connection = Connection(int(sys.argv[1]))
    try:
        ost, script, api = load_api()
    except BaseException:
        connection.send(dict(ready=False, error=traceback.format_exc()))
        connection.close()
        return
    connection.send(dict(ready=True))
    try:
        serve(connection, ost, script, api)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
