"""Item M3.5: the Norman 2019 preprocessing, on a synthetic raw directory.

The real input is a 1.1 GB git-ignored matrix, so these tests build a tiny GSE133344-shaped raw
directory in `tmp_path` instead: the same three gzipped files, the same market-matrix orientation
(genes x cells) and the same `guide_identity` grammar.

The thing most worth testing is not arithmetic, it is **alignment**: that after a cell is dropped,
the surviving rows still carry their own perturbation labels. A misalignment there gives every cell
its neighbour's perturbation, and no number downstream looks wrong -- the matrix is the right shape,
the metrics all compute, and every biological conclusion is noise. So the fixture is built with a
low-count cell deliberately in the MIDDLE, where an off-by-one shows.
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.perturbseq import load_norman2019

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess_norman import parse_guide_identity

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "preprocess_norman.py"


# --------------------------------------------------------------------------------------------
# the guide-identity grammar
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "expected"), [
    # a gene paired with a negative control is a SINGLE, not a double
    ("ARID1A_NegCtrl0__ARID1A_NegCtrl0", ("ARID1A",)),
    ("NegCtrl0_BAK1__NegCtrl0_BAK1", ("BAK1",)),          # control first, gene second
    # two genes is a double, returned sorted
    ("SET_KLF1__SET_KLF1", ("KLF1", "SET")),
    ("CEBPE_RUNX1T1__CEBPE_RUNX1T1", ("CEBPE", "RUNX1T1")),
    # both guides are negative controls -> a control cell
    ("NegCtrl10_NegCtrl0__NegCtrl10_NegCtrl0", ()),
    ("NegCtrl0_NegCtrl0__NegCtrl0_NegCtrl0", ()),
    # the six replicate-suffixed labels collapse onto their base condition
    ("TGFBR2_IGDCC3__TGFBR2_IGDCC3_2", ("IGDCC3", "TGFBR2")),
    ("HOXC13_NegCtrl0__HOXC13_NegCtrl0_1", ("HOXC13",)),
    ("ZBTB10_NegCtrl0__ZBTB10_NegCtrl0_2", ("ZBTB10",)),
])
def test_parse_guide_identity_on_real_label_shapes(label, expected):
    """Every case here is a label copied out of GSE133344_filtered_cell_identities.csv.gz."""
    assert parse_guide_identity(label) == expected


def test_the_replicate_suffix_does_not_become_a_perturbed_gene():
    """Splitting on the wrong separator puts `1` and `2` in the gene list.

    Reading the second half of `TGFBR2_IGDCC3__TGFBR2_IGDCC3_2` yields a third token `2`, which then
    appears as a perturbed gene and as a third perturbation in a task whose action space is defined
    as at most two genes.
    """
    got = parse_guide_identity("TGFBR2_IGDCC3__TGFBR2_IGDCC3_2")
    assert "2" not in got and len(got) == 2


def test_splitting_on_the_double_underscore_alone_would_be_wrong():
    """Non-vacuity: names the specific earlier defect, so a revert fails here loudly.

    `__`-only splitting leaves `ARID1A_NegCtrl0` as one token, which starts with neither control
    prefix, so the control is never dropped and the gene is named `ARID1A_NegCtrl0`.
    """
    assert parse_guide_identity("ARID1A_NegCtrl0__ARID1A_NegCtrl0") == ("ARID1A",)
    assert all("_" not in g for g in parse_guide_identity("SET_KLF1__SET_KLF1"))


def test_a_label_is_a_set_so_the_guide_order_does_not_split_a_condition():
    assert parse_guide_identity("SET_KLF1__SET_KLF1") == parse_guide_identity("KLF1_SET__KLF1_SET")


# --------------------------------------------------------------------------------------------
# a synthetic raw directory
# --------------------------------------------------------------------------------------------

# The synthetic cells. `c2` is the low-count one, deliberately in the MIDDLE: an alignment error
# shows as a shift in everything after it. `c6` carries the same gene *proportions* as `c1` at ten
# times the library size, which is what makes the normalisation testable after HVG restriction.
N_GENES = 20
GENE_NAMES = [f"GENE{i}" for i in range(N_GENES)]
CELLS = [
    ("c0", "NegCtrl0_NegCtrl0__NegCtrl0_NegCtrl0", 1.0),       # control
    ("c1", "AAA_NegCtrl0__AAA_NegCtrl0", 1.0),                  # single AAA
    ("c2", "BBB_NegCtrl0__BBB_NegCtrl0", 0.002),                # single BBB, DROPPED (low counts)
    ("c3", "AAA_BBB__AAA_BBB", 1.0),                            # double AAA+BBB
    ("c4", "CCC_NegCtrl0__CCC_NegCtrl0", 1.0),                  # single CCC
    ("c5", "NegCtrl1_NegCtrl0__NegCtrl1_NegCtrl0", 1.0),        # control
    ("c6", "AAA_NegCtrl0__AAA_NegCtrl0", 10.0),                 # AAA again, 10x the library
]
# One profile per condition, so that a row carrying its neighbour's label is a row with the wrong
# numbers in it rather than an indistinguishable copy.
_PROFILES = {
    (): 0, ("AAA",): 1, ("BBB",): 2, ("AAA", "BBB"): 3, ("CCC",): 4,
}


def _profile(genes: tuple[str, ...]) -> np.ndarray:
    """A fixed, condition-specific count profile over the 20 genes."""
    rng = np.random.default_rng(1000 + _PROFILES[genes])
    return rng.integers(1, 400, size=N_GENES).astype(np.int64)


def write_raw(tmp_path: Path, cells=CELLS) -> Path:
    """A GSE133344-shaped raw directory: genes x cells market matrix plus the two tables."""
    raw = tmp_path / "raw"
    raw.mkdir()
    n_g, n_c = len(GENE_NAMES), len(cells)

    x = np.zeros((n_g, n_c), dtype=np.int64)
    for j, (_, label, scale) in enumerate(cells):
        col = np.maximum(1, np.round(_profile(parse_guide_identity(label)) * scale))
        x[:, j] = col.astype(np.int64)

    lines = [f"{i + 1} {j + 1} {x[i, j]}" for i in range(n_g) for j in range(n_c) if x[i, j]]
    mtx = ["%%MatrixMarket matrix coordinate integer general",
           f"{n_g} {n_c} {len(lines)}", *lines]
    with gzip.open(raw / "GSE133344_filtered_matrix.mtx.gz", "wt") as fh:
        fh.write("\n".join(mtx) + "\n")
    with gzip.open(raw / "GSE133344_filtered_genes.tsv.gz", "wt") as fh:
        fh.write("\n".join(GENE_NAMES) + "\n")
    with gzip.open(raw / "GSE133344_filtered_barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(c[0] for c in cells) + "\n")
    with gzip.open(raw / "GSE133344_filtered_cell_identities.csv.gz", "wt") as fh:
        fh.write("cell_barcode,guide_identity,read_count\n")
        for bc, label, _ in cells:
            fh.write(f"{bc},{label},0\n")
    return raw


def run_script(raw: Path, out: Path, *extra: str, min_counts: int = 1000, n_hvg: int = 5):
    """Run the script. `--results-root` always points into the test's own directory.

    The script writes a provenance record under `<results-root>/_smoke/norman-preprocess`, and its
    default root is the repository's `results/`. A test run must never land there: these counts
    are of seven synthetic cells, and a record carrying them would sit in the tree a paper number
    is read from.
    """
    cmd = [sys.executable, str(SCRIPT), "--raw", str(raw), "--out", str(out),
           "--min-counts", str(min_counts), "--n-hvg", str(n_hvg),
           "--results-root", str(out.parent / "results"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), check=False)


def record_of(out: Path) -> dict:
    path = out.parent / "results/_smoke/norman-preprocess/Perturb-seq/preprocess/seed_0.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    """Run the script once; several tests read the same output."""
    tmp = tmp_path_factory.mktemp("norman")
    raw = write_raw(tmp)
    out = tmp / "p.npz"
    proc = run_script(raw, out)
    if proc.returncode != 0:
        pytest.fail(f"preprocess_norman.py exited {proc.returncode}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return out, proc


def test_the_script_runs_and_writes_a_loadable_file(processed):
    out, _ = processed
    assert out.is_file()
    d = load_norman2019(out)
    assert d.n_cells == 6          # one of the seven was below the count threshold
    assert 5 <= d.n_genes <= N_GENES


def test_the_dropped_cell_is_the_low_count_one_and_the_rest_keep_their_own_labels(processed):
    """The alignment test this file exists for.

    `c2` is the only cell under the threshold and it sits in the middle, so a label list that was
    not re-indexed after the filter would shift every later cell's perturbation by one: c3 would
    read as BBB, c4 as AAA+BBB and c5 as CCC, and nothing about the file's shape would object.
    """
    out, _ = processed
    d = load_norman2019(out)
    assert d.perturbations == ((), ("AAA",), ("AAA", "BBB"), ("CCC",), (), ("AAA",))
    assert ("BBB",) not in d.conditions()          # c2 was BBB's only cell
    assert d.control_mask().tolist() == [True, False, False, False, True, False]


def test_the_counts_in_provenance_are_measured_not_assumed(processed):
    out, _ = processed
    prov = load_norman2019(out).provenance
    assert prov["n_cells_raw"] == 7
    assert prov["n_genes_raw"] == N_GENES
    assert prov["n_cells_after_min_counts"] == 6
    assert prov["n_cells"] == 6
    assert prov["n_control_cells"] == 2
    assert prov["n_conditions"] == 3               # AAA, CCC, AAA+BBB
    assert prov["n_singles"] == 2
    assert prov["n_doubles"] == 1
    assert prov["min_total_counts_observed"] == 20.0      # c2, which the filter then removed
    assert prov["is_subset"] is False


def test_normalisation_removes_the_library_size(processed):
    """`c6` is `c1` at ten times the depth, so after CP10K the two rows must be identical.

    Tested this way rather than by checking that each row sums to 10,000: the HVG step runs *after*
    normalisation and keeps a subset of the columns, so the retained part of a normalised row sums
    to less than the target by design. Comparing two cells with the same proportions is the part
    that survives the restriction -- and it fails if `normalize_total` is dropped, reordered after
    `log1p`, or given the wrong target.
    """
    out, _ = processed
    d = load_norman2019(out)
    c1, c6 = d.expression[1], d.expression[5]
    np.testing.assert_allclose(c1, c6, rtol=2e-3, atol=2e-3)
    # non-vacuity: the two are NOT equal in raw counts, and other conditions are not equal to c1
    assert not np.allclose(c1, d.expression[3], rtol=0.05)


def test_the_values_are_logs_and_not_counts(processed):
    out, _ = processed
    d = load_norman2019(out)
    assert d.expression.min() >= 0.0
    assert d.expression.max() < 20.0          # log1p of a CP10K value, never a raw count
    assert d.expression.dtype == np.float32


def test_a_cell_with_no_identity_row_is_dropped_before_anything_else(tmp_path):
    """An unlabelled cell is neither a control nor a perturbation, and must not join the controls."""
    cells = [*CELLS, ("c7", "CCC_NegCtrl0__CCC_NegCtrl0", 1.0)]
    raw = write_raw(tmp_path, cells=cells)
    # remove c7's identity row, keeping it in the matrix and the barcode list
    ident = raw / "GSE133344_filtered_cell_identities.csv.gz"
    with gzip.open(ident, "rt") as fh:
        kept = [ln for ln in fh if not ln.startswith("c7,")]
    with gzip.open(ident, "wt") as fh:
        fh.write("".join(kept))

    out = tmp_path / "p.npz"
    proc = run_script(raw, out)
    assert proc.returncode == 0, proc.stderr
    prov = load_norman2019(out).provenance
    assert prov["n_cells_raw"] == 8
    assert prov["n_unlabelled_dropped"] == 1
    assert prov["n_cells"] == 6
    assert prov["n_control_cells"] == 2            # not 3


def test_the_hvg_step_selects_and_the_output_is_restricted_to_them(tmp_path):
    raw = write_raw(tmp_path)
    out = tmp_path / "p.npz"
    proc = run_script(raw, out, n_hvg=5)
    assert proc.returncode == 0, proc.stderr
    d = load_norman2019(out)
    # scanpy's seurat flavour bins genes by mean expression and keeps whole bins, so it returns AT
    # LEAST the requested number. The contract tested here is that selection happened and the output
    # is restricted to what was selected -- not an exact count scanpy does not promise.
    assert 5 <= d.n_genes < N_GENES
    assert len(d.genes) == d.n_genes
    assert set(d.genes) <= set(GENE_NAMES)
    assert len(set(d.genes)) == d.n_genes


def test_max_cells_marks_its_output_as_a_subset(tmp_path):
    """`--max-cells` changes which genes are HVGs, so its output must never pass as the real one."""
    raw = write_raw(tmp_path)
    out = tmp_path / "p.npz"
    proc = run_script(raw, out, "--max-cells", "4")
    assert proc.returncode == 0, proc.stderr
    prov = load_norman2019(out).provenance
    assert prov["is_subset"] is True
    assert prov["n_cells"] <= 4


def test_a_missing_raw_file_is_refused_with_the_fetch_instructions(tmp_path):
    raw = write_raw(tmp_path)
    (raw / "GSE133344_filtered_matrix.mtx.gz").unlink()
    proc = run_script(raw, tmp_path / "p.npz")
    assert proc.returncode != 0
    assert "fetch_norman.sh" in proc.stdout + proc.stderr


def test_a_barcode_count_that_disagrees_with_the_matrix_is_refused(tmp_path):
    """Silently zipping a 6-column matrix against 5 barcodes is the same misalignment, upstream."""
    raw = write_raw(tmp_path)
    with gzip.open(raw / "GSE133344_filtered_barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(c[0] for c in CELLS[:-1]) + "\n")
    proc = run_script(raw, tmp_path / "p.npz")
    assert proc.returncode != 0
    assert "barcodes" in proc.stdout + proc.stderr


def test_the_record_carries_the_git_state_so_a_dirty_build_is_visible(processed):
    out, _ = processed
    prov = load_norman2019(out).provenance
    assert isinstance(prov["git_sha"], str) and len(prov["git_sha"]) == 40
    assert isinstance(prov["git_dirty"], bool)
    assert prov["scanpy"]


def test_provenance_is_json_and_holds_no_absolute_user_path(processed):
    """The processed matrix travels between clusters; a home directory in it is a leak."""
    out, _ = processed
    with np.load(out, allow_pickle=False) as z:
        text = str(z["provenance"])
    json.loads(text)
    assert "/Users/" not in text and "/home/" not in text


# --------------------------------------------------------------------------------------------
# The provenance record. DEV-011 corrects the paper's dataset sentence, so its counts have to come
# from a committed record rather than from a terminal (instruction 019 §1).
# --------------------------------------------------------------------------------------------


def test_the_run_writes_a_smoke_record_with_the_measured_counts(processed):
    out, _ = processed
    rec = record_of(out)
    assert rec["experiment"] == "_smoke/norman-preprocess"
    assert rec["task"] == "Perturb-seq" and rec["method"] == "preprocess" and rec["seed"] == 0
    assert rec["metrics"]["n_cells"] == 6
    assert rec["metrics"]["n_conditions"] == 3
    assert rec["metrics"]["n_perturbed_genes"] == 3            # AAA, BBB, CCC
    assert rec["extra"]["provenance"]["n_doubles"] == 1


def test_the_record_is_under_smoke_so_it_can_never_be_aggregated(processed):
    """It is a property of the dataset, not a seeded measurement, so it must stay out of a table.

    `latentflow/stats/aggregate.py` globs an experiment's `seed_*.json`; what keeps this record out
    of every aggregate is the `_smoke/` prefix on the experiment name, which no table or figure
    reads. If the prefix were dropped, one record under seed 0 would look like a one-seed result.
    """
    out, _ = processed
    rec = record_of(out)
    assert rec["experiment"].startswith("_smoke/")
    assert not list((out.parent / "results").glob("main*"))


def test_the_record_names_the_bytes_it_was_computed_from(processed):
    """A dataset count is only provenance if it says which file produced it."""
    out, _ = processed
    digests = record_of(out)["config"]["source_sha256"]
    assert set(digests) == {"GSE133344_filtered_matrix.mtx.gz", "GSE133344_filtered_genes.tsv.gz",
                            "GSE133344_filtered_barcodes.tsv.gz",
                            "GSE133344_filtered_cell_identities.csv.gz"}
    for name, digest in digests.items():
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef"), name
    # Each file is hashed as itself, not as whatever was hashed last.
    assert len(set(digests.values())) == 4


def test_the_digest_is_the_real_sha256_of_the_file(tmp_path):
    import hashlib

    from preprocess_norman import sha256_file
    f = tmp_path / "x.bin"
    payload = b"norman" * 100_000               # bigger than one 1 MiB read, so chunking is tested
    f.write_bytes(payload)
    assert sha256_file(f) == hashlib.sha256(payload).hexdigest()


def test_the_record_holds_no_absolute_user_path(processed):
    out, _ = processed
    text = json.dumps(record_of(out))
    assert "/Users/" not in text and "/home/" not in text


def test_max_cells_writes_no_record_because_its_counts_are_of_a_subset(tmp_path):
    raw = write_raw(tmp_path)
    out = tmp_path / "p.npz"
    proc = run_script(raw, out, "--max-cells", "4")
    assert proc.returncode == 0, proc.stderr
    assert not (out.parent / "results").exists()
    assert "no results record" in proc.stdout


def test_no_record_suppresses_the_record(tmp_path):
    raw = write_raw(tmp_path)
    out = tmp_path / "p.npz"
    proc = run_script(raw, out, "--no-record")
    assert proc.returncode == 0, proc.stderr
    assert not (out.parent / "results").exists()


# --------------------------------------------------------------------------------------------
# The label census: the quantities DEV-011 uses to say where the appendix's 287 and 112 came from.
# --------------------------------------------------------------------------------------------


def _census(labels):
    from preprocess_norman import guide_identity_census
    return guide_identity_census({f"bc{i}": lab for i, lab in enumerate(labels)})


def test_the_census_counts_labels_not_cells():
    """287 is a count of label strings, which is exactly why it is not a count of conditions."""
    c = _census(["AAA_NegCtrl0__AAA_NegCtrl0"] * 5 + ["BBB_CCC__BBB_CCC"])
    assert c["n_guide_identity_strings"] == 2
    assert c["n_non_control_guide_strings"] == 2


def test_the_census_separates_the_pure_control_labels():
    c = _census(["NegCtrl0_NegCtrl1__NegCtrl0_NegCtrl1", "NegCtrl2_NegCtrl3__NegCtrl2_NegCtrl3",
                 "AAA_NegCtrl0__AAA_NegCtrl0"])
    assert c["n_control_guide_identity_strings"] == 2
    assert c["n_non_control_guide_strings"] == 1


def test_the_whole_label_token_count_picks_up_the_replicate_digits():
    """This is the pair of numbers DEV-011 argues from, and they must differ by the digits.

    One condition written twice, the second with a replicate suffix. Reading only the first half of
    each label sees two genes; reading the whole label also sees `2` and counts three -- the
    mechanism by which a gene count comes out too high.
    """
    c = _census(["AAA_BBB__AAA_BBB", "AAA_BBB__AAA_BBB_2"])
    assert c["n_non_control_tokens"] == 2
    assert c["n_non_control_tokens_whole_label"] == 3


def test_the_two_token_counts_agree_when_no_label_carries_a_suffix():
    c = _census(["AAA_BBB__AAA_BBB", "CCC_NegCtrl0__CCC_NegCtrl0"])
    assert c["n_non_control_tokens"] == c["n_non_control_tokens_whole_label"] == 3


def test_the_action_space_is_the_control_plus_singles_plus_pairs(processed):
    """The denominator of any "fraction of the action space measured" figure.

    Three perturbed genes give 1 + 3 + 3 = 7 sets, of which the empty set and the three measured
    conditions are present.
    """
    prov = load_norman2019(processed[0]).provenance
    assert prov["n_perturbed_genes"] == 3
    assert prov["action_space_size"] == 7
    assert prov["n_measured_conditions"] == 4          # 3 conditions + the control


def test_the_lean_reader_agrees_with_scipy_mmread(tmp_path):
    """`read_raw` builds CSR by counting instead of going through COO, to fit 15 GB.

    The saving is only safe because the file is column-major, so the reader is pinned against the
    implementation it replaced on a matrix small enough for both.
    """
    import gzip
    import numpy as np
    import scipy.io as sio
    import scipy.sparse as sp

    from scripts.preprocess_norman import read_raw

    rng = np.random.default_rng(0)
    n_genes, n_cells = 7, 5
    dense = (rng.random((n_genes, n_cells)) < 0.4) * rng.integers(1, 9, (n_genes, n_cells))
    raw = tmp_path / "data"
    raw.mkdir()
    # writeMM's layout: one header, then entries grouped by column in ascending order.
    with gzip.open(raw / "GSE133344_filtered_matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n")
        nz = [(r + 1, c + 1, int(dense[r, c]))
              for c in range(n_cells) for r in range(n_genes) if dense[r, c]]
        fh.write(f"{n_genes} {n_cells} {len(nz)}\n")
        for r, c, v in nz:
            fh.write(f"{r} {c} {v}\n")
    with gzip.open(raw / "GSE133344_filtered_genes.tsv.gz", "wt") as fh:
        fh.write("".join(f"G{i}\tG{i}\n" for i in range(n_genes)))
    with gzip.open(raw / "GSE133344_filtered_barcodes.tsv.gz", "wt") as fh:
        fh.write("".join(f"BC{i}\n" for i in range(n_cells)))
    (raw / "GSE133344_filtered_cell_identities.csv.gz").write_bytes(gzip.compress(b"x\n"))

    x, genes, barcodes = read_raw(raw, verbose=False)
    with gzip.open(raw / "GSE133344_filtered_matrix.mtx.gz", "rb") as fh:
        reference = sp.csr_matrix(sio.mmread(fh).T)
    assert x.shape == reference.shape == (n_cells, n_genes)
    assert np.array_equal(x.toarray(), reference.toarray())
    assert genes == [f"G{i}" for i in range(n_genes)]
    assert barcodes == [f"BC{i}" for i in range(n_cells)]


def test_a_row_major_matrix_is_sorted_rather_than_misread(tmp_path):
    """Matrix Market fixes no ordering, so a row-major file must come back right, not transposed.

    The counting construction is only valid column-major; this is the file shape that would make
    it build the wrong matrix silently, and the repository's own fixtures are written this way.
    """
    import gzip
    import numpy as np

    from scripts.preprocess_norman import read_raw

    raw = tmp_path / "data"
    raw.mkdir()
    with gzip.open(raw / "GSE133344_filtered_matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n2 2 3\n")
        fh.write("1 1 5\n1 2 7\n2 1 9\n")   # row-major: the column index goes 1, 2, 1
    for name, body in (("genes", "G0\tG0\nG1\tG1\n"), ("barcodes", "BC0\nBC1\n")):
        with gzip.open(raw / f"GSE133344_filtered_{name}.tsv.gz", "wt") as fh:
            fh.write(body)
    (raw / "GSE133344_filtered_cell_identities.csv.gz").write_bytes(gzip.compress(b"x\n"))
    x, _, _ = read_raw(raw, verbose=False)
    # The file is genes x cells; the reader returns cells x genes.
    assert np.array_equal(x.toarray(), np.array([[5.0, 9.0], [7.0, 0.0]]))
