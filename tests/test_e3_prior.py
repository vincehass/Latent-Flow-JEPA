"""E3's external proposal prior (D-3): the spec, the prompt, the softmax, the cache and the tilt.

Everything here runs **without the weights**. `backend.score(prompt, answers)` is the only thing a
backend provides, so a stand-in that scores by a rule covers the prompt construction, the candidate
list, the normalisation, the cache key and the tilt -- which is the whole of what can be wrong
without a GPU. What the stand-in cannot cover is whether Qwen3-8B's log-probs are read correctly;
that is `TransformersBackend`, and it is exercised on the machine that has the model.

The sharpest tests here are the cache ones. A stale prior is invisible: it is a plausible-looking
probability vector either way, so the key has to cover everything that determines it and a test has
to say so for each.
"""
from __future__ import annotations

import re

import numpy as np
import pytest
import yaml

from latentflow.priors.llm import (
    BETA0_VALUES,
    NOOP_ANSWER,
    PLACEHOLDER,
    SPEC_PATH,
    TASKS,
    PriorSpecError,
    build_prompt,
    cache_path,
    candidate_answers,
    episode_key,
    load_prior,
    load_spec,
    log_softmax,
    plan_log_prior,
    prior_log_probs,
    save_prior,
    tilt,
    top_genes_block,
)

GENES = tuple(f"G{i + 1}" for i in range(8))
PINNED = "a" * 40


@pytest.fixture
def spec(tmp_path, monkeypatch):
    """The real spec with the revision pinned, and the cache pointed at a temporary directory."""
    raw = yaml.safe_load(SPEC_PATH.read_text())
    raw["prior"]["revision"] = PINNED
    p = tmp_path / "e3.yaml"
    p.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    return load_spec(p)


class CountingBackend:
    """Scores each answer by a rule, and counts how often it was asked."""

    def __init__(self, favour: str | None = None):
        self.calls = 0
        self.prompts: list[str] = []
        self.favour = favour

    def score(self, prompt, answers):
        self.calls += 1
        self.prompts.append(prompt)
        # A different score per answer, so the softmax is not uniform and a mix-up shows.
        s = np.array([-float(len(a)) - 0.5 * i for i, a in enumerate(answers)])
        if self.favour is not None:
            s[list(answers).index(self.favour)] = 10.0
        return s


def _episode(seed: int = 0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(2.0, 1.0, len(GENES))
    x_star = x0.copy()
    x_star[3] += 4.0
    x_star[6] -= 3.0
    return x0, x_star


# ------------------------------------------------------------------------------- the spec

def test_the_shipped_spec_is_pinned_to_one_commit():
    """D-3: the revision is pinned before any E3 run, and the paper states this sha.

    Rewritten on 2026-12-18, when the pin was written by `scripts/pin_e3_prior.py` (build report
    046 §11). It previously asserted that the shipped spec was *still* the placeholder and was
    refused -- correct while nothing had been pinned, and obsolete the moment something was. The
    property worth keeping is not "the shipped file is unpinned"; it is **"a placeholder is
    refused"**, which the next test now pins against a synthetic spec so that it keeps holding
    after the real one is pinned.
    """
    spec = load_spec(SPEC_PATH)
    assert spec.revision != PLACEHOLDER
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), (
        f"a Hugging Face commit is 40 lowercase hex characters; got {spec.revision!r}")


def test_a_placeholder_revision_is_still_refused(tmp_path):
    """The guard itself, which is what the test above used to cover incidentally.

    Against a copy of the shipped spec with the revision put back to the placeholder, so this keeps
    testing the refusal for as long as the refusal exists, whatever the real spec says.
    """
    text = SPEC_PATH.read_text()
    unpinned = tmp_path / "e3_llm_prior.yaml"
    unpinned.write_text(re.sub(r"revision: \S+", f"revision: {PLACEHOLDER}", text, count=1))
    with pytest.raises(PriorSpecError, match=r"PIN_COMMIT_SHA"):
        load_spec(unpinned)
    assert load_spec(unpinned, require_pin=False).revision == PLACEHOLDER


def test_the_spec_is_d3_s_spec(spec):
    assert spec.model == "Qwen/Qwen3-8B"
    assert spec.dtype == "bfloat16"
    assert spec.thinking is False
    assert spec.top_genes_in_prompt == 20
    assert sorted(spec.prompts) == sorted(TASKS)


def test_the_spec_cannot_be_edited_after_loading(spec):
    """D-3: "Fixed BEFORE any E3 run; do not edit after"."""
    with pytest.raises((AttributeError, TypeError)):
        spec.revision = "b" * 40


def test_a_missing_field_is_refused(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"prior": {"model": "x", "revision": PINNED}}))
    with pytest.raises(PriorSpecError, match="is missing"):
        load_spec(p)


def test_a_task_the_spec_has_no_prompt_for_is_refused(spec):
    with pytest.raises(PriorSpecError, match="no prompt for task"):
        spec.prompt_template("maze2d")


# ------------------------------------------------------------------- the candidates and prompt

def test_noop_is_action_zero(spec):
    """It lines up with the environments' action index, so no second mapping can go wrong."""
    answers = candidate_answers("grn500", GENES)
    assert answers[0] == NOOP_ANSWER
    assert answers[1:] == list(GENES)
    assert len(answers) == len(GENES) + 1


def test_duplicate_gene_names_are_refused():
    with pytest.raises(ValueError, match="duplicate gene names"):
        candidate_answers("grn500", ("A", "B", "A"))


def test_the_top_genes_block_is_the_largest_absolute_differences_first():
    x0, x_star = _episode()
    block = top_genes_block(x0, x_star, GENES, 3)
    assert [line.split(":")[0].strip() for line in block.splitlines()] == ["G4", "G7", "G1"]


def test_the_block_breaks_ties_by_gene_index_not_by_argsort():
    """So the same episode gives the same prompt on every machine and the cache key means
    something."""
    x0 = np.zeros(len(GENES))
    x_star = np.zeros(len(GENES))
    first = top_genes_block(x0, x_star, GENES, 4)
    assert [line.split(":")[0].strip() for line in first.splitlines()] == list(GENES[:4])


def test_the_two_tasks_render_the_block_differently(spec):
    x0, x_star = _episode()
    grn = build_prompt(spec, "grn500", x0, x_star, GENES)
    bio = build_prompt(spec, "perturbseq", x0, x_star, GENES,
                       candidates=candidate_answers("perturbseq", GENES))
    assert "->" in grn and "knocked out" in grn
    assert "+4.00" in bio and "CRISPRa" in bio
    assert "{top_genes}" not in grn and "{top_genes}" not in bio


def test_the_candidate_list_reaches_the_perturbseq_prompt(spec):
    x0, x_star = _episode()
    answers = candidate_answers("perturbseq", GENES)
    bio = build_prompt(spec, "perturbseq", x0, x_star, GENES, candidates=answers)
    assert ", ".join(answers) in bio


def test_a_prompt_that_asks_for_candidates_and_gets_none_is_refused(spec):
    x0, x_star = _episode()
    with pytest.raises(ValueError, match=r"asks for \{candidates\}"):
        build_prompt(spec, "perturbseq", x0, x_star, GENES)


def test_candidates_handed_to_a_prompt_that_has_no_slot_are_refused(spec):
    """Silently dropping them would leave the model seeing a different question than the score
    is over."""
    x0, x_star = _episode()
    with pytest.raises(ValueError, match="silently dropped"):
        build_prompt(spec, "grn500", x0, x_star, GENES, candidates=["NOOP"])


def test_a_mismatched_gene_count_is_refused():
    with pytest.raises(ValueError, match="genes"):
        top_genes_block(np.zeros(3), np.zeros(4), GENES, 2)


# ------------------------------------------------------------------------------ the softmax

def test_the_prior_is_a_normalised_distribution():
    log_p = log_softmax(np.array([-300.0, -301.0, -299.5]))
    assert np.isclose(np.exp(log_p).sum(), 1.0)
    assert np.all(log_p <= 0.0)


def test_the_softmax_survives_scores_that_would_underflow_a_naive_one():
    """The scores are sums of token log-probs over answers of different lengths, so they are large
    and negative; subtracting the max is the difference between a distribution and a row of zeros."""
    log_p = log_softmax(np.array([-5000.0, -5001.0, -5002.0]))
    assert np.isclose(np.exp(log_p).sum(), 1.0)
    assert int(np.argmax(log_p)) == 0


def test_a_non_finite_score_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        log_softmax(np.array([0.0, -np.inf, 1.0]))


def test_the_ordering_of_the_prior_follows_the_scores(spec):
    x0, x_star = _episode()
    backend = CountingBackend(favour="G4")
    log_p, _ = prior_log_probs(backend, spec, "grn500", x0, x_star, GENES)
    answers = candidate_answers("grn500", GENES)
    assert answers[int(np.argmax(log_p))] == "G4"


# -------------------------------------------------------------------------------- the cache

def test_a_second_call_is_a_cache_hit_and_does_not_ask_the_model(spec):
    x0, x_star = _episode()
    backend = CountingBackend()
    a, info_a = prior_log_probs(backend, spec, "grn500", x0, x_star, GENES)
    b, info_b = prior_log_probs(backend, spec, "grn500", x0, x_star, GENES)
    assert info_a["cache"] == "miss" and info_b["cache"] == "hit"
    assert backend.calls == 1
    assert np.allclose(a, b)


def test_the_cache_can_be_switched_off(spec):
    x0, x_star = _episode()
    backend = CountingBackend()
    prior_log_probs(backend, spec, "grn500", x0, x_star, GENES, use_cache=False)
    prior_log_probs(backend, spec, "grn500", x0, x_star, GENES, use_cache=False)
    assert backend.calls == 2


def test_a_different_episode_is_a_different_key(spec):
    a = episode_key(spec, "grn500", *_episode(0), candidate_answers("grn500", GENES))
    b = episode_key(spec, "grn500", *_episode(1), candidate_answers("grn500", GENES))
    assert a != b


def test_the_key_covers_the_pinned_revision(spec, tmp_path):
    """The one that matters most: a repinned model must not read the old model's priors."""
    raw = yaml.safe_load(SPEC_PATH.read_text())
    raw["prior"]["revision"] = "b" * 40
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(raw))
    x0, x_star = _episode()
    answers = candidate_answers("grn500", GENES)
    assert (episode_key(spec, "grn500", x0, x_star, answers)
            != episode_key(load_spec(other), "grn500", x0, x_star, answers))


def test_the_key_covers_the_prompt_text(spec, tmp_path):
    """Change the prompt by a character and every cached prior must miss."""
    raw = yaml.safe_load(SPEC_PATH.read_text())
    raw["prior"]["revision"] = PINNED
    raw["prior"]["prompts"]["grn500"] += " "
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(raw))
    x0, x_star = _episode()
    answers = candidate_answers("grn500", GENES)
    assert (episode_key(spec, "grn500", x0, x_star, answers)
            != episode_key(load_spec(other), "grn500", x0, x_star, answers))


def test_the_key_covers_the_candidate_list(spec):
    x0, x_star = _episode()
    a = episode_key(spec, "grn500", x0, x_star, candidate_answers("grn500", GENES))
    b = episode_key(spec, "grn500", x0, x_star, candidate_answers("grn500", GENES[:4]))
    assert a != b


def test_the_key_covers_the_task(spec):
    x0, x_star = _episode()
    answers = candidate_answers("grn500", GENES)
    assert (episode_key(spec, "grn500", x0, x_star, answers)
            != episode_key(spec, "perturbseq", x0, x_star, answers))


def test_an_episode_that_rounds_to_the_same_printed_genes_is_still_a_different_key(spec):
    """The key is over the arrays' bytes, not the rendered prompt: the prompt shows 20 genes to two
    decimals and the softmax is over all of them."""
    x0, x_star = _episode()
    moved = x_star.copy()
    moved[0] += 1e-9
    answers = candidate_answers("grn500", GENES)
    assert (episode_key(spec, "grn500", x0, x_star, answers)
            != episode_key(spec, "grn500", x0, moved, answers))


def test_the_cache_path_uses_the_spec_s_own_pattern(spec, tmp_path):
    p = cache_path(spec, "grn500", "deadbeef")
    assert "grn500" in str(p) and "deadbeef" in p.name
    assert str(tmp_path / "scratch") in str(p)


def test_a_cached_vector_of_the_wrong_length_is_refused(spec, tmp_path):
    p = tmp_path / "x.npy"
    save_prior(p, np.zeros(5))
    assert load_prior(p, 5) is not None
    with pytest.raises(RuntimeError, match="collision or a hand-edited file"):
        load_prior(p, 9)


def test_saving_leaves_no_partial_file_behind(spec, tmp_path):
    p = tmp_path / "deep" / "x.npy"
    save_prior(p, np.array([-1.0, -2.0]))
    assert p.is_file()
    assert [f.name for f in p.parent.iterdir()] == ["x.npy"]


def test_an_absent_cache_entry_is_not_an_error(tmp_path):
    assert load_prior(tmp_path / "nope.npy", 3) is None


# ---------------------------------------------------------------------------------- the tilt

def test_the_plan_prior_sums_the_plan_s_own_sub_actions():
    log_p = np.log(np.array([0.5, 0.25, 0.125, 0.125]))
    plans = np.array([[0, 1], [2, 3], [0, 0]])
    got = plan_log_prior(log_p, plans)
    assert np.allclose(got, [log_p[0] + log_p[1], log_p[2] + log_p[3], 2 * log_p[0]])


def test_a_single_plan_is_accepted_as_one_row():
    log_p = np.log(np.array([0.5, 0.5]))
    assert plan_log_prior(log_p, np.array([0, 1])).shape == (1,)


def test_a_plan_that_indexes_past_the_candidates_is_refused():
    with pytest.raises(IndexError, match="indexes action"):
        plan_log_prior(np.zeros(3), np.array([[0, 5]]))


def test_beta0_zero_recovers_the_plain_objective():
    """`app:extra`: the main results use beta_0 = 0, so this must be exactly beta * log R."""
    r = np.array([-1.0, -2.5, 0.0])
    p = np.array([-10.0, -0.1, -3.0])
    assert np.allclose(tilt(r, p, beta=4.0, beta0=0.0), 4.0 * r)


@pytest.mark.parametrize("beta0", BETA0_VALUES)
def test_the_tilt_is_the_specified_objective(beta0):
    r = np.array([-1.0, -2.5, 0.0])
    p = np.array([-10.0, -0.1, -3.0])
    assert np.allclose(tilt(r, p, beta=2.0, beta0=beta0), 2.0 * r + beta0 * p)


def test_a_fourth_beta0_is_refused():
    """Three values are pre-registered; a fourth would be a new setting, not a sweep point."""
    with pytest.raises(ValueError, match="not one of"):
        tilt(np.zeros(2), np.zeros(2), beta=1.0, beta0=0.25)


def test_the_tilt_refuses_mismatched_shapes():
    with pytest.raises(ValueError, match="log_reward is"):
        tilt(np.zeros(3), np.zeros(4), beta=1.0, beta0=0.5)


def test_the_prior_is_computed_once_per_episode_and_reused_at_every_step(spec):
    """D-3's conditioning `P0(u_k | u_<k) := P0(u_k | o_0, x*)` is what makes caching possible;
    this is that statement as a test."""
    x0, x_star = _episode()
    backend = CountingBackend()
    log_p, _ = prior_log_probs(backend, spec, "grn500", x0, x_star, GENES)
    plans = np.array([[0, 1], [1, 2], [3, 3]])
    first = plan_log_prior(log_p, plans)
    for _ in range(5):
        again, info = prior_log_probs(backend, spec, "grn500", x0, x_star, GENES)
        assert info["cache"] == "hit"
        assert np.allclose(plan_log_prior(again, plans), first)
    assert backend.calls == 1
