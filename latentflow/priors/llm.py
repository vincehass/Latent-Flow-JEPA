"""E3's external proposal prior: Qwen3-8B read from teacher-forced log-probabilities (D-3).

`configs/priors/e3_llm_prior.yaml` is the specification and it is **fixed before any E3 run**; this
module implements it and refuses anything it does not say. `app:extra`, E3: *"if a proposal prior is
used, it is specified in full (model, version, prompt, output parsing)"*, and every planner is run
with prior weight `beta_0 in {0, 0.5, 1}` on GRN-500 and Perturb-seq.

**What the prior is.** For each candidate action `c` -- NOOP plus every gene -- score
`s(c) = sum of token log-probs of the answer string "<c>" given the prompt`, by teacher forcing. No
generation, so there is no parsing ambiguity and no sampling temperature to record.
`P0(c) = softmax over candidates of s(c)`. Per D-3 the conditioning is
`P0(u_k | u_<k) := P0(u_k | o_0, x*)` -- computed **once per episode** and used at every step, which
is the special case that makes caching possible and is the version the paper states.

**Why the cache key is what it is.** A prior is expensive and a stale one is invisible: it is a
plausible-looking probability vector either way. So `episode_key` covers the model id, the **pinned
revision**, the prompt template verbatim, `top_genes_in_prompt`, the candidate list, the task, and
the episode's own `(x_0, x*)`. Change the prompt by a character and the key moves. This is the same
lesson as the prepared-graph key: a cache keyed on less than what determines its contents will
quietly serve the wrong thing.

**Nothing here downloads anything.** `load_spec` refuses a spec whose `revision` is still the
`<PIN_COMMIT_SHA>` placeholder, and the scoring takes a backend object, so the prompt construction,
the candidate list, the softmax and the cache are all testable -- and tested -- without the weights.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "configs/priors/e3_llm_prior.yaml"
PLACEHOLDER = "<PIN_COMMIT_SHA>"
NOOP_ANSWER = "NOOP"
TASKS = ("grn500", "perturbseq")
BETA0_VALUES = (0.0, 0.5, 1.0)       # app:extra, E3
CACHE_FORMAT = 1


class PriorSpecError(RuntimeError):
    """The specification is absent, incomplete, or still carries an unfilled placeholder."""


@dataclass(frozen=True)
class PriorSpec:
    """`configs/priors/e3_llm_prior.yaml`, validated.

    Frozen because D-3 says "Fixed BEFORE any E3 run; do not edit after": a spec object that could
    be mutated after loading would make that promise unenforceable in the one place it matters.
    """

    model: str
    revision: str
    dtype: str
    thinking: bool
    top_genes_in_prompt: int
    prompts: dict
    cache: str

    def prompt_template(self, task: str) -> str:
        if task not in self.prompts:
            raise PriorSpecError(
                f"the spec has no prompt for task {task!r}; it has {sorted(self.prompts)}. E3 is "
                f"run on {TASKS} and a prompt invented here would not be the specified one.")
        return str(self.prompts[task])

    def fingerprint(self, task: str) -> dict:
        """Everything about the prior, other than the episode, that changes its answer."""
        return {"model": self.model, "revision": self.revision, "dtype": self.dtype,
                "thinking": bool(self.thinking), "top_genes": int(self.top_genes_in_prompt),
                "prompt": self.prompt_template(task), "task": task, "format": CACHE_FORMAT}


def load_spec(path: str | Path | None = None, *, require_pin: bool = True) -> PriorSpec:
    """Read the spec. Refuses an unpinned revision unless a caller is explicitly pinning it.

    `require_pin=False` exists for exactly one caller -- the step that resolves the commit and
    writes it back -- and not as a way to run E3 against a moving `main`.
    """
    p = Path(path) if path else SPEC_PATH
    if not p.is_file():
        raise PriorSpecError(f"no E3 prior spec at {p}. D-3 fixed it; it is not optional.")
    raw = yaml.safe_load(p.read_text()) or {}
    prior = raw.get("prior")
    if not isinstance(prior, dict):
        raise PriorSpecError(f"{p} has no `prior:` mapping")
    missing = [k for k in ("model", "revision", "dtype", "thinking", "top_genes_in_prompt",
                           "prompts", "cache") if k not in prior]
    if missing:
        raise PriorSpecError(f"{p} is missing {missing}")
    revision = str(prior["revision"])
    if require_pin and (revision == PLACEHOLDER or not revision.strip()):
        raise PriorSpecError(
            f"{p} still carries {PLACEHOLDER!r} as the revision. D-3 says the revision is pinned on "
            f"first download and stated in the paper, so a run against an unpinned model would "
            f"produce numbers nobody can reproduce. Pin it with scripts/pin_e3_prior.py.")
    return PriorSpec(model=str(prior["model"]), revision=revision, dtype=str(prior["dtype"]),
                     thinking=bool(prior["thinking"]),
                     top_genes_in_prompt=int(prior["top_genes_in_prompt"]),
                     prompts=dict(prior["prompts"]), cache=str(prior["cache"]))


# ------------------------------------------------------------------ the candidates and the prompt

def candidate_answers(task: str, gene_names) -> list[str]:
    """The answer strings, NOOP first, then every gene in the order the planner indexes them.

    NOOP is index 0 because that is the action index the environments use for "no gene", so the
    returned vector lines up with a plan's sub-action without a second mapping to get wrong.
    """
    names = [str(g) for g in gene_names]
    if len(set(names)) != len(names):
        raise ValueError("duplicate gene names: the candidate list would have two identical answers "
                         "and the softmax would split one action's mass across them")
    return [NOOP_ANSWER, *names]


def top_genes_block(x0: np.ndarray, x_star: np.ndarray, gene_names, n: int, *,
                    as_fold_change: bool = False) -> str:
    """The `{top_genes}` block: the `n` genes with the largest `|x* - x_0|`, largest first.

    The spec's two prompts render it differently -- GRN-500 shows `current -> target`, Perturb-seq
    shows the log fold change needed -- and that is the only difference, so one function with a flag
    rather than two that can drift.

    Ties are broken by gene index, not by whatever order `argsort` happens to produce, so the same
    episode gives the same prompt on every machine and the cache key means something.
    """
    a = np.asarray(x0, dtype=float).reshape(-1)
    b = np.asarray(x_star, dtype=float).reshape(-1)
    names = [str(g) for g in gene_names]
    if not (a.shape[0] == b.shape[0] == len(names)):
        raise ValueError(f"x_0 has {a.shape[0]} genes, x* has {b.shape[0]}, and there are "
                         f"{len(names)} names")
    delta = b - a
    order = np.lexsort((np.arange(len(names)), -np.abs(delta)))[: max(0, int(n))]
    lines = []
    for i in order:
        if as_fold_change:
            lines.append(f"  {names[i]}: {delta[i]:+.2f}")
        else:
            lines.append(f"  {names[i]}: {a[i]:.2f} -> {b[i]:.2f}")
    return "\n".join(lines)


def build_prompt(spec: PriorSpec, task: str, x0: np.ndarray, x_star: np.ndarray, gene_names,
                 candidates: list[str] | None = None) -> str:
    """The prompt for one episode, from the spec's own template.

    The template is used verbatim -- only `{top_genes}` and, for Perturb-seq, `{candidates}` are
    filled. A field the template does not ask for is an error rather than a silent no-op, because a
    prompt that quietly dropped the candidate list would still score and still look fine.
    """
    template = spec.prompt_template(task)
    fields = {"top_genes": top_genes_block(x0, x_star, gene_names, spec.top_genes_in_prompt,
                                           as_fold_change=(task == "perturbseq"))}
    if "{candidates}" in template:
        if candidates is None:
            raise ValueError(f"the {task!r} prompt asks for {{candidates}} and none were given")
        fields["candidates"] = ", ".join(str(c) for c in candidates)
    elif candidates is not None:
        raise ValueError(f"the {task!r} prompt has no {{candidates}} field, so the candidate list "
                         f"would be silently dropped from the prompt the model actually sees")
    try:
        return template.format(**fields)
    except KeyError as exc:
        raise PriorSpecError(f"the {task!r} prompt asks for {exc} and this code does not supply it; "
                             f"the spec and the implementation have diverged") from exc


# ------------------------------------------------------------------------------ the cache

def episode_key(spec: PriorSpec, task: str, x0: np.ndarray, x_star: np.ndarray,
                answers: list[str]) -> str:
    """A digest of everything that determines this episode's prior.

    `(x_0, x*)` go in as their exact bytes, not as the rendered prompt: two episodes that round to
    the same 20 printed genes are still different episodes, and the softmax is over the candidate
    list, which the prompt only partly shows.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(spec.fingerprint(task), sort_keys=True, separators=(",", ":")).encode())
    h.update(json.dumps(answers, separators=(",", ":")).encode())
    for arr in (x0, x_star):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).reshape(-1))
        h.update(a.tobytes())
    return h.hexdigest()


def cache_path(spec: PriorSpec, task: str, key: str) -> Path:
    """The spec's own `cache:` pattern, with `$SCRATCH` and the two fields filled.

    `$SCRATCH` is read from the environment and falls back to `$SCRATCH_DIR` and then to the repo,
    because a compute node has `SCRATCH_DIR` and a laptop has neither.
    """
    scratch = os.environ.get("SCRATCH") or os.environ.get("SCRATCH_DIR") or str(ROOT)
    pattern = (spec.cache.replace("$SCRATCH", scratch)
                        .replace("<task>", str(task))
                        .replace("<episode_hash>", str(key)))
    return Path(pattern)


def save_prior(path: str | Path, log_p0: np.ndarray) -> Path:
    """Write atomically: ten planner ranks may read one episode's prior at once."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # The temporary ends in `.npy` on purpose: `np.save` appends the suffix to a path that lacks it,
    # so a name like `.x.npy.partial.123` would be written as `.x.npy.partial.123.npy` and the
    # rename would then move a file that is not there.
    tmp = p.with_name(f".{p.name}.partial.{os.getpid()}.npy")
    np.save(tmp, np.asarray(log_p0, dtype=np.float64))
    os.replace(tmp, p)
    return p


def load_prior(path: str | Path, n_candidates: int) -> np.ndarray | None:
    """The cached `log P0`, or None. Refuses a vector of the wrong length."""
    p = Path(path)
    if not p.is_file():
        return None
    v = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64).reshape(-1)
    if v.shape[0] != int(n_candidates):
        raise RuntimeError(
            f"the cached prior at {p} has {v.shape[0]} entries and this episode has "
            f"{n_candidates} candidates. The key covers the candidate list, so this is a collision "
            f"or a hand-edited file, not a stale entry -- report it, do not delete it.")
    return v


# ------------------------------------------------------------------------- scoring and the prior

def log_softmax(scores: np.ndarray) -> np.ndarray:
    """`log P0` from the candidate scores, computed in the stable way.

    The scores are sums of token log-probs over answer strings of different lengths, so they are
    large and negative and their spread is wide; subtracting the max before exponentiating is not
    an optimisation here, it is the difference between a probability vector and a row of zeros.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(s)):
        bad = int(np.count_nonzero(~np.isfinite(s)))
        raise ValueError(f"{bad} of {s.shape[0]} candidate scores are not finite; a prior built "
                         f"from them would put mass nowhere or everywhere")
    m = float(np.max(s))
    return s - (m + float(np.log(np.sum(np.exp(s - m)))))


def prior_log_probs(backend, spec: PriorSpec, task: str, x0: np.ndarray, x_star: np.ndarray,
                    gene_names, *, use_cache: bool = True,
                    candidates_in_prompt: bool = False) -> tuple[np.ndarray, dict]:
    """`(log P0, info)` for one episode. `info` says whether it was a cache hit and what key.

    `backend.score(prompt, answers) -> (n_answers,)` is the only thing a backend has to provide:
    the sum of token log-probs of each answer given the prompt, by teacher forcing. Keeping it that
    narrow is what lets the prompt, the candidate list, the softmax and the cache be tested without
    the weights.
    """
    answers = candidate_answers(task, gene_names)
    key = episode_key(spec, task, x0, x_star, answers)
    path = cache_path(spec, task, key)
    if use_cache:
        hit = load_prior(path, len(answers))
        if hit is not None:
            return hit, {"cache": "hit", "key": key, "path": str(path),
                         "n_candidates": len(answers)}
    prompt = build_prompt(spec, task, x0, x_star, gene_names,
                          candidates=(answers if candidates_in_prompt else None))
    scores = np.asarray(backend.score(prompt, answers), dtype=np.float64).reshape(-1)
    if scores.shape[0] != len(answers):
        raise ValueError(f"the backend scored {scores.shape[0]} of {len(answers)} candidates")
    log_p0 = log_softmax(scores)
    if use_cache:
        save_prior(path, log_p0)
    return log_p0, {"cache": "miss", "key": key, "path": str(path),
                    "n_candidates": len(answers)}


def tilt(log_reward: np.ndarray, log_p0_of_plan: np.ndarray, beta: float,
         beta0: float) -> np.ndarray:
    """`log R~(u) = beta * log R_hat(u) + beta_0 * sum_k log P0(u_k)` (D-3, `use_in_planners`).

    Identical for LF-GFN, LF-CEM and LF-Shoot, which is the point: the three planners differ in how
    they search this objective and not in what it is. `beta_0 = 0` recovers the main results, and
    the spec fixes `beta_0 in {0, 0.5, 1}`.
    """
    if float(beta0) not in BETA0_VALUES:
        raise ValueError(f"beta_0 = {beta0} is not one of {BETA0_VALUES}, which app:extra fixes for "
                         f"E3; a fourth value would be a new pre-registered setting")
    r = np.asarray(log_reward, dtype=np.float64)
    p = np.asarray(log_p0_of_plan, dtype=np.float64)
    if r.shape != p.shape:
        raise ValueError(f"log_reward is {r.shape} and the plans' prior term is {p.shape}")
    return float(beta) * r + float(beta0) * p


def plan_log_prior(log_p0: np.ndarray, plans) -> np.ndarray:
    """`sum_k log P0(u_k)` for each plan: the prior term the tilt multiplies by `beta_0`.

    Under D-3's conditioning `P0(u_k | u_<k) := P0(u_k | o_0, x*)`, so the sum is over the plan's
    own sub-actions with the same per-episode vector at every step -- which is exactly why one
    cached vector serves a whole episode.
    """
    v = np.asarray(log_p0, dtype=np.float64).reshape(-1)
    a = np.asarray(plans, dtype=np.int64)
    if a.ndim == 1:
        a = a[None, :]
    if a.size and (a.min() < 0 or a.max() >= v.shape[0]):
        raise IndexError(f"a plan indexes action {int(a.max())} and the prior has {v.shape[0]} "
                         f"candidates")
    return v[a].reshape(a.shape[0], -1).sum(axis=1)


# ----------------------------------------------------------------------------- the real backend

def require_transformers():
    """`(AutoTokenizer, AutoModelForCausalLM)`, or an error with the install line.

    Mirrors `envs/sergio_loader.py`'s contract. `transformers` is in the optional `prior`
    dependency group, not the base install: CI runs the whole suite without it, because everything
    in this module except the weights themselves is testable with a stand-in backend.
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:                                     # pragma: no cover - env-only
        raise ImportError(
            "E3's prior needs transformers. Install the optional group: "
            "`pip install -e '.[prior]'`. The weights are Apache-2.0 and ungated (D-3)."
        ) from exc
    return AutoTokenizer, AutoModelForCausalLM


class TransformersBackend:
    """Teacher-forced answer log-probabilities from the pinned Qwen3-8B.

    Three things D-3 fixes and this enforces:

    * **the revision**, passed to both `from_pretrained` calls, so a repository that moves cannot
      change a run;
    * **`enable_thinking=False`** in the chat template, because a thinking model's answer would be
      preceded by tokens the score is not supposed to include;
    * **no generation** -- the answer tokens are supplied and their log-probs read off one forward
      pass, so there is no temperature, no seed and nothing to parse.
    """

    def __init__(self, spec: PriorSpec, device=None, local_files_only: bool = True):
        AutoTokenizer, AutoModelForCausalLM = require_transformers()
        import torch
        self.spec = spec
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[spec.dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.model, revision=spec.revision, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.model, revision=spec.revision, dtype=dtype,
            local_files_only=local_files_only)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def _prompt_ids(self, prompt: str) -> list[int]:
        """The prompt through the chat template, with thinking off per D-3."""
        if self.spec.thinking:
            raise PriorSpecError("D-3 fixes thinking off; this spec asks for it on")
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def score(self, prompt: str, answers: list[str], batch_size: int = 32):
        """`(n_answers,)` sums of token log-probs, by teacher forcing. No generation."""
        import torch
        prompt_ids = self._prompt_ids(prompt)
        out = np.zeros(len(answers), dtype=np.float64)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        with torch.no_grad():
            for start in range(0, len(answers), batch_size):
                chunk = answers[start:start + batch_size]
                tails = [self.tokenizer(a, add_special_tokens=False)["input_ids"] for a in chunk]
                width = max(len(t) for t in tails)
                seqs = [prompt_ids + t + [pad] * (width - len(t)) for t in tails]
                ids = torch.tensor(seqs, dtype=torch.long, device=self.device)
                logits = self.model(ids).logits.float()
                logp = torch.log_softmax(logits[:, :-1], dim=-1)
                targets = ids[:, 1:]
                picked = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                # Only the answer's own tokens count, and only the real ones: the prompt's
                # log-probs are the same for every candidate and the padding is not part of any
                # answer, so including either would add a constant to some rows and not others.
                for j, t in enumerate(tails):
                    first = len(prompt_ids) - 1
                    out[start + j] = float(picked[j, first:first + len(t)].sum())
        return out
