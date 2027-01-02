"""`encoder_frozen` -- Vincent's second published-JEPA change, on OUR objective.

Approved 28 Dec 2026: "we strictly need them to make our paper strong for all means". The flag
freezes `self.encoder` so the representation is whatever initialisation (or warm-up) produced it
and only the predictor, the critic and the decoder train.

**Every assertion here is on GRAPH MEMBERSHIP, not on a gradient being zero.** VERIFY's
requirement, and it is the right instrument: a term can be in the graph and still produce a zero
gradient on a particular batch -- at initialisation, at a saddle, on a symmetric fixture -- so
"grad is zero" passes for a term that is fully connected and would train tomorrow. `requires_grad`
and `grad_fn` answer the question actually being asked: can this term reach the encoder at all.

The asymmetry these tests exist to pin, because reading the loss suggests the opposite:

  * `vc_loss(z0)` goes completely inert -- parameterless, no `grad_fn`.
  * `info_nce(z0, ...)` does NOT. It builds `z_tilde` through `self.step`, so gradient still
    reaches `action_embed`, `predictor` and `critic` under both partitions; only the path back
    into `encoder` is cut.
"""
import pytest
import torch

from latentflow.models.world_model import WorldModel
from tests.test_world_model import make_batch, make_cfg


def _model(seed: int = 0, **kw) -> tuple[WorldModel, dict]:
    torch.manual_seed(seed)
    cfg = make_cfg(**kw)
    return WorldModel(cfg), make_batch(cfg)


def _frozen(seed: int = 0, **kw) -> tuple[WorldModel, dict]:
    kw.setdefault("vc_gamma", 0.0)
    return _model(seed, encoder_frozen=True, **kw)


# --------------------------------------------------------------------------- the default is off
def test_the_default_is_a_trainable_encoder():
    model, _ = _model()
    assert model.cfg.encoder_frozen is False
    assert model.encoder_is_frozen is False
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_the_flag_freezes_every_encoder_parameter_and_leaves_the_rest_alone():
    model, _ = _frozen()
    assert model.encoder_is_frozen is True
    assert not any(p.requires_grad for p in model.encoder.parameters())
    for name in ("predictor", "action_embed", "decoder"):
        mod = getattr(model, name, None)
        if mod is not None and any(True for _ in mod.parameters()):
            assert any(p.requires_grad for p in mod.parameters()), f"{name} was frozen too"


def test_the_objective_never_reads_the_flag():
    """`loss` must contain zero occurrences of it, as `latent_reward` does.

    Freezing is `requires_grad_(False)` in `__init__` and nothing else. If a branch on the flag
    ever appears inside `loss`, the arm stops being "the same objective with the encoder held
    still" and becomes a second objective, which is the #90/#102 shape: a cell spanning two
    configurations.
    """
    import inspect
    src = inspect.getsource(WorldModel.loss)
    assert "encoder_frozen" not in src, "loss branches on the flag; the arm is no longer the same objective"


# ------------------------------------------------- graph membership: what goes inert, and what does not
def test_the_vc_term_is_OUT_OF_THE_GRAPH_when_the_encoder_is_frozen():
    model, batch = _frozen()
    vc = model.vc_loss(model.encode(batch["o0"]))
    assert vc.requires_grad is False, "VICReg still carries gradient on a frozen encoder"
    assert vc.grad_fn is None, "VICReg is still an ancestor of something trainable"


def test_the_vc_term_IS_in_the_graph_when_the_encoder_is_trainable():
    """The positive control. Without it the test above passes for any reason at all, including a
    `vc_loss` that returns a constant."""
    model, batch = _model()
    vc = model.vc_loss(model.encode(batch["o0"]))
    assert vc.requires_grad is True
    assert vc.grad_fn is not None


@pytest.mark.parametrize("partition", [True, False])
def test_infonce_does_NOT_go_inert_and_still_reaches_the_predictor_side(partition):
    """The asymmetry. Checked by graph membership AND by which parameters the backward pass
    populates -- the second is what makes "still reaches" a measurement rather than a word."""
    model, batch = _frozen(partition=partition)
    info = model.info_nce(model.encode(batch["o0"]), batch["rho_action"], batch["rho_negatives"])
    assert info.requires_grad is True, "InfoNCE went inert; it must not, it goes through self.step"
    assert info.grad_fn is not None
    info.backward()
    reached = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any(n.startswith("predictor") for n in reached), "no predictor parameter took gradient"
    assert any(n.startswith("action_embed") for n in reached), "no action embedding took gradient"
    leaked = sorted(n for n in reached if n.startswith("encoder."))
    assert not leaked, f"the frozen encoder took gradient from InfoNCE: {leaked}"
    # VERIFY, report 118: name the module it does NOT reach, so the claim is the asymmetry and
    # not the general form. "Freezing makes the auxiliary terms inert" is true of VICReg and false
    # of InfoNCE, and a test written in the general form would pass for the wrong reason.
    assert not any(n.startswith("decoder") for n in reached), \
        "InfoNCE reached the decoder, which it has no path to"


def test_the_encoder_takes_gradient_from_infonce_when_it_is_NOT_frozen():
    """Companion to the above: the absence must be the freezing and not a severed path."""
    model, batch = _model()
    info = model.info_nce(model.encode(batch["o0"]), batch["rho_action"], batch["rho_negatives"])
    info.backward()
    reached = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any(n.startswith("encoder.") for n in reached)


def test_the_rollout_decoder_term_keeps_its_path_into_the_predictor():
    """`decode_rollout_eta` is the one decoder term that survives freezing with its reason intact,
    because its gradient goes through the rollout rather than through the encoding of o_T."""
    model, batch = _frozen(decode_rollout_eta=1.0)
    z_T_hat = model.rollout(model.encode(batch["o0"]), batch["plan"])
    term = ((model.decode(z_T_hat) - batch["xT"]) ** 2).sum(dim=-1).mean()
    assert term.requires_grad is True and term.grad_fn is not None
    term.backward()
    reached = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any(n.startswith("predictor") for n in reached)
    assert not any(n.startswith("encoder.") for n in reached)


# ------------------------------------------------------------------- the refusals, by name
def test_the_flag_alone_is_refused_so_the_pairing_is_never_implicit():
    """`vc_gamma` defaults to 1.0, so `encoder_frozen: true` on its own is a config declaring an
    anti-collapse term it cannot apply. It must not be possible to write that by omission."""
    with pytest.raises(ValueError, match="vc_gamma"):
        WorldModel(make_cfg(encoder_frozen=True))


def test_a_frozen_encoder_with_vicreg_is_refused():
    with pytest.raises(ValueError, match="parameterless|out of the graph|never applied"):
        WorldModel(make_cfg(encoder_frozen=True, vc_gamma=10.0))


def test_a_frozen_encoder_with_the_online_decoder_term_is_refused():
    with pytest.raises(ValueError, match="decode_online_eta"):
        WorldModel(make_cfg(encoder_frozen=True, vc_gamma=0.0, decode_online_eta=1.0))


def test_neither_refusal_fires_on_a_trainable_encoder():
    """Otherwise the two above pass for a guard that rejects every configuration."""
    WorldModel(make_cfg(vc_gamma=10.0, decode_online_eta=1.0))


# --------------------------------------------------------- the property reads parameters, not the flag
def test_encoder_is_frozen_follows_the_parameters_and_not_the_config():
    model, _ = _model()
    assert model.encoder_is_frozen is False
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    assert model.encoder_is_frozen is True, "the property is reading cfg.encoder_frozen"
    assert model.cfg.encoder_frozen is False


# ------------------------------------------------------------------ a real optimiser step
def test_five_real_steps_move_the_predictor_and_leave_the_encoder_byte_identical():
    """The end-to-end claim, in the currency it is spent in. Source-level reasoning about
    `requires_grad` does not catch an optimiser that was handed `model.parameters()` and a
    weight-decay term that moves a frozen tensor anyway."""
    model, batch = _frozen()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(5):
        opt.zero_grad()
        total, _ = model.loss(batch)
        total.backward()
        opt.step()
    enc_moved = [n for n, p in model.named_parameters()
                 if n.startswith("encoder.") and not torch.equal(p.detach(), before[n])]
    pred_moved = [n for n, p in model.named_parameters()
                  if n.startswith("predictor") and not torch.equal(p.detach(), before[n])]
    assert enc_moved == [], f"frozen encoder parameters moved: {enc_moved}"
    assert pred_moved, "the predictor did not train, so the test proves nothing about the encoder"


# ------------------------------------------------------- one predicate, asserted as one object
def test_the_dino_wm_baseline_inherits_the_very_same_predicate():
    """VERIFY report 119. `encoder_is_frozen` existed in `baselines/dino_wm.py` first, and report
    092 added it to `WorldModel`; for a while both defined it, byte-identically, with the parent's
    docstring claiming the two arms share one predicate and nothing checking that they did.

    Asserted on **object identity**, not on behaviour agreeing today: two copies that agree are
    what drift looks like before it drifts, and `tab:robust` compares the arms these two predicates
    describe.
    """
    from latentflow.baselines.dino_wm import DINOWMWorldModel
    assert "encoder_is_frozen" not in vars(DINOWMWorldModel), \
        "the subclass defines its own copy again"
    assert DINOWMWorldModel.encoder_is_frozen is WorldModel.encoder_is_frozen


def test_the_arm_is_reachable_from_a_config_and_from_the_command_line():
    """The fault VERIFY report 120 found in `multistep_eta`, which this flag had too.

    A dataclass default is not a way to run anything. `apply_override` refuses a key no config file
    declares -- by design, so a misspelling cannot silently create a setting -- so until the
    method configs declared `encoder_frozen` (thirteen of them at the time; there are fourteen since
    `vicreg_wm.yaml`), the arm could be reached only by editing
    source, and no `selected.json`, no `tab:hparams` cell and no record could ever name it. The
    flag merged in #107 and was unreachable until this change.

    Asserted as the PAIR, because D-84 refuses the flag on its own: `vc_gamma` defaults to 1.0 and a
    frozen encoder at a non-zero `vc_gamma` is refused in `__init__`, so `encoder_frozen=true` alone
    is *correctly* an error and a test that only checked the single override would pass on a flag
    that can never be used.
    """
    from latentflow.utils.config import apply_override, load_config

    cfg = load_config("configs/base.yaml", "configs/methods/world_model.yaml",
                      "configs/tasks/grn500.yaml")
    assert cfg["world_model"]["encoder_frozen"] is False, "the shipped default is the published one"

    c = apply_override(cfg, "world_model.encoder_frozen=true")
    assert c["world_model"]["encoder_frozen"] is True
    assert isinstance(c["world_model"]["encoder_frozen"], bool), "a string 'true' is not the flag"

    c = apply_override(c, "world_model.vc_gamma=0.0")
    model = WorldModel(make_cfg(encoder_frozen=True, vc_gamma=0.0))
    assert model.encoder_is_frozen
    assert c["world_model"]["vc_gamma"] == 0.0

    with pytest.raises(KeyError, match="no config file declares"):
        apply_override(cfg, "world_model.encoder_frozen_typo=true")


def test_every_method_config_declares_it_so_no_cell_can_be_silently_unfrozen():
    """All fourteen, not just `world_model.yaml`: a baseline inheriting the block would otherwise
    hit `apply_override`'s refusal when a sweep or a probe tried to set it.

    The count is pinned rather than read from a list, and it is worth keeping pinned even though it
    costs an edit whenever a method config is added. It is the only thing standing between this test
    and a glob that silently matches fewer files than exist -- and on 2 Jan it did its job: adding
    `vicreg_wm.yaml` reddened this, which is how its author found that a new arm must declare the
    field. A lower bound would have passed in silence.
    """
    import glob

    import yaml

    files = sorted(glob.glob("configs/methods/*.yaml"))
    assert len(files) == 14, files   # 2 Jan 2027: vicreg_wm.yaml (PR 161) is the fourteenth
    for f in files:
        with open(f) as fh:
            block = (yaml.safe_load(fh) or {}).get("world_model") or {}
        assert "encoder_frozen" in block, f"{f} does not declare it"
        assert block["encoder_frozen"] is False, f"{f} ships it on"
