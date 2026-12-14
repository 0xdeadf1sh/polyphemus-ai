"""SPEC/inference.md §8.1: band offsets = span-mean spread × g(step, level) × (1 + β·|Δm|)."""

import math

import pytest
import torch
import torch.nn.functional as F


def _offsets(q, median_idx):
    m = q[..., median_idx].unsqueeze(-1)
    return q[..., median_idx + 1:] - m, m - q[..., :median_idx].flip(-1)


def _g(n):
    root = [math.sqrt(j + 1) for j in range(n)]
    mean = sum(root) / n
    return torch.tensor([r / mean for r in root], dtype=torch.float64)


def test_tied_offsets_are_horizon_mean_times_growth_times_median_scale():
    from utils import assemble_quantiles, spread_growth_init, spread_growth_table
    from config import QUANTILE_LEVELS, N_SPREADS, BG_QUANTILE_SPREAD_MIN

    torch.manual_seed(3)
    B, P, S, beta = 2, 4, 6, 0.7
    head_raw = torch.randn(B, P, S, 1 + 2 * N_SPREADS)
    anchor = torch.tensor([120.0, 70.0])
    # A table that differs per level, so a level-blind decode fails.
    grow = spread_growth_table(spread_growth_init(P) + torch.randn(P + 1, 2 * N_SPREADS), S)
    q, _ = assemble_quantiles(head_raw, anchor, tie_beta=torch.tensor(beta), growth=grow)
    up, dn = _offsets(q, QUANTILE_LEVELS.index(0.5))

    spread = F.softplus(head_raw[..., 1:]) + BG_QUANTILE_SPREAD_MIN
    scale = 1.0 + beta * head_raw[..., 0].abs()
    for b in range(B):
        per_step = spread[b].mean(dim=(0, 1)) * grow * scale[b].unsqueeze(-1)
        assert torch.allclose(up[b], per_step[..., :N_SPREADS].cumsum(-1), atol=1e-5)
        assert torch.allclose(dn[b], per_step[..., N_SPREADS:].cumsum(-1), atol=1e-5)
    assert (q.diff(dim=-1) > 0).all(), "the tied fan stays strictly ascending"
    print("\n[DUMP] spread tie | offsets = cumsum(horizon-mean × g) × (1+β|Δm|) ✓")


def test_growth_table_starts_at_sqrt_distance():
    from utils import spread_growth_init, spread_growth_table
    from config import N_SPREADS

    P, S = 4, 6
    n = P * S
    g = spread_growth_table(spread_growth_init(P).double(), S)
    assert g.shape == (P, S, 2 * N_SPREADS)
    for level in range(2 * N_SPREADS):
        flat = g[..., level].reshape(-1)
        assert torch.allclose(flat, _g(n), atol=1e-12)
        assert float(flat[-1] / flat[0]) == pytest.approx(math.sqrt(n))
    print(f"\n[DUMP] growth | init g {float(g[0, 0, 0]):.3f} → {float(g[-1, -1, 0]):.3f}")


def test_growth_table_is_positive_mean_one_and_piecewise_linear_over_sqrt():
    from utils import spread_growth_init, spread_growth_table
    from config import N_SPREADS

    torch.manual_seed(5)
    P, S, L = 16, 6, 2 * N_SPREADS
    raw = spread_growth_init(P).double() + 2.0 * torch.randn(P + 1, L, dtype=torch.float64)
    g = spread_growth_table(raw, S)
    assert (g > 0).all()
    assert torch.allclose(g.mean(dim=(0, 1)), torch.ones(L, dtype=torch.float64), atol=1e-12)
    # g / √d is linear inside a patch and reaches knot p+1 at the patch's last step.
    root = torch.arange(1, P * S + 1, dtype=torch.float64).sqrt().reshape(P, S, 1)
    mult = g / root
    assert float(mult.diff(n=2, dim=1).abs().max()) < 1e-12
    knots = F.softplus(raw)
    ratio = mult[:, -1, :] / knots[1:]
    assert torch.allclose(ratio, ratio[0:1].expand_as(ratio), atol=1e-12)
    # Level 0's knots tripled at the far half: its table rises there and no other level moves.
    bent = raw.clone()
    bent[P // 2:, 0] = torch.log(torch.expm1(3.0 * knots[P // 2:, 0]))
    g2 = spread_growth_table(bent, S)
    assert torch.equal(g2[..., 1:], g[..., 1:])
    assert (g2[-1, :, 0] > g[-1, :, 0]).all() and (g2[0, :, 0] < g[0, :, 0]).all()
    print(f"\n[DUMP] growth | random knots: min {float(g.min()):.3f} max {float(g.max()):.3f}")


def test_forward_grows_the_forecast_band_from_its_origin():
    from utils import assemble_quantiles, spread_growth_init, spread_growth_table
    from config import QUANTILE_LEVELS, N_SPREADS

    P, S = 4, 6
    head_raw = torch.zeros(1, P, S, 1 + 2 * N_SPREADS)
    q, _ = assemble_quantiles(head_raw, torch.tensor([120.0]), tie_beta=1.0,
                              growth=spread_growth_table(spread_growth_init(P), S))
    up, _ = _offsets(q, QUANTILE_LEVELS.index(0.5))
    edge = up[0, ..., -1].reshape(-1)
    assert (edge.diff() > 0).all(), "a flat median's forecast band still widens with the horizon"


def test_growth_and_beta_travel_in_the_state_dict(monkeypatch):
    import model as model_mod
    from config import N_SPREADS, PREDICTION_PATCHES
    from utils import spread_growth_init

    monkeypatch.setattr(model_mod, "SPREAD_TIE_BETA", 0.5)
    tied = model_mod.T1DMAI()
    assert float(tied.state_dict()["spread_tie_beta"]) == 0.5
    assert not tied.spread_growth.requires_grad
    assert not any(p is tied.spread_growth for p in tied.parameters())
    assert tied.spread_growth.shape == (PREDICTION_PATCHES + 1, 2 * N_SPREADS)
    assert torch.equal(tied.spread_growth.detach(), spread_growth_init())
    for key in ("spread_tie_beta", "spread_growth"):
        old = {k: v for k, v in tied.state_dict().items() if k != key}
        with pytest.raises(RuntimeError, match=key):
            model_mod.T1DMAI().load_state_dict(old, strict=True)
    # The √-distance marker was a scalar buffer under the same name: it must not load.
    marker = dict(tied.state_dict(), spread_growth=torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="spread_growth"):
        model_mod.T1DMAI().load_state_dict(marker, strict=True)


def test_no_optimizer_owns_the_growth_knots():
    import model as model_mod
    from risk_loss import KendallGalWeighting
    from train import _build_optimizers

    model = model_mod.T1DMAI()
    muon_opt, adam_opt = _build_optimizers(model, KendallGalWeighting(), 0.02, 3e-4, 0.95)
    for opt in (muon_opt, adam_opt):
        assert not any(p is model.spread_growth for g in opt.param_groups for p in g['params'])
    assert len(adam_opt.param_groups) == 3
    own = adam_opt.param_groups[2]['params']
    assert len(own) == 1 and own[0] is model.step_weight


@pytest.mark.parametrize("key", ["spread_tie_beta", "spread_growth"])
def test_exporter_refuses_a_checkpoint_without_the_marker(tmp_path, key):
    import model as model_mod
    from exporters.modified_forward import load_model

    sd = {k: v for k, v in model_mod.T1DMAI().state_dict().items() if k != key}
    path = tmp_path / "old.pt"
    torch.save({"model_state_dict": sd}, path)
    with pytest.raises(AssertionError, match=key):
        load_model(str(path))


def test_exporter_refuses_the_sqrt_distance_marker(tmp_path):
    import model as model_mod
    from exporters.modified_forward import load_model

    sd = dict(model_mod.T1DMAI().state_dict(), spread_growth=torch.tensor(1.0))
    path = tmp_path / "sqrt.pt"
    torch.save({"model_state_dict": sd}, path)
    with pytest.raises(AssertionError, match="marker"):
        load_model(str(path))


def test_head_file_ships_the_normalized_growth_table():
    import model as model_mod
    from config import N_SPREADS, PATCH_SIZE, PREDICTION_PATCHES
    from exporters.head_weights import head_tensors
    from utils import spread_growth_table

    torch.manual_seed(7)
    model = model_mod.T1DMAI()
    with torch.no_grad():
        model.spread_growth.add_(torch.randn_like(model.spread_growth))
    name, table = head_tensors(model)[-1]
    assert name == "spread_growth"
    assert table.shape == (PREDICTION_PATCHES * PATCH_SIZE, 2 * N_SPREADS)
    want = spread_growth_table(model.spread_growth.detach().double())
    assert torch.allclose(table.double(), want.reshape(-1, 2 * N_SPREADS), atol=1e-6)
    assert torch.allclose(table.mean(dim=0), torch.ones(2 * N_SPREADS), atol=1e-5)
