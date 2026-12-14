"""The B-spline step decoder: the weight matrix, the node rule, and the seam statistics."""

import pytest
import torch

from config import D_MODEL, LOOKAHEAD_PATCHES, PATCH_SIZE, PREDICTION_PATCHES, QUANTILE_LEVELS
from tests.forward_inputs import right_edge_inputs

S = PATCH_SIZE
L = PREDICTION_PATCHES
LA = LOOKAHEAD_PATCHES
N_CTX = 40
ROWS = 24          # the seam ratios are batch means, not per-row

# Row (i-1)*S+j = step j of patch i. L=4 left-only: j=0,i=1 at u=1-2.5/6, o=-1 clamps onto node0.
PIN_LEFT_END = (0.4376929012345679, 0.5292245370370370, 0.0330825617283950, 0.0, 0.0)
# Mirror: no left node (lo=1, hi=L+1); j=S-1 of i=L at u=2.5/6, o=+2 clamps onto right node L+1.
PIN_RIGHT_END = (0.0, 0.0, 0.0330825617283950, 0.5292245370370370, 0.4376929012345679)
# The cubic at u=2.5/6 with no clamp: what the last horizon step reads given two lookahead nodes.
PIN_LAST_STEP = (0.03308256172839505, 0.5292245370370371, 0.4256365740740741, 0.01205632716049383)

_SEAM_STEP = [p * S + S - 1 for p in range(L - 1)]


def _seam_ratios(curve: torch.Tensor) -> "tuple[float, float]":
    """A slope change spans the edge from either side, so both second differences there count."""
    n = curve.shape[1]
    d = curve[:, 1:] - curve[:, :-1]
    dd = d[:, 1:] - d[:, :-1]
    seam = torch.zeros(n - 1, dtype=torch.bool)
    seam[_SEAM_STEP] = True
    curv = torch.zeros(n - 2, dtype=torch.bool)
    for j in _SEAM_STEP:
        curv[j - 1] = True
        if j < n - 2:
            curv[j] = True
    return (
        float(d[:, seam].abs().mean() / d[:, ~seam].abs().mean().clamp_min(1e-12)),
        float(dd[:, curv].abs().mean() / dd[:, ~curv].abs().mean().clamp_min(1e-12)),
    )


@pytest.fixture(scope="module")
def scaled_model():
    """Head output x100: at init the median is flat to 1e-2 risk, so seam ratios read rounding."""
    from model import T1DMAI
    torch.manual_seed(0)
    m = T1DMAI().eval()
    with torch.no_grad():
        m.bg_head[-1].weight.mul_(100.0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def forecast_batch():
    return right_edge_inputs(ROWS, n_ctx=N_CTX, seed=0)


def test_bspline_step_weights_shape_and_rows_sum_to_one():
    from utils import bspline_step_weights

    for span in (1, 2, L, 8):
        for has_left in (False, True):
            for has_right in (False, True):
                W = bspline_step_weights(span, has_left, has_right)
                assert W.shape == (span * S, span + has_left + has_right), (
                    f"L={span} left={has_left} right={has_right} shape {tuple(W.shape)}")
                assert torch.allclose(W.sum(1), torch.ones(span * S), atol=1e-6), (
                    f"L={span} left={has_left} right={has_right} rows do not sum to 1")
    print(f"\n[DUMP] bspline_step_weights | shapes and unit row sums over L in "
          f"(1, 2, {L}, 8) x both ends ✓")


@pytest.mark.skipif(L != 4, reason="the pinned rows are the L=4 matrix")
def test_bspline_step_weights_end_nodes_absorb_the_clamped_weight():
    from utils import bspline_step_weights

    left = bspline_step_weights(L, True, False)[0]
    right = bspline_step_weights(L, False, True)[(L - 1) * S + S - 1]
    print(f"\n[DUMP] bspline_step_weights | left-end row {[round(v, 6) for v in left.tolist()]}"
          f" right-end row {[round(v, 6) for v in right.tolist()]}")

    assert torch.allclose(left, torch.tensor(PIN_LEFT_END), atol=1e-6)
    assert torch.allclose(right, torch.tensor(PIN_RIGHT_END), atol=1e-6)


def test_forecast_step_weights_are_the_spline_over_context_horizon_and_lookahead():
    """(P*S, P+LA+1): column 0 is the last context patch; its weight dies along the horizon."""
    from utils import bspline_step_weights, forecast_step_weights

    W = forecast_step_weights()
    assert W.shape == (L * S, L + LA + 1)
    assert torch.equal(W, bspline_step_weights(L, True, LA))
    assert torch.allclose(W.sum(1), torch.ones(L * S), atol=1e-6)
    assert (W >= 0).all()
    assert float(W[0, 0]) > 0.0 and float(W[-1, 0]) == 0.0
    assert (W[:, 0].diff() <= 0).all(), "the context node's weight never grows with the horizon"


@pytest.mark.skipif(LA < 2, reason="the unclamped last row needs two lookahead nodes")
def test_the_last_horizon_step_reads_real_nodes_past_the_horizon():
    """Last step of patch P, u=2.5/6, over nodes P-1..P+2; with no lookahead node P took 0.967."""
    from utils import bspline_step_weights, forecast_step_weights

    last = forecast_step_weights()[-1]
    print(f"\n[DUMP] last horizon step | weights on nodes P-1..P+2 "
          f"{[round(v, 6) for v in last[L - 1:L + 3].tolist()]}")
    assert torch.allclose(last[L - 1:L + 3], torch.tensor(PIN_LAST_STEP), atol=1e-6)
    assert float(last[L + 1:].sum()) > 0.43, "the lookahead nodes carry the step's right side"
    clamped = bspline_step_weights(L, True, 0)[-1]
    assert float(clamped[L]) == pytest.approx(0.9669, abs=1e-4), "no lookahead: node P repeats"


def test_step_states_read_the_last_context_patch_the_horizon_and_the_lookahead_only():
    """Nodes are x[:, T-P-LA-1:]; anything left of them, pad or context, cannot enter."""
    from utils import forecast_step_weights, step_states

    N = L + LA + 1
    T = N + 11
    torch.manual_seed(4)
    x = torch.randn(2, T, D_MODEL)
    h = step_states(x)
    assert h.shape == (2, L, S, D_MODEL)

    poisoned = x.clone()
    poisoned[:, :T - N] = 1e6
    h_pois = step_states(poisoned)
    print(f"\n[DUMP] nodes | max|h| = {float(h.abs().max()):.3f}, "
          f"poisoned max|h| = {float(h_pois.abs().max()):.3f}")
    assert torch.equal(h, h_pois)

    W = forecast_step_weights()
    assert torch.allclose(h[0].reshape(L * S, D_MODEL), W @ x[0, T - N:], atol=1e-5)

    eye_like = torch.zeros(L * S, N)
    eye_like[:, 0] = 1.0
    h_ctx = step_states(x, eye_like)
    assert torch.allclose(h_ctx, x[:, T - N].view(2, 1, 1, D_MODEL).expand_as(h_ctx))
    with pytest.raises(AssertionError):
        step_states(x, torch.zeros(L * S, N - 1))


def test_step_weight_is_a_fixed_spline_buffer_that_draws_no_rng():
    from model import T1DMAI
    from utils import forecast_step_weights

    torch.manual_seed(11)
    model = T1DMAI()
    after = torch.rand(1)
    assert not model.step_weight.requires_grad
    assert not any(p is model.step_weight for p in model.parameters())
    assert "step_weight" in model.state_dict()
    assert torch.equal(model.step_weight, forecast_step_weights())
    row_dev = float((model.step_weight.sum(dim=1) - 1.0).abs().max())
    print(f"\n[DUMP] step_weight | row-sum dev {row_dev:.3e}")
    assert row_dev < 1e-6

    torch.manual_seed(11)
    ref = T1DMAI()
    assert torch.equal(after, torch.rand(1)), "building the model consumed a different RNG stream"
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters()))


def test_step_weight_moves_the_forecast(forecast_batch):
    from model import T1DMAI

    torch.manual_seed(12)
    model = T1DMAI()
    patches, attn, anchor_bg = forecast_batch
    with torch.no_grad():
        _q0, m0 = model(patches, attn, anchor_bg)
        model.step_weight.zero_()
        model.step_weight[:, 0] = 1.0
        _q1, m1 = model(patches, attn, anchor_bg)
    gap = float((m1 - m0).abs().max())
    print(f"\n[DUMP] step_weight | median moved {gap:.3e}")
    assert gap > 0.0
    # Every step reads the last context patch alone, so the median is flat over the horizon.
    assert torch.allclose(m1, m1[:, :1, :1].expand_as(m1), atol=1e-5)


def test_no_optimizer_owns_the_step_map():
    from model import T1DMAI
    from risk_loss import KendallGalWeighting
    from train import _build_optimizers

    model = T1DMAI()
    muon_opt, adam_opt = _build_optimizers(model, KendallGalWeighting(), 0.02, 3e-4, 0.95)
    for opt in (muon_opt, adam_opt):
        assert not any(p is model.step_weight for g in opt.param_groups for p in g['params'])
    assert len(adam_opt.param_groups) == 2


def test_seam_step_and_slope_change_track_the_interior(scaled_model, forecast_batch):
    patches, attn, anchor_bg = forecast_batch
    with torch.no_grad():
        _q, median = scaled_model(patches, attn, anchor_bg)

    r_step, r_curv = _seam_ratios(median.reshape(ROWS, L * S))
    print(f"\n[DUMP] seam/interior | step {r_step:.3f} slope change {r_curv:.3f}")
    assert 0.5 <= r_step <= 2.0, f"seam/interior step ratio {r_step:.3f}"
    assert 0.5 <= r_curv <= 2.0, f"seam/interior slope-change ratio {r_curv:.3f}"


def test_a_per_patch_constant_decode_fails_that_band(scaled_model, forecast_batch):
    """The band is not vacuous: a per-patch-constant decode puts every change on the edges."""
    from utils import assemble_quantiles, spread_growth_table

    patches, attn, anchor_bg = forecast_batch
    cap: dict[str, torch.Tensor] = {}
    handle = scaled_model.final_norm.register_forward_hook(
        lambda _m, _i, out: cap.__setitem__('x', out))
    try:
        with torch.no_grad():
            scaled_model(patches, attn, anchor_bg)
    finally:
        handle.remove()

    node = cap['x'][:, -L:]
    B = node.shape[0]
    with torch.no_grad():
        head_raw = scaled_model.bg_head(node.unsqueeze(2).expand(B, L, S, D_MODEL))
        _q, median = assemble_quantiles(
            head_raw, anchor_bg, tie_beta=scaled_model.spread_tie_beta,
            growth=spread_growth_table(scaled_model.spread_growth))
    r_step, r_curv = _seam_ratios(median.reshape(ROWS, L * S))
    print(f"\n[DUMP] per-patch-constant control | step {r_step:.3g} slope change {r_curv:.3g}")

    assert r_step > 2.0 and r_curv > 2.0


def test_init_median_is_the_anchor_at_every_step():
    """At BG_HEAD_INIT_SCALE the head's output is near zero, so the median sits on f(anchor_bg)."""
    from model import T1DMAI
    from utils import kovatchev_f

    torch.manual_seed(0)
    m = T1DMAI().eval()
    patches, attn, anchor_bg = right_edge_inputs(ROWS, n_ctx=N_CTX, seed=1)
    with torch.no_grad():
        _q, median = m(patches, attn, anchor_bg)
    dev = float((median - kovatchev_f(anchor_bg).view(-1, 1, 1)).abs().max())
    print(f"\n[DUMP] init | max|median - f(anchor_bg)| over every step = {dev:.4f}")

    assert dev < 0.05


def test_median_is_the_middle_quantile_and_the_fan_ascends(scaled_model, forecast_batch):
    patches, attn, anchor_bg = forecast_batch
    with torch.no_grad():
        q_tau, median = scaled_model(patches, attn, anchor_bg)
    k = QUANTILE_LEVELS.index(0.5)
    diffs = q_tau[..., 1:] - q_tau[..., :-1]
    print(f"\n[DUMP] fan | median == q_tau[..., {k}], min adjacent gap "
          f"{float(diffs.min()):.3e}")

    assert torch.equal(median, q_tau[..., k])
    assert (diffs > 0).all()
