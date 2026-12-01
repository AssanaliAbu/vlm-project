"""Refiners (src/merger/refiner.py) and the zero-initialised mergers (src/merger/modules.py)."""

import pytest
import torch

from merger.modules import avg_pool_grid, build_merger, n_trainable
from merger.patch_gemma import token_grid
from merger.refiner import (
    REFINERS,
    PatchConvRefiner,
    apply_refiner,
    build_refiner,
    needs_patches,
    parse_arm,
    sincos_2d,
)

# Parameter counts with the default constructor settings (the settings scripts/89 and scripts/36 use via
# build_refiner(arch)). conv and attn are the CNN and Transformer of the report (methods section).
PARAM_COUNTS = {
    "mlp": 1_402_512,
    "conv": 1_414_528,
    "attn": 1_424_064,
    "pconv": 1_420_928,
}
TOKEN_ARMS = ["mlp", "conv", "attn"]


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _tokens(h: int = 4, w: int = 5, scale: float = 27.7) -> torch.Tensor:
    # pooled tokens are scaled by sqrt(768) ~ 27.7 in Gemma's pooler
    return torch.randn(h, w, 768) * scale


@pytest.mark.parametrize("arch", TOKEN_ARMS)
def test_identity_at_init(arch: str) -> None:
    m = build_refiner(arch).eval()
    T = _tokens()
    with torch.no_grad():
        out = m(T)
    assert out.shape == T.shape
    assert out.dtype == torch.float32
    assert torch.allclose(out, T, rtol=0, atol=1e-6)


@pytest.mark.parametrize("arch", TOKEN_ARMS)
def test_bf16_input_gives_fp32_identity(arch: str) -> None:
    m = build_refiner(arch).eval()
    T = _tokens().to(torch.bfloat16)
    with torch.no_grad():
        out = m(T)
    assert out.dtype == torch.float32
    assert torch.equal(out, T.float())


@pytest.mark.parametrize("arch", TOKEN_ARMS)
def test_branch_is_live_after_zero_layer_changes(arch: str) -> None:
    m = build_refiner(arch).eval()
    with torch.no_grad():
        m.w_o.weight.normal_(std=0.02)
        T = _tokens(3, 3)
        out = m(T)
    assert out.shape == T.shape
    assert not torch.allclose(out, T, atol=1e-3)


@pytest.mark.parametrize("arch,expected", sorted(PARAM_COUNTS.items()))
def test_parameter_counts(arch: str, expected: int) -> None:
    m = build_refiner(arch)
    assert sum(p.numel() for p in m.parameters()) == expected
    assert n_trainable(m) == expected


def test_report_arms_are_matched_within_one_percent() -> None:
    conv, attn = (sum(p.numel() for p in build_refiner(a).parameters()) for a in ("conv", "attn"))
    assert abs(attn - conv) / conv < 0.01


def _live(arch: str) -> torch.nn.Module:
    """A refiner whose zero-initialised output layer has been given non-zero weights and bias."""
    m = build_refiner(arch).eval()
    with torch.no_grad():
        m.w_o.weight.normal_(std=0.05)
        m.w_o.bias.normal_(std=0.05)
    return m


@pytest.mark.parametrize("arch", TOKEN_ARMS)
@pytest.mark.parametrize("c", [0.25, 4.0])
def test_correction_scales_linearly_with_the_input(arch: str, c: float) -> None:
    """T' = T + s * f(T / s): multiplying T by c > 0 multiplies the correction T' - T by c exactly.

    Fails if the branch reads un-normalised tokens (f(c T) != f(T)) or if the correction is not
    rescaled by the per-token RMS s (it would then not grow with c)."""
    m = _live(arch)
    T = _tokens(3, 4)
    with torch.no_grad():
        corr = m(T) - T
        corr_c = m(c * T) - c * T
    assert corr.abs().max() > 1e-2  # the branch is live, so the check below is not 0 == 0
    torch.testing.assert_close(corr_c, c * corr, rtol=1e-4, atol=1e-4 * c * float(corr.abs().max()))


def test_transformer_uses_its_2d_positions() -> None:
    """Self-attention alone is permutation-equivariant; with the fixed 2-D positions, moving the tokens
    to other grid cells must change the output beyond the same permutation."""
    m = _live("attn")
    h, w = 3, 4
    T = _tokens(h, w)
    perm = torch.randperm(h * w)
    assert not torch.equal(perm, torch.arange(h * w))
    T_perm = T.reshape(h * w, -1)[perm].reshape(h, w, -1)  # same [h, w, 768] shape, tokens moved
    with torch.no_grad():
        out = m(T).reshape(h * w, -1)[perm]
        out_perm = m(T_perm).reshape(h * w, -1)
    corr = (out - T.reshape(h * w, -1)[perm]).abs().max()
    assert (out_perm - out).abs().max() > 0.05 * corr


def test_patch_reading_refiner_identity_and_shape() -> None:
    m = build_refiner("pconv").eval()
    assert isinstance(m, PatchConvRefiner) and needs_patches(m)
    T, P = _tokens(2, 3), torch.randn(6, 9, 768)
    with torch.no_grad():
        out = apply_refiner(m, T, P)
    assert out.shape == T.shape
    assert torch.allclose(out, T, rtol=0, atol=1e-6)


def test_apply_refiner_ignores_patches_for_token_arms() -> None:
    m = build_refiner("conv").eval()
    assert not needs_patches(m)
    T = _tokens(2, 2)
    with torch.no_grad():
        assert torch.equal(apply_refiner(m, T, P=torch.zeros(1)), m(T))


def test_registry_and_parse_arm() -> None:
    assert {"mlp", "conv", "attn", "convL", "pconv", "pconvL"} <= set(REFINERS)
    assert parse_arm("conv:2") == ("conv", 2, None)
    assert parse_arm("mlp:0:-docvqa") == ("mlp", 0, "docvqa")


def test_sincos_2d_shape_and_range() -> None:
    pe = sincos_2d(3, 5, 16, "cpu")
    assert pe.shape == (3, 5, 16)
    assert pe.abs().max() <= 1.0
    # row 0 / column 0 have angle 0: sin = 0 and cos = 1 in their halves
    assert torch.equal(pe[0, :, :4], torch.zeros(5, 4))
    assert torch.equal(pe[:, 0, 12:], torch.ones(3, 4))


@pytest.mark.parametrize("name,k", [("B", 3), ("B", 6), ("Bwide", 3)])
def test_merger_equals_average_pooling_at_init(name: str, k: int) -> None:
    """Step-0 equivalence (at initialisation the merger equals plain average pooling) on a 12 x 12 patch grid."""
    m = build_merger(name).eval()
    patches = torch.randn(1, 12, 12, 768)
    with torch.no_grad():
        out = m(patches, k)
    assert out.shape == (1, 12 // k, 12 // k, 768)
    assert torch.allclose(out, avg_pool_grid(patches, k), rtol=0, atol=1e-6)


def test_avg_pool_grid_hand_example() -> None:
    x = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4, 1)
    out = avg_pool_grid(x, 2)[0, :, :, 0]
    assert torch.equal(out, torch.tensor([[2.5, 4.5], [10.5, 12.5]]))


def test_hires_merger_residual_is_zero_at_init() -> None:
    m = build_merger("H").eval()
    hi, base = torch.randn(1, 12, 12, 768), torch.randn(1, 2, 2, 768)
    with torch.no_grad():
        r = m.residual(hi, base, 6)
    assert r.shape == base.shape
    assert torch.count_nonzero(r) == 0


def test_token_grid_skips_padding() -> None:
    # 6 x 4 patch grid (x 0..5, y 0..3), row-major, plus two padding rows at position -1
    ys, xs = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
    pos = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
    pos = torch.cat([pos, torch.full((2, 2), -1)], 0)
    assert token_grid(pos, 2) == (3, 2)
