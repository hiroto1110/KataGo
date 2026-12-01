"""Unit tests for KataGo D4-equivariant Transformer and .bin.gz reverse loader."""

from __future__ import annotations

import os
import sys

import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402
from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402

from d4_equiv.d4_group import (  # noqa: E402
    D4_INV,
    D4_MAT2,
    D4_MUL,
    build_channel_gather,
    build_head_qk_and_rope_tables,
)
from d4_equiv.d4_model import (  # noqa: E402
    D4ArchSpec,
    D4EquivariantKataGoModel,
    build_v_head_gather,
)
from d4_equiv.load_bin_gz import load_transformer_from_bin_gz  # noqa: E402


_KATAGO_ROOT = os.path.dirname(_KATAGO_PYTHON_DIR)
BIN_GZ_PATH = os.path.join(_KATAGO_ROOT, "d4_work", "models", "kata1-tf2-b10c384-s2941M-d5872M.bin.gz")


def test_d4_group_and_representations() -> None:
    grid = torch.arange(361).reshape(1, 1, 19, 19)
    for a in range(8):
        for b in range(8):
            ab = apply_symmetry(apply_symmetry(grid, b), a)
            assert torch.equal(ab, apply_symmetry(grid, D4_MUL[a][b]))
        assert D4_MUL[a][D4_INV[a]] == 0
        assert D4_MUL[D4_INV[a]][a] == 0
        assert torch.allclose(D4_MAT2[a].T @ D4_MAT2[a], torch.eye(2))

    g_mix = build_channel_gather([("A1", 10), ("Quot4_axis", 2), ("Quot4_diag", 2), ("Reg8", 3)])
    assert g_mix.shape == (8, 10 + 8 + 8 + 24)

    for h_spec, exp_kinds in (
        (["Quot4_axis", "A1", "A1"], None),
        (["Quot4_diag", "A1", "A1"], None),
        (["Reg8"], ["gen"] * 16),
        (["A1_q4r8"] * 2, ["axis", "diag", "gen"] * 2),
        (["A1_4q4"] * 2, ["axis", "axis", "diag", "diag"] * 2),
    ):
        hg, qkg, _, _, n_free, kinds = build_head_qk_and_rope_tables(h_spec)
        vg = build_v_head_gather(h_spec)
        if exp_kinds is not None:
            assert kinds == exp_kinds
            assert n_free == len(exp_kinds)
        for a in range(8):
            for b in range(8):
                assert torch.equal(hg[D4_MUL[a][b]], hg[b][hg[a]])
                assert torch.equal(qkg[D4_MUL[a][b]], qkg[b][qkg[a]])
                assert torch.equal(vg[D4_MUL[a][b]], vg[b][vg[a]])


def _assert_model_d4_equivariant(model: torch.nn.Module, board_size: int = 19, tol: float = 1e-4) -> None:
    torch.manual_seed(123)
    B = 2
    x_sp = torch.zeros(B, 22, 19, 19, dtype=torch.float32)
    x_sp[:, 0, :board_size, :board_size] = 1.0
    x_sp[:, 1:, :board_size, :board_size] = (torch.rand(B, 21, board_size, board_size) > 0.7).float()
    x_gl = torch.randn(B, 19, dtype=torch.float32) * 0.3

    was_training = model.training
    model.eval()
    with torch.no_grad():
        out0 = model(x_sp, x_gl)[0]
        for g in range(1, 8):
            xg = apply_symmetry(x_sp, g)
            og = model(xg, x_gl)[0]
            # Policy (B, K, 362): board equivariant, pass invariant
            pol0_b = apply_symmetry(out0[0][:, :, :361].reshape(B, -1, 19, 19), g).reshape(B, -1, 361)
            pol0_p = out0[0][:, :, 361:]
            pol_expected = torch.cat([pol0_b, pol0_p], dim=-1)
            assert (og[0] - pol_expected).abs().max().item() < tol, f"policy diff at g={g}"

            # Value, miscvalue, moremiscvalue, scorebelief: invariant
            for idx in (1, 2, 3, 8):
                diff = (og[idx] - out0[idx]).abs().max().item()
                assert diff < tol, f"scalar head idx={idx} diff={diff} at g={g}"

            # Ownership, scoring, futurepos, seki: equivariant
            for idx in (4, 5, 6, 7):
                expected = apply_symmetry(out0[idx], g)
                diff = (og[idx] - expected).abs().max().item()
                assert diff < tol, f"spatial head idx={idx} diff={diff} at g={g}"
    if was_training:
        model.train()


def test_d4_equivariant_tf2_random_19_and_13() -> None:
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    arch = D4ArchSpec.make_tf2_b10c384(n_reg8_trunk=4, n_reg8_mid=2, n_reg8_ffn=8)
    d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19)
    d4_model.base_model.use_flex_attention = False

    # Re-initialize unconstrained weights randomly so even 0-initialized layers are non-trivial
    with torch.no_grad():
        for p in d4_model.trainable_parameters():
            if p.numel() > 0:
                p.add_(torch.randn_like(p) * 0.05)

    free_cnt, total_cnt = d4_model.count_equiv_and_total_params()
    assert free_cnt < total_cnt
    _assert_model_d4_equivariant(d4_model, board_size=19, tol=1e-4)
    _assert_model_d4_equivariant(d4_model, board_size=13, tol=1e-4)


def test_export_to_standard_model_and_grad_step() -> None:
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    arch = D4ArchSpec.make_tf2_b10c384(n_reg8_trunk=4, n_reg8_mid=2, n_reg8_ffn=8)
    d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19)
    d4_model.base_model.use_flex_attention = False

    # Export check
    std_model = d4_model.export_to_standard_model()
    std_model.use_flex_attention = False
    x_sp = torch.zeros(2, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_sp[:, 1] = (torch.rand(2, 19, 19) > 0.7).float()
    x_gl = torch.randn(2, 19) * 0.2

    d4_model.eval()
    with torch.no_grad():
        o_d4 = d4_model(x_sp, x_gl)[0]
        o_std = std_model(x_sp, x_gl)[0]
        for a, b in zip(o_d4, o_std):
            assert (a - b).abs().max().item() < 1e-6

    # 1-step backward + AdamW update, then verify equivariance persists
    d4_model.train()
    opt = torch.optim.AdamW(d4_model.trainable_parameters(), lr=1e-3)
    opt.zero_grad()
    out = d4_model(x_sp, x_gl)[0]
    loss = (
        out[0].square().mean()
        + out[1].square().mean()
        + out[2].square().mean()
        + out[3].square().mean()
        + out[4].square().mean()
        + out[5].square().mean()
        + out[6].square().mean()
        + out[7].square().mean()
        + out[8].square().mean()
    )
    loss.backward()
    for p in d4_model.trainable_parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    opt.step()

    _assert_model_d4_equivariant(d4_model, board_size=19, tol=1e-4)


def test_pure_a1_and_new_rope_variants() -> None:
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    configs_to_test = [
        D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=0,
            n_reg8_mid=0,
            n_reg8_ffn=0,
            attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=32,
        ),
        D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=4,
            n_reg8_mid=2,
            n_reg8_ffn=8,
            attn_head_specs=[["A1_4q4"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=16,
        ),
    ]
    x_sp = torch.zeros(2, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_sp[:, 1] = (torch.rand(2, 19, 19) > 0.7).float()
    x_gl = torch.randn(2, 19) * 0.2

    for arch in configs_to_test:
        d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19)
        d4_model.base_model.use_flex_attention = False
        with torch.no_grad():
            for p in d4_model.trainable_parameters():
                if p.numel() > 0:
                    p.add_(torch.randn_like(p) * 0.05)

        _assert_model_d4_equivariant(d4_model, board_size=19, tol=1e-4)
        _assert_model_d4_equivariant(d4_model, board_size=13, tol=1e-4)

        std_model = d4_model.export_to_standard_model()
        std_model.use_flex_attention = False
        d4_model.eval()
        with torch.no_grad():
            o_d4 = d4_model(x_sp, x_gl)[0]
            o_std = std_model(x_sp, x_gl)[0]
            for a, b in zip(o_d4, o_std):
                assert (a - b).abs().max().item() < 1e-6

        d4_model.train()
        opt = torch.optim.AdamW(d4_model.trainable_parameters(), lr=1e-3)
        opt.zero_grad()
        out = d4_model(x_sp, x_gl)[0]
        loss = sum(t.square().mean() for t in out)
        loss.backward()
        for p in d4_model.trainable_parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        opt.step()
        _assert_model_d4_equivariant(d4_model, board_size=19, tol=1e-4)


def test_bin_gz_reverse_loader_exists_and_valid() -> None:
    if not os.path.exists(BIN_GZ_PATH):
        return
    m, info = load_transformer_from_bin_gz(BIN_GZ_PATH, device="cpu")
    m.use_flex_attention = False
    assert info.config_name == "b10c384h6nbttflrs-fson-silu-rsnh"
    x_sp = torch.zeros(1, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_gl = torch.zeros(1, 19)
    with torch.no_grad():
        out = m(x_sp, x_gl)[0]
    for t in out:
        assert torch.isfinite(t).all()


def _assert_native_adjoint_and_step(d4_model: D4EquivariantKataGoModel, x_sp: torch.Tensor, x_gl: torch.Tensor) -> None:
    """Verify native adjoint pullback matches functional_call within 1e-5 and preserves D4 equivariance."""
    d4_model.train()
    params = d4_model.all_trainable_parameters()
    for p in params:
        p.grad = None
    out_fc = d4_model(x_sp, x_gl)[0]
    loss_fc = sum(t.square().mean() for t in out_fc)
    loss_fc.backward()
    grads_fc = [p.grad.detach().clone() for p in params]

    for p in params:
        p.grad = None
    d4_model.set_native_grad_flags(train_constrained=True, train_unconstrained=True)
    d4_model.sync_into_base_model()
    out_nat = d4_model.base_model(x_sp, x_gl)[0]
    loss_nat = sum(t.square().mean() for t in out_nat)
    loss_nat.backward()
    d4_model.pull_grads_from_base_model(zero_base_grads=True)

    for p, g_fc in zip(params, grads_fc):
        assert p.grad is not None
        diff = float((p.grad - g_fc).abs().max().item())
        assert diff < 1e-5, f"Native adjoint grad diff too large: {diff}"

    opt = torch.optim.AdamW(params, lr=1e-3)
    opt.step()
    d4_model.sync_into_base_model()
    _assert_model_d4_equivariant(d4_model.base_model, board_size=19, tol=1e-4)


def test_native_adjoint_matches_functional_call() -> None:
    torch.manual_seed(77)
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    arch = D4ArchSpec.make_tf2_b10c384(
        n_reg8_trunk=4,
        n_reg8_mid=2,
        n_reg8_ffn=8,
        attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
        a1_head_v_a1_channels=16,
    )
    d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19)
    d4_model.base_model.use_flex_attention = False
    with torch.no_grad():
        for p in d4_model.all_trainable_parameters():
            if p.numel() > 0:
                p.add_(torch.randn_like(p) * 0.05)

    x_sp = torch.zeros(2, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_sp[:, 1] = (torch.rand(2, 19, 19) > 0.7).float()
    x_gl = torch.randn(2, 19) * 0.2
    _assert_native_adjoint_and_step(d4_model, x_sp, x_gl)


def test_chunked_teacher_targets_exact() -> None:
    from d4_equiv.gpu_distill import compute_teacher_targets
    from katago.train.model_pytorch import Model

    torch.manual_seed(99)
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    m = Model(cfg, pos_len=19)
    m.initialize()
    m.use_flex_attention = False
    m.eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.numel() > 0:
                p.add_(torch.randn_like(p) * 0.02)

    x_sp = torch.zeros(2, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_sp[:, 1] = (torch.rand(2, 19, 19) > 0.7).float()
    x_gl = torch.randn(2, 19) * 0.2

    t_c1 = compute_teacher_targets(m, x_sp, x_gl, num_symms=8, use_bf16=False, symm_chunk=1)
    t_c4 = compute_teacher_targets(m, x_sp, x_gl, num_symms=8, use_bf16=False, symm_chunk=4)
    t_c8 = compute_teacher_targets(m, x_sp, x_gl, num_symms=8, use_bf16=False, symm_chunk=8)

    for a, b, c in zip(t_c1, t_c4, t_c8):
        assert (a - b).abs().max().item() < 1e-5
        assert (a - c).abs().max().item() < 1e-5


def test_q4mixed_t8m4f16_q4r8_equivariance_and_adjoint() -> None:
    torch.manual_seed(108)
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    arch = D4ArchSpec.make_tf2_b10c384(
        n_reg8_trunk=8,
        n_reg8_mid=4,
        n_reg8_ffn=16,
        attn_head_specs=[
            ["Quot4_axis" if i % 2 == 0 else "Quot4_diag", "A1_q4r8", "A1_q4r8"] for i in range(20)
        ],
        quot4_v_a1_channels=16,
        a1_head_v_a1_channels=16,
    )
    d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19)
    d4_model.base_model.use_flex_attention = False
    assert d4_model.count_equiv_and_total_params() == (5854973, 10580725)

    with torch.no_grad():
        for p in d4_model.all_trainable_parameters():
            if p.numel() > 0:
                p.add_(torch.randn_like(p) * 0.05)

    x_sp = torch.zeros(4, 22, 19, 19)
    x_sp[:, 0] = 1.0
    x_sp[:, 1] = (torch.rand(4, 19, 19) > 0.7).float()
    x_gl = torch.randn(4, 19) * 0.2

    _assert_model_d4_equivariant(d4_model, board_size=19, tol=1e-4)
    _assert_native_adjoint_and_step(d4_model, x_sp[:2], x_gl[:2])

    if os.path.exists(BIN_GZ_PATH):
        from d4_equiv.mini_distill_check import build_condition_model

        orig_model, _ = load_transformer_from_bin_gz(BIN_GZ_PATH, device="cpu")
        orig_model.use_flex_attention = False
        built, info = build_condition_model(
            "inherit_Q4mixed_t8m4f16_q4r8",
            orig_model,
            x_sp[:4],
            x_gl[:4],
            x_sp[:2],
            x_gl[:2],
        )
        assert float(info["perm_sanity_maxdiff"]) < 1e-4
        assert built.count_equiv_and_total_params() == (5854973, 10580725)
        _assert_model_d4_equivariant(built, board_size=19, tol=1e-4)
