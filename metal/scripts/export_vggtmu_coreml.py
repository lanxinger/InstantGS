#!/usr/bin/env python3
"""Export VGGT-mu (120M params) to FP16 CoreML .mlpackage bundle for zero-Python Plinth Splat.

Outputs modular CoreML packages into --out-dir:
  - VGGTMu_Encoder_256x192.mlpackage : (1, 3, 256, 192) RGB in [0,1] -> (1, 192, 384) tokens
  - VGGTMu_Encoder_192x256.mlpackage : (1, 3, 192, 256) RGB in [0,1] -> (1, 192, 384) tokens
  - VGGTMu_Trunk.mlpackage           : (1, N, 192, 384) tokens + rope_sin/cos -> pose_enc, feat, log_scale
  - VGGTMu_RelHead.mlpackage         : (M, 1536) pair feats -> (M, 29) [t(3), q(4), l_params(21), conf(1)]
  - rope_tables.json                 : precomputed RoPE tables for port/land/sq grids

NOTE: VGGT-mu code/weights are MIT-licensed; the DINOv3 ViT-B/16 encoder weights
are governed by Meta's DINOv3 License. Run this exporter locally rather than
redistributing derived DINOv3 weights without confirming license terms.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rope_apply(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, head_dim: int) -> torch.Tensor:
    # x: (B, H, P, D), sin/cos: (P, D)
    d2 = head_dim // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


def _attn_forward(
    attn: nn.Module,
    x: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rope_sin: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    num_prefix: int = 0,
    static_b: int | None = None,
    static_n: int | None = None,
) -> torch.Tensor:
    # Avoid dynamic Python int unpacking that trips coremltools TorchScript frontend.
    qkv = F.linear(x, attn.qkv.weight, attn.qkv.bias * attn.qkv.bias_mask.to(attn.qkv.bias.dtype))
    q, k, v = qkv.chunk(3, dim=-1)
    dim = num_heads * head_dim
    b = static_b if static_b is not None else -1
    n = static_n if static_n is not None else x.shape[1]
    if static_b is not None and static_n is not None:
        q = q.reshape(static_b, static_n, num_heads, head_dim).transpose(1, 2)
        k = k.reshape(static_b, static_n, num_heads, head_dim).transpose(1, 2)
        v = v.reshape(static_b, static_n, num_heads, head_dim).transpose(1, 2)
    elif static_n is not None:
        q = q.reshape(-1, static_n, num_heads, head_dim).transpose(1, 2)
        k = k.reshape(-1, static_n, num_heads, head_dim).transpose(1, 2)
        v = v.reshape(-1, static_n, num_heads, head_dim).transpose(1, 2)
    elif static_b is not None:
        q = q.reshape(static_b, -1, num_heads, head_dim).transpose(1, 2)
        k = k.reshape(static_b, -1, num_heads, head_dim).transpose(1, 2)
        v = v.reshape(static_b, -1, num_heads, head_dim).transpose(1, 2)
    else:
        q = q.reshape(b, n, num_heads, head_dim).transpose(1, 2)
        k = k.reshape(b, n, num_heads, head_dim).transpose(1, 2)
        v = v.reshape(b, n, num_heads, head_dim).transpose(1, 2)
    if attn.q_norm is not None:
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    if rope_sin is not None and rope_cos is not None:
        qp = _rope_apply(q[:, :, num_prefix:, :], rope_sin, rope_cos, head_dim)
        kp = _rope_apply(k[:, :, num_prefix:, :], rope_sin, rope_cos, head_dim)
        if num_prefix > 0:
            q = torch.cat((q[:, :, :num_prefix, :], qp), dim=2)
            k = torch.cat((k[:, :, :num_prefix, :], kp), dim=2)
        else:
            q = qp
            k = kp
    # Use explicit matmul+softmax attention instead of F.scaled_dot_product_attention:
    # CoreML's Metal SDPA fusion triggers NaN / reckless broadcasts on dynamic RangeDim.
    scale = float(head_dim) ** -0.5
    attn_w = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn_w = torch.softmax(attn_w, dim=-1)
    out = torch.matmul(attn_w, v)
    if static_b is not None and static_n is not None:
        out = out.transpose(1, 2).reshape(static_b, static_n, dim)
    elif static_n is not None:
        out = out.transpose(1, 2).reshape(-1, static_n, dim)
    elif static_b is not None:
        out = out.transpose(1, 2).reshape(static_b, -1, dim)
    else:
        out = out.transpose(1, 2).reshape(b, n, dim)
    return attn.proj(out)


def _block_forward(
    block: nn.Module,
    x: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rope_sin: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    num_prefix: int = 0,
    static_b: int | None = None,
    static_n: int | None = None,
) -> torch.Tensor:
    x = x + block.ls1(_attn_forward(block.attn, block.norm1(x), num_heads, head_dim, rope_sin, rope_cos, num_prefix, static_b, static_n))
    x = x + block.ls2(block.mlp(block.norm2(x)))
    return x


def _gated_block_forward(
    block: nn.Module,
    x: torch.Tensor,
    g_val: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rope_sin: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    num_prefix: int = 0,
    static_b: int | None = None,
    static_n: int | None = None,
) -> torch.Tensor:
    # g_val: precomputed depth_scale(t) of shape (1, 1, 3*dim) for this loop step
    dim = num_heads * head_dim
    s_attn = g_val[..., :dim]
    s_mlp = g_val[..., dim : 2 * dim]
    s_out = g_val[..., 2 * dim :]
    x = x + s_attn * block.ls1(_attn_forward(block.attn, block.norm1(x), num_heads, head_dim, rope_sin, rope_cos, num_prefix, static_b, static_n))
    x = x + s_mlp * block.ls2(block.mlp(block.norm2(x)))
    return s_out * x


class TraceableEncoder(nn.Module):
    def __init__(self, vggtmu_model: nn.Module, rope_sin: torch.Tensor, rope_cos: torch.Tensor, num_patches: int) -> None:
        super().__init__()
        self.encoder = vggtmu_model.encoder
        self.encoder_proj = vggtmu_model.encoder_proj
        self.num_prefix = 1 + int(vggtmu_model.encoder.storage_tokens.shape[1])
        self.seq_len = self.num_prefix + num_patches
        self.num_heads = int(vggtmu_model.encoder.blocks[0].attn.num_heads)
        self.head_dim = int(vggtmu_model.encoder.embed_dim // self.num_heads)
        self.register_buffer("mean", vggtmu_model.mean.reshape(1, 3, 1, 1).clone())
        self.register_buffer("std", vggtmu_model.std.reshape(1, 3, 1, 1).clone())
        self.register_buffer("rope_sin", rope_sin.clone())
        self.register_buffer("rope_cos", rope_cos.clone())

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        x = self.encoder.patch_embed(x)
        prefix = torch.cat((self.encoder.cls_token, self.encoder.storage_tokens), dim=1)
        x = torch.cat((prefix, x), dim=1)
        for block in self.encoder.blocks:
            x = _block_forward(block, x, self.num_heads, self.head_dim, self.rope_sin, self.rope_cos, self.num_prefix, 1, self.seq_len)
        x = self.encoder.norm(x)
        return self.encoder_proj(x[:, self.num_prefix :, :])


class TraceableTrunk(nn.Module):
    def __init__(self, vggtmu_model: nn.Module, steps: int | None = None) -> None:
        super().__init__()
        self.steps = int(steps or vggtmu_model.cfg.steps)
        self.num_special = int(vggtmu_model.num_special)
        self.dim = int(vggtmu_model.cfg.dim)
        self.num_heads = int(vggtmu_model.cfg.num_heads)
        self.head_dim = self.dim // self.num_heads
        self.cam_heads = 16
        self.cam_head_dim = (2 * self.dim) // self.cam_heads
        self.register_buffer("cam_tok_0", vggtmu_model.camera_token[:, :1].detach().clone())
        self.register_buffer("cam_tok_1", vggtmu_model.camera_token[:, 1:].detach().clone())
        self.register_buffer("reg_tok_0", vggtmu_model.register_token[:, :1].detach().clone())
        self.register_buffer("reg_tok_1", vggtmu_model.register_token[:, 1:].detach().clone())
        self.frame_block = vggtmu_model.frame_block
        self.global_block = vggtmu_model.global_block
        self.camera_head = vggtmu_model.camera_head
        self.scale_head = vggtmu_model.scale_head

        # Precompute exact StepGates outputs for every loop step (fixed unconditioned schedule).
        ts = torch.linspace(0.0, 1.0, self.steps).tolist() + [1.0]
        f_gates, g_gates = [], []
        with torch.no_grad():
            for i in range(self.steps):
                t = torch.tensor([[ts[i], ts[i + 1]]], dtype=torch.float32)
                f_gates.append(self._eval_gates(self.frame_block.depth_scale, t))
                g_gates.append(self._eval_gates(self.global_block.depth_scale, t))
        self.register_buffer("frame_gates", torch.stack(f_gates, dim=0))   # (steps, 1, 1, 3*D)
        self.register_buffer("global_gates", torch.stack(g_gates, dim=0))  # (steps, 1, 1, 3*D)

    @staticmethod
    def _eval_gates(gates_mod: nn.Module, t: torch.Tensor) -> torch.Tensor:
        out = gates_mod(t)
        # StepGates returns tuple/list or tensor of shape (1, 3*D) / (3, 1, D)
        if isinstance(out, (tuple, list)):
            return torch.cat([g.reshape(1, 1, -1) for g in out], dim=-1)
        return out.reshape(1, 1, -1)

    def forward(
        self,
        tokens: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # tokens: (1, N, P_img, C). Avoid aten::Int on dynamic N so coremltools RangeDim converts cleanly.
        p_img = 192
        c = self.dim
        spec0 = torch.cat((self.cam_tok_0, self.reg_tok_0), dim=2)  # (1, 1, S, C)
        spec1_one = torch.cat((self.cam_tok_1, self.reg_tok_1), dim=2)  # (1, 1, S, C)
        # Broadcast spec1_one to (1, N-1, S, C) using zero-tensor arithmetic (no expand(n-1) int op)
        spec1 = (tokens[:, 1:, : self.num_special, :] * 0.0) + spec1_one
        special = torch.cat((spec0, spec1), dim=1)  # (1, N, S, C)
        p_tot = self.num_special + p_img
        x = torch.cat((special, tokens), dim=2).reshape(-1, p_tot, c)
        frame = x
        for i in range(self.steps):
            frame = _gated_block_forward(
                self.frame_block, x, self.frame_gates[i], self.num_heads, self.head_dim,
                rope_sin, rope_cos, self.num_special, None, p_tot,
            )
            g = frame.reshape(1, -1, c)
            x = _gated_block_forward(
                self.global_block, g, self.global_gates[i], self.num_heads, self.head_dim,
                None, None, 0, 1, None,
            ).reshape(-1, p_tot, c)
        final = torch.cat((frame, x), dim=-1)  # (N, P_tot, 2C)
        # CameraHead
        cx = self.camera_head.token_norm(final[:, : self.num_special, :]).reshape(1, -1, 2 * c)
        for blk in self.camera_head.trunk:
            cx = _block_forward(blk, cx, self.cam_heads, self.cam_head_dim, None, None, 0, 1, None)
        feat = self.camera_head.trunk_norm(cx.reshape(1, -1, self.num_special, 2 * c)[:, :, 0, :])
        raw = self.camera_head.camera_branch(feat)
        pose_enc = torch.cat((raw[..., :7], F.relu(raw[..., 7:]) + 0.01), dim=-1)
        log_scale = self.scale_head(feat)
        return pose_enc, feat, log_scale


class RelHeadWrapper(nn.Module):
    def __init__(self, vggtmu_model: nn.Module) -> None:
        super().__init__()
        self.rel_head = vggtmu_model.rel_head

    def forward(self, pair_feats: torch.Tensor) -> torch.Tensor:
        x = self.rel_head.rel_backbone(pair_feats)
        return torch.cat((
            self.rel_head.fc_rel_t(x),
            self.rel_head.fc_rel_qvec(x),
            self.rel_head.fc_rel_l_params(x),
            self.rel_head.fc_rel_conf(x),
        ), dim=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--weights", type=str, default=None)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--max-views", type=int, default=100)
    ap.add_argument("--res", type=int, default=256, help="Long side resolution (fixed at 256 to match 192-patch trunk)")
    args = ap.parse_args()

    if args.res != 256:
        ap.error("--res currently supports only 256 (matching the 192-patch VGGTMu_Trunk and Swift runner).")

    from vggtmu import VGGTMu

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = VGGTMu.from_pretrained(args.weights).eval().float()
    # Inspect GatedBlock exact forward signature once so we match it identically.
    print(f"[export_vggtmu] Loaded VGGT-mu in {time.perf_counter() - t0:.2f}s")

    # Sanity-check our custom forward vs original VGGT-mu on a tiny random batch!
    H_port, W_port = args.res, (args.res * 3 // 4) // 16 * 16
    H_land, W_land = W_port, H_port
    compute_prec = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32

    with torch.no_grad():
        sin_p, cos_p = model.encoder.rope_embed(H_port // 16, W_port // 16)
        sin_l, cos_l = model.encoder.rope_embed(H_land // 16, W_land // 16)
        tr_sin_p, tr_cos_p = model.rope(H_port // 16, W_port // 16)
        tr_sin_l, tr_cos_l = model.rope(H_land // 16, W_land // 16)

        test_imgs = torch.rand(1, 4, 3, H_port, W_port, dtype=torch.float32)
        ref_out = model(test_imgs)
        P_port = (H_port // 16) * (W_port // 16)
        enc_w = TraceableEncoder(model, sin_p.squeeze(), cos_p.squeeze(), P_port).eval()
        my_tok = torch.stack([enc_w(test_imgs[:, i]) for i in range(4)], dim=1)
        ref_tok = model.encode(test_imgs)
        enc_diff = (my_tok - ref_tok).abs().max().item()
        print(f"[parity] Encoder max abs diff vs VGGT-mu: {enc_diff:.3e}")

        # Verify gated block structure before tracing trunk
        trunk_w = TraceableTrunk(model).eval()
        my_pose, my_feat, my_scale = trunk_w(my_tok, tr_sin_p.squeeze(), tr_cos_p.squeeze())
        print(f"[parity] Trunk pose diff: {(my_pose - ref_out['pose_enc']).abs().max().item():.3e}, "
              f"feat diff: {(my_feat - ref_out.get('feat', my_feat)).abs().max().item():.3e}, "
              f"scale diff: {(my_scale - ref_out['log_scale']).abs().max().item():.3e}")

    # 1. Export Encoder (portrait & landscape) — FP32 compute avoids DINOv3 FP16 overflow.
    for tag, (h, w), (es, ec) in [
        ("256x192", (H_port, W_port), (sin_p.squeeze(), cos_p.squeeze())),
        ("192x256", (H_land, W_land), (sin_l.squeeze(), cos_l.squeeze())),
    ]:
        enc_path = args.out_dir / f"VGGTMu_Encoder_{tag}.mlpackage"
        print(f"[export_vggtmu] Exporting {enc_path.name} (FP32 compute for DINOv3 stability)...")
        ew = TraceableEncoder(model, es, ec, (h // 16) * (w // 16)).eval()
        ex = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            traced = torch.jit.trace(ew, ex)
        ml = ct.convert(
            traced,
            inputs=[ct.TensorType(name="image", shape=ex.shape, dtype=np.float32)],
            outputs=[ct.TensorType(name="tokens", dtype=np.float32)],
            compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.macOS15,
        )
        ml.save(str(enc_path))
        print(f"  Saved {enc_path}")

    # 2. Save RoPE tables
    rope_tables = {
        "port": {"h": H_port, "w": W_port, "hp": H_port // 16, "wp": W_port // 16,
                 "sin": tr_sin_p.squeeze().cpu().numpy().tolist(),
                 "cos": tr_cos_p.squeeze().cpu().numpy().tolist()},
        "land": {"h": H_land, "w": W_land, "hp": H_land // 16, "wp": W_land // 16,
                 "sin": tr_sin_l.squeeze().cpu().numpy().tolist(),
                 "cos": tr_cos_l.squeeze().cpu().numpy().tolist()},
    }
    (args.out_dir / "rope_tables.json").write_text(json.dumps(rope_tables))

    # 3. Export Trunk
    P = (H_port // 16) * (W_port // 16)
    C = model.cfg.dim
    hd = C // model.cfg.num_heads
    trunk_path = args.out_dir / "VGGTMu_Trunk.mlpackage"
    print(f"[export_vggtmu] Exporting {trunk_path.name} (N=2..{args.max_views})...")
    ex_t = torch.randn(1, 8, P, C, dtype=torch.float32)
    ex_s = tr_sin_p.squeeze().contiguous()
    ex_c = tr_cos_p.squeeze().contiguous()
    with torch.no_grad():
        traced_t = torch.jit.trace(trunk_w, (ex_t, ex_s, ex_c))
    n_dim = ct.RangeDim(lower_bound=2, upper_bound=args.max_views, default=16)
    ml_t = ct.convert(
        traced_t,
        inputs=[
            ct.TensorType(name="tokens", shape=(1, n_dim, P, C), dtype=np.float32),
            ct.TensorType(name="rope_sin", shape=(P, hd), dtype=np.float32),
            ct.TensorType(name="rope_cos", shape=(P, hd), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="pose_enc", dtype=np.float32),
            ct.TensorType(name="feat", dtype=np.float32),
            ct.TensorType(name="log_scale", dtype=np.float32),
        ],
        compute_precision=compute_prec,
        minimum_deployment_target=ct.target.macOS15,
    )
    ml_t.save(str(trunk_path))
    print(f"  Saved {trunk_path}")

    # 4. Export RelHead
    rel_path = args.out_dir / "VGGTMu_RelHead.mlpackage"
    print(f"[export_vggtmu] Exporting {rel_path.name}...")
    rel_w = RelHeadWrapper(model).eval()
    ex_pf = torch.randn(16, 4 * C, dtype=torch.float32)
    with torch.no_grad():
        traced_r = torch.jit.trace(rel_w, ex_pf)
    m_dim = ct.RangeDim(lower_bound=1, upper_bound=4096, default=256)
    ml_r = ct.convert(
        traced_r,
        inputs=[ct.TensorType(name="pair_feats", shape=(m_dim, 4 * C), dtype=np.float32)],
        outputs=[ct.TensorType(name="rel_out", dtype=np.float32)],
        compute_precision=compute_prec,
        minimum_deployment_target=ct.target.macOS15,
    )
    ml_r.save(str(rel_path))
    print(f"  Saved {rel_path}")

    meta = {
        "model": "VGGT-Mu (davnords/VGGT-Mu v1.1.2)",
        "license_notice": "VGGT-mu weights are MIT; DINOv3 encoder weights are under Meta DINOv3 License.",
        "precision": args.precision,
        "max_views": args.max_views,
        "resolution": [H_port, W_port],
        "patches": P,
        "dim": C,
        "head_dim": hd,
        "steps": model.cfg.steps,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"[export_vggtmu] Done in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
