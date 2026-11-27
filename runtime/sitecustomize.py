"""Runtime optimizations for Nemotron-Labs-Image-30B-A3B on AGX Thor (sm_110a)."""

from __future__ import annotations

import os


def _install_fp8_lm_head_patch() -> None:
    if os.environ.get("NEMOTRON_FP8_LM_HEAD", "0") != "1":
        return
    try:
        import torch
        import vllm.model_executor.layers.logits_processor as lp
    except Exception:
        return

    if getattr(lp.LogitsProcessor, "_nemotron_fp8_patched", False):
        return

    def _run_fp8_lm_head(lm_head, hidden_states, embedding_bias, fallback_fn):
        if not hidden_states.is_cuda:
            return fallback_fn()

        use_marlin = torch.cuda.get_device_capability(hidden_states.device)[0] < 9
        if use_marlin:
            if not hasattr(lm_head, "_marlin_fp8_mod"):
                if torch.cuda.is_current_stream_capturing():
                    return fallback_fn()
                from vllm.model_executor.layers.quantization.utils import marlin_utils_fp8

                w = lm_head.weight.data
                n_part, k_in = w.shape
                w_scale = (w.abs().max().to(torch.float32) / 448.0).clamp(min=1e-12)
                w_fp8 = (w / w_scale.to(w.dtype)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t().contiguous()
                lm_head.weight.data = torch.empty(0, dtype=w.dtype, device=w.device)
                del w
                torch.cuda.empty_cache()
                mod = torch.nn.Module()
                mod.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
                mod.weight_scale = torch.nn.Parameter(w_scale.reshape(1), requires_grad=False)
                mod.orig_dtype = torch.bfloat16
                mod.output_size_per_partition = n_part
                mod.input_size_per_partition = k_in
                mod.weight_block_size = None
                marlin_utils_fp8.prepare_fp8_layer_for_marlin(mod)
                torch.cuda.empty_cache()
                lm_head._marlin_fp8_mod = mod
                lm_head._marlin_fp8_fn = marlin_utils_fp8.apply_fp8_marlin_linear

            flat = hidden_states.reshape(-1, hidden_states.shape[-1]).to(torch.bfloat16)
            mod = lm_head._marlin_fp8_mod
            logits = lm_head._marlin_fp8_fn(
                input=flat,
                weight=mod.weight,
                weight_scale=mod.weight_scale,
                workspace=mod.workspace,
                size_n=mod.output_size_per_partition,
                size_k=mod.input_size_per_partition,
                bias=embedding_bias.to(torch.bfloat16) if embedding_bias is not None else None,
            )
            return logits.reshape(*hidden_states.shape[:-1], -1)

        if not hasattr(lm_head, "_fp8_w_t"):
            if torch.cuda.is_current_stream_capturing():
                return fallback_fn()
            w = lm_head.weight.data
            w_scale = (w.abs().max().to(torch.float32) / 448.0).clamp(min=1e-12)
            w_fp8 = (w.to(torch.float32) / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            lm_head._fp8_w_t = w_fp8.t()
            lm_head._fp8_w_scale = w_scale.reshape(1)
            lm_head.weight.data = torch.empty(0, dtype=w.dtype, device=w.device)

        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        x_scale = (flat.abs().max().to(torch.float32) / 448.0).clamp(min=1e-12).reshape(1)
        x_fp8 = (flat.to(torch.float32) / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        logits = torch._scaled_mm(
            x_fp8,
            lm_head._fp8_w_t,
            scale_a=x_scale,
            scale_b=lm_head._fp8_w_scale,
            out_dtype=torch.bfloat16,
            bias=embedding_bias.to(torch.bfloat16) if embedding_bias is not None else None,
        )
        return logits.reshape(*hidden_states.shape[:-1], -1)

    if hasattr(lp.LogitsProcessor, "_apply_head"):
        orig_apply_head = lp.LogitsProcessor._apply_head

        def _fp8_apply_head(self, lm_head, hidden_states, embedding_bias):
            return _run_fp8_lm_head(
                lm_head,
                hidden_states,
                embedding_bias,
                lambda: orig_apply_head(self, lm_head, hidden_states, embedding_bias),
            )

        lp.LogitsProcessor._apply_head = _fp8_apply_head
    elif hasattr(lp.LogitsProcessor, "_get_logits"):
        def _fp8_get_logits(self, hidden_states, lm_head, embedding_bias):
            logits = _run_fp8_lm_head(
                lm_head,
                hidden_states,
                embedding_bias,
                lambda: lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias),
            )
            logits = self._gather_logits(logits)
            if logits is not None:
                logits = logits[..., : self.org_vocab_size]
            return logits

        lp.LogitsProcessor._get_logits = _fp8_get_logits

    lp.LogitsProcessor._nemotron_fp8_patched = True


def _install_fast_moe_gemv_patch() -> None:
    if os.environ.get("NEMOTRON_FAST_MOE_GEMV", "0") != "1":
        return
    try:
        import torch
        import triton
        import triton.language as tl
        import vllm.model_executor.layers.quantization.fp8 as fp8_mod
    except Exception:
        return

    if getattr(fp8_mod.Fp8MoEMethod.apply, "_nemotron_gemv_patched", False):
        return

    @triton.jit
    def _moe_gemv_w8a16_kernel(
        x_ptr, w_ptr, w_scale_ptr, topk_ids_ptr, topk_weights_ptr, out_ptr,
        N, K,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        APPLY_RELU2: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr,
        BROADCAST_X: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)
        expert_id = tl.load(topk_ids_ptr + pid_e).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_base = w_ptr + expert_id * stride_we
        x_base = x_ptr if BROADCAST_X else (x_ptr + pid_e * stride_xm)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x_val = tl.load(x_base + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            w_val = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_val * x_val[None, :], axis=1)
        scale = tl.load(w_scale_ptr + expert_id * stride_se + offs_n * stride_sn, mask=mask_n, other=1.0).to(tl.float32)
        acc = acc * scale
        if APPLY_RELU2:
            acc = tl.maximum(acc, 0.0)
            acc = acc * acc
        if MUL_ROUTED_WEIGHT:
            rw = tl.load(topk_weights_ptr + pid_e).to(tl.float32)
            acc = acc * rw
        tl.store(out_ptr + pid_e * N + offs_n, acc.to(tl.bfloat16), mask=mask_n)

    orig_apply = fp8_mod.Fp8MoEMethod.apply

    def _fast_fp8_moe_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        if (
            x.size(0) == 1
            and x.is_cuda
            and not getattr(self, "block_quant", False)
            and "relu2_no_mul" in str(layer.activation).lower()
            and not layer.apply_router_weight_on_input
            and layer.expert_map is None
            and getattr(layer, "w13_weight_scale", None) is not None
            and getattr(layer, "w2_weight_scale", None) is not None
        ):
            w1 = layer.w13_weight
            w2 = layer.w2_weight
            E, N, K = w1.shape
            _, K_out, N_in = w2.shape
            topk = topk_ids.size(1)
            ws1 = layer.w13_weight_scale.reshape(E, N)
            ws2 = layer.w2_weight_scale.reshape(E, K_out)
            tids = topk_ids.reshape(topk)
            tw = topk_weights.reshape(topk)

            inter = torch.empty((topk, N), dtype=torch.bfloat16, device=x.device)
            _moe_gemv_w8a16_kernel[(triton.cdiv(N, 16), topk)](
                x, w1, ws1, tids, tw, inter,
                N, K,
                x.stride(0), x.stride(1),
                w1.stride(0), w1.stride(1), w1.stride(2),
                ws1.stride(0), ws1.stride(1),
                BLOCK_N=16, BLOCK_K=128,
                APPLY_RELU2=True, MUL_ROUTED_WEIGHT=False, BROADCAST_X=True,
                num_warps=4,
            )

            out_experts = torch.empty((topk, K_out), dtype=torch.bfloat16, device=x.device)
            _moe_gemv_w8a16_kernel[(triton.cdiv(K_out, 16), topk)](
                inter, w2, ws2, tids, tw, out_experts,
                K_out, N_in,
                inter.stride(0), inter.stride(1),
                w2.stride(0), w2.stride(1), w2.stride(2),
                ws2.stride(0), ws2.stride(1),
                BLOCK_N=16, BLOCK_K=128,
                APPLY_RELU2=False, MUL_ROUTED_WEIGHT=True, BROADCAST_X=False,
                num_warps=4,
            )
            out = out_experts.sum(dim=0, keepdim=True)
            if shared_experts is not None:
                out = out + shared_experts(shared_experts_input)
            return out

        return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    _fast_fp8_moe_apply._nemotron_gemv_patched = True
    fp8_mod.Fp8MoEMethod.apply = _fast_fp8_moe_apply


def _install_fp8_nongated_moe_patch() -> None:
    """Fix vLLM 0.20.0 Fp8OnlineMoEMethod & OnlineMoEMethodBase.create_weights for non-gated MoE (relu2)."""
    try:
        import torch
        from vllm.model_executor.utils import set_weight_attrs
    except Exception:
        return

    def _patch_online_cls(cls, init_fn):
        if cls is None or getattr(cls.create_weights, "_nemotron_nongated_patched", False):
            return
        orig_create_weights = cls.create_weights

        def _patched_create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            if getattr(self.moe, "is_act_and_mul", True):
                return orig_create_weights(
                    self,
                    layer,
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    params_dtype,
                    **extra_weight_attrs,
                )

            layer.num_experts = num_experts
            layer.orig_dtype = params_dtype
            layer.weight_block_size = None

            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    intermediate_size_per_partition,
                    hidden_size,
                    device="meta",
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            set_weight_attrs(w13_weight, extra_weight_attrs)

            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    device="meta",
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            set_weight_attrs(w2_weight, extra_weight_attrs)

            layer.w13_input_scale = None
            layer.w2_input_scale = None
            init_fn(layer)

        _patched_create_weights._nemotron_nongated_patched = True
        cls.create_weights = _patched_create_weights

    try:
        import vllm.model_executor.layers.quantization.fp8 as fp8_mod
        _patch_online_cls(getattr(fp8_mod, "Fp8OnlineMoEMethod", None), fp8_mod.initialize_online_processing)
    except Exception:
        pass

    try:
        from vllm.model_executor.layers.quantization.online import int8 as int8_mod
        _patch_online_cls(getattr(int8_mod, "OnlineMoEMethodBase", None), int8_mod.initialize_online_processing)
        _patch_online_cls(getattr(int8_mod, "Int8OnlineMoEMethod", None), int8_mod.initialize_online_processing)
    except Exception:
        pass


_install_fp8_lm_head_patch()
_install_fast_moe_gemv_patch()
_install_fp8_nongated_moe_patch()
