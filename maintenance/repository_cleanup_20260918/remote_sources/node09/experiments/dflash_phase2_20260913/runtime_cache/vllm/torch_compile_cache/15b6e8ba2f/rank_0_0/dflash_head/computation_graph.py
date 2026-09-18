from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_embed_tokens_parameters_weight_: "bf16[151936, 4096]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]", s80: "Sym(s72)", L_positions_: "i64[s72]", SYNTHETIC_LOCAL_tmp_0_ : vllm_utils_torch_utils_LayerName, L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", L_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", SYNTHETIC_LOCAL_tmp_2_ : vllm_utils_torch_utils_LayerName, L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", L_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", SYNTHETIC_LOCAL_tmp_4_ : vllm_utils_torch_utils_LayerName, L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", L_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", SYNTHETIC_LOCAL_tmp_6_ : vllm_utils_torch_utils_LayerName, L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", L_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", L_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", SYNTHETIC_LOCAL_tmp_8_ : vllm_utils_torch_utils_LayerName, L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", L_self_modules_norm_parameters_weight_: "bf16[4096]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        synthetic_local_tmp_0_ = SYNTHETIC_LOCAL_tmp_0_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_
        synthetic_local_tmp_2_ = SYNTHETIC_LOCAL_tmp_2_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_
        synthetic_local_tmp_4_ = SYNTHETIC_LOCAL_tmp_4_
        l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_
        synthetic_local_tmp_6_ = SYNTHETIC_LOCAL_tmp_6_
        l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_
        synthetic_local_tmp_8_ = SYNTHETIC_LOCAL_tmp_8_
        l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_embed_tokens_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, synthetic_local_tmp_0_, getitem_2, getitem_3);  getitem = getitem_1 = synthetic_local_tmp_0_ = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, getitem_4, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = getitem_4 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, synthetic_local_tmp_2_, getitem_7, getitem_8);  getitem_5 = getitem_6 = synthetic_local_tmp_2_ = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, getitem_9, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_8 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = getitem_9 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_ = None
        getitem_10 = submod_4[0]
        getitem_11 = submod_4[1]
        getitem_12 = submod_4[2]
        getitem_13 = submod_4[3]
        getitem_14 = submod_4[4];  submod_4 = None
        submod_5 = self.submod_5(getitem_10, s72, getitem_11, synthetic_local_tmp_4_, getitem_12, getitem_13);  getitem_10 = getitem_11 = synthetic_local_tmp_4_ = getitem_12 = submod_5 = None
        submod_6 = self.submod_6(getitem_13, s72, l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_, getitem_14, l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_13 = l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = getitem_14 = l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_ = None
        getitem_15 = submod_6[0]
        getitem_16 = submod_6[1]
        getitem_17 = submod_6[2]
        getitem_18 = submod_6[3]
        getitem_19 = submod_6[4];  submod_6 = None
        submod_7 = self.submod_7(getitem_15, s72, getitem_16, synthetic_local_tmp_6_, getitem_17, getitem_18);  getitem_15 = getitem_16 = synthetic_local_tmp_6_ = getitem_17 = submod_7 = None
        submod_8 = self.submod_8(getitem_18, s72, l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_, getitem_19, l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_18 = l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = getitem_19 = l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_ = l_positions_ = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = None
        getitem_20 = submod_8[0]
        getitem_21 = submod_8[1]
        getitem_22 = submod_8[2]
        getitem_23 = submod_8[3]
        getitem_24 = submod_8[4];  submod_8 = None
        submod_9 = self.submod_9(getitem_20, s72, getitem_21, synthetic_local_tmp_8_, getitem_22, getitem_23);  getitem_20 = getitem_21 = synthetic_local_tmp_8_ = getitem_22 = submod_9 = None
        submod_10 = self.submod_10(getitem_23, s72, l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_, getitem_24, l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_norm_parameters_weight_);  getitem_23 = s72 = l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = getitem_24 = l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_norm_parameters_weight_ = None
        getitem_25 = submod_10[0];  submod_10 = None
        return (getitem_25,)

    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_embed_tokens_parameters_weight_: "bf16[151936, 4096]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[4096]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:501 in forward, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = l_input_ids_.long();  l_input_ids_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:78 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s72, 4096]" = torch.nn.functional.embedding(long, l_self_modules_embed_tokens_parameters_weight_);  long = l_self_modules_embed_tokens_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s72, 4096]" = torch.ops.vllm_ir.rms_norm.default(embedding, _get_data_attr, 1e-06, None);  _get_data_attr = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 6144]" = torch._C._nn.linear(rms_norm_default, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  rms_norm_default = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([4096, 1024, 1024], dim = -1);  linear = None
            getitem: "bf16[s72, 4096]" = split[0]

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_1: "bf16[s72, 1024]" = split[1]

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_1, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_2: "bf16[s72, 1024]" = split[2];  split = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:278 in forward, code: q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            view: "bf16[s72, 32, 128]" = getitem.view(s72, 32, 128);  getitem = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_1: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_);  l_self_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s72, 32, 128]" = torch.ops.vllm_ir.rms_norm.default(view, _get_data_attr_1, 1e-06, None);  view = _get_data_attr_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:279 in forward, code: ).view(q_shape)
            view_1: "bf16[s72, 4096]" = rms_norm_default_1.view(sym_size_int, 4096);  rms_norm_default_1 = sym_size_int = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s72)" = torch.ops.aten.sym_size.int(view_1, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:281 in forward, code: k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            view_2: "bf16[s72, 8, 128]" = getitem_1.view(s72, 8, 128);  getitem_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_2: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_);  l_self_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_2: "bf16[s72, 8, 128]" = torch.ops.vllm_ir.rms_norm.default(view_2, _get_data_attr_2, 1e-06, None);  view_2 = _get_data_attr_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:282 in forward, code: ).view(k_shape)
            view_3: "bf16[s72, 1024]" = rms_norm_default_2.view(sym_size_int_1, 1024);  rms_norm_default_2 = sym_size_int_1 = None

            # No stacktrace found for following nodes
            sym_size_int_3: "Sym(s72)" = torch.ops.aten.sym_size.int(view_3, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:173 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 128]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:174 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 64]" = chunk[0]
            getitem_4: "bf16[s72, 64]" = chunk[1];  chunk = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:177 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_4: "bf16[s72, 32, 128]" = view_1.view(s72, -1, 128);  view_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:178 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 32, 128]" = view_4[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 32, 0]" = view_4[(Ellipsis, slice(128, None, None))];  view_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s72, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s72, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "bf16[s72, 32, 64]" = chunk_1[0]
            getitem_8: "bf16[s72, 32, 64]" = chunk_1[1];  chunk_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul: "bf16[s72, 32, 64]" = getitem_7 * to
            mul_1: "bf16[s72, 32, 64]" = getitem_8 * to_1
            sub: "bf16[s72, 32, 64]" = mul - mul_1;  mul = mul_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_2: "bf16[s72, 32, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_3: "bf16[s72, 32, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add: "bf16[s72, 32, 64]" = mul_2 + mul_3;  mul_2 = mul_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 32, 128]" = torch.cat((sub, add), dim = -1);  sub = add = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:186 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 32, 128]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape: "bf16[s72, 4096]" = cat_1.reshape(sym_size_int_2, 4096);  cat_1 = sym_size_int_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:191 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_5: "bf16[s72, 8, 128]" = view_3.view(s72, -1, 128);  view_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:192 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 8, 128]" = view_5[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:193 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 8, 0]" = view_5[(Ellipsis, slice(128, None, None))];  view_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s72, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s72, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "bf16[s72, 8, 64]" = chunk_2[0]
            getitem_12: "bf16[s72, 8, 64]" = chunk_2[1];  chunk_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s72, 8, 64]" = getitem_11 * to_2
            mul_5: "bf16[s72, 8, 64]" = getitem_12 * to_3
            sub_1: "bf16[s72, 8, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s72, 8, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_7: "bf16[s72, 8, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_1: "bf16[s72, 8, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 8, 128]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:200 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 8, 128]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_1: "bf16[s72, 1024]" = cat_3.reshape(sym_size_int_3, 1024);  cat_3 = sym_size_int_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:519 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s72, 4096]);  s72 = None
            empty: "bf16[s72, 4096]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:524 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_6: "bf16[s72, 32, 128]" = reshape.view(-1, 32, 128);  reshape = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:525 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_7: "bf16[s72, 32, 128]" = empty.view(-1, 32, 128);  empty = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:527 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_8: "bf16[s72, 8, 128]" = reshape_1.view(-1, 8, 128);  reshape_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_9: "bf16[s72, 8, 128]" = getitem_2.view(-1, 8, 128);  getitem_2 = None
            return (view_8, view_9, view_6, view_7, embedding)

    class submod_1(torch.nn.Module):
        def forward(self, key_2: "bf16[s72, 8, 128]", s72: "Sym(s72)", value: "bf16[s72, 8, 128]", synthetic_local_tmp_0_ : vllm_utils_torch_utils_LayerName, query_2: "bf16[s72, 32, 128]", output_3: "bf16[s72, 32, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:559 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key_2, value, synthetic_local_tmp_0_)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:562 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, synthetic_local_tmp_0_, kv_cache_dummy_dep = unified_kv_cache_update);  query_2 = key_2 = value = output_3 = synthetic_local_tmp_0_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s72, 32, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", output_parallel: "bf16[s72, 4096]", l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[4096]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:570 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 4096]" = output_3.view(-1, 4096);  output_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 4096]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.default(linear, output_parallel, _get_data_attr, 1e-06, None);  linear = output_parallel = _get_data_attr = None
            getitem: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[0]
            getitem_1: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_1: "bf16[s72, 24576]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py:137 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(None, 12288, None))]
            silu: "bf16[s72, 12288]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(12288, None, None))];  linear_1 = None
            mul: "bf16[s72, 12288]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_2: "bf16[s72, 4096]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr_1: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
            getitem_4: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[0]
            getitem_5: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_3: "bf16[s72, 6144]" = torch._C._nn.linear(getitem_4, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  getitem_4 = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([4096, 1024, 1024], dim = -1);  linear_3 = None
            getitem_6: "bf16[s72, 4096]" = split[0]

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_6, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_7: "bf16[s72, 1024]" = split[1]

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_7, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_8: "bf16[s72, 1024]" = split[2];  split = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:278 in forward, code: q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            view_1: "bf16[s72, 32, 128]" = getitem_6.view(s72, 32, 128);  getitem_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_2: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_);  l_self_modules_layers_modules_1_modules_self_attn_modules_q_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s72, 32, 128]" = torch.ops.vllm_ir.rms_norm.default(view_1, _get_data_attr_2, 1e-06, None);  view_1 = _get_data_attr_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:279 in forward, code: ).view(q_shape)
            view_2: "bf16[s72, 4096]" = rms_norm_default.view(sym_size_int, 4096);  rms_norm_default = sym_size_int = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s72)" = torch.ops.aten.sym_size.int(view_2, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:281 in forward, code: k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            view_3: "bf16[s72, 8, 128]" = getitem_7.view(s72, 8, 128);  getitem_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_3: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_);  l_self_modules_layers_modules_1_modules_self_attn_modules_k_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s72, 8, 128]" = torch.ops.vllm_ir.rms_norm.default(view_3, _get_data_attr_3, 1e-06, None);  view_3 = _get_data_attr_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:282 in forward, code: ).view(k_shape)
            view_4: "bf16[s72, 1024]" = rms_norm_default_1.view(sym_size_int_1, 1024);  rms_norm_default_1 = sym_size_int_1 = None

            # No stacktrace found for following nodes
            sym_size_int_3: "Sym(s72)" = torch.ops.aten.sym_size.int(view_4, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:173 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 128]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:174 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_9: "bf16[s72, 64]" = chunk[0]
            getitem_10: "bf16[s72, 64]" = chunk[1];  chunk = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:177 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_5: "bf16[s72, 32, 128]" = view_2.view(s72, -1, 128);  view_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:178 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_11: "bf16[s72, 32, 128]" = view_5[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_12: "bf16[s72, 32, 0]" = view_5[(Ellipsis, slice(128, None, None))];  view_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2)
            to: "bf16[s72, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2)
            to_1: "bf16[s72, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 32, 64]" = chunk_1[0]
            getitem_14: "bf16[s72, 32, 64]" = chunk_1[1];  chunk_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_1: "bf16[s72, 32, 64]" = getitem_13 * to
            mul_2: "bf16[s72, 32, 64]" = getitem_14 * to_1
            sub: "bf16[s72, 32, 64]" = mul_1 - mul_2;  mul_1 = mul_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_3: "bf16[s72, 32, 64]" = getitem_14 * to;  getitem_14 = to = None
            mul_4: "bf16[s72, 32, 64]" = getitem_13 * to_1;  getitem_13 = to_1 = None
            add: "bf16[s72, 32, 64]" = mul_3 + mul_4;  mul_3 = mul_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 32, 128]" = torch.cat((sub, add), dim = -1);  sub = add = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:186 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 32, 128]" = torch.cat((cat, getitem_12), dim = -1);  cat = getitem_12 = None
            reshape: "bf16[s72, 4096]" = cat_1.reshape(sym_size_int_2, 4096);  cat_1 = sym_size_int_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:191 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_6: "bf16[s72, 8, 128]" = view_4.view(s72, -1, 128);  view_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:192 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_15: "bf16[s72, 8, 128]" = view_6[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:193 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_16: "bf16[s72, 8, 0]" = view_6[(Ellipsis, slice(128, None, None))];  view_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2);  getitem_9 = None
            to_2: "bf16[s72, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2);  getitem_10 = None
            to_3: "bf16[s72, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_15, 2, dim = -1);  getitem_15 = None
            getitem_17: "bf16[s72, 8, 64]" = chunk_2[0]
            getitem_18: "bf16[s72, 8, 64]" = chunk_2[1];  chunk_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 8, 64]" = getitem_17 * to_2
            mul_6: "bf16[s72, 8, 64]" = getitem_18 * to_3
            sub_1: "bf16[s72, 8, 64]" = mul_5 - mul_6;  mul_5 = mul_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 8, 64]" = getitem_18 * to_2;  getitem_18 = to_2 = None
            mul_8: "bf16[s72, 8, 64]" = getitem_17 * to_3;  getitem_17 = to_3 = None
            add_1: "bf16[s72, 8, 64]" = mul_7 + mul_8;  mul_7 = mul_8 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 8, 128]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:200 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 8, 128]" = torch.cat((cat_2, getitem_16), dim = -1);  cat_2 = getitem_16 = None
            reshape_1: "bf16[s72, 1024]" = cat_3.reshape(sym_size_int_3, 1024);  cat_3 = sym_size_int_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:519 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s72, 4096]);  s72 = None
            empty: "bf16[s72, 4096]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:524 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_7: "bf16[s72, 32, 128]" = reshape.view(-1, 32, 128);  reshape = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:525 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_8: "bf16[s72, 32, 128]" = empty.view(-1, 32, 128);  empty = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:527 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_9: "bf16[s72, 8, 128]" = reshape_1.view(-1, 8, 128);  reshape_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_10: "bf16[s72, 8, 128]" = getitem_8.view(-1, 8, 128);  getitem_8 = None
            return (view_9, view_10, view_7, view_8, getitem_5)

    class submod_3(torch.nn.Module):
        def forward(self, key_5: "bf16[s72, 8, 128]", s72: "Sym(s72)", value_1: "bf16[s72, 8, 128]", synthetic_local_tmp_2_ : vllm_utils_torch_utils_LayerName, query_5: "bf16[s72, 32, 128]", output_7: "bf16[s72, 32, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:559 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key_5, value_1, synthetic_local_tmp_2_)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:562 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, synthetic_local_tmp_2_, kv_cache_dummy_dep = unified_kv_cache_update);  query_5 = key_5 = value_1 = output_7 = synthetic_local_tmp_2_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s72, 32, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", residual_1: "bf16[s72, 4096]", l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "bf16[4096]", l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:570 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 4096]" = output_7.view(-1, 4096);  output_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 4096]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_1, _get_data_attr, 1e-06, None);  linear = residual_1 = _get_data_attr = None
            getitem: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[0]
            getitem_1: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_1: "bf16[s72, 24576]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py:137 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(None, 12288, None))]
            silu: "bf16[s72, 12288]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(12288, None, None))];  linear_1 = None
            mul: "bf16[s72, 12288]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_2: "bf16[s72, 4096]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr_1: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
            getitem_4: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[0]
            getitem_5: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_3: "bf16[s72, 6144]" = torch._C._nn.linear(getitem_4, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  getitem_4 = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([4096, 1024, 1024], dim = -1);  linear_3 = None
            getitem_6: "bf16[s72, 4096]" = split[0]

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_6, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_7: "bf16[s72, 1024]" = split[1]

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_7, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_8: "bf16[s72, 1024]" = split[2];  split = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:278 in forward, code: q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            view_1: "bf16[s72, 32, 128]" = getitem_6.view(s72, 32, 128);  getitem_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_2: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_);  l_self_modules_layers_modules_2_modules_self_attn_modules_q_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s72, 32, 128]" = torch.ops.vllm_ir.rms_norm.default(view_1, _get_data_attr_2, 1e-06, None);  view_1 = _get_data_attr_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:279 in forward, code: ).view(q_shape)
            view_2: "bf16[s72, 4096]" = rms_norm_default.view(sym_size_int, 4096);  rms_norm_default = sym_size_int = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s72)" = torch.ops.aten.sym_size.int(view_2, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:281 in forward, code: k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            view_3: "bf16[s72, 8, 128]" = getitem_7.view(s72, 8, 128);  getitem_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_3: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_);  l_self_modules_layers_modules_2_modules_self_attn_modules_k_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s72, 8, 128]" = torch.ops.vllm_ir.rms_norm.default(view_3, _get_data_attr_3, 1e-06, None);  view_3 = _get_data_attr_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:282 in forward, code: ).view(k_shape)
            view_4: "bf16[s72, 1024]" = rms_norm_default_1.view(sym_size_int_1, 1024);  rms_norm_default_1 = sym_size_int_1 = None

            # No stacktrace found for following nodes
            sym_size_int_3: "Sym(s72)" = torch.ops.aten.sym_size.int(view_4, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:173 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 128]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:174 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_9: "bf16[s72, 64]" = chunk[0]
            getitem_10: "bf16[s72, 64]" = chunk[1];  chunk = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:177 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_5: "bf16[s72, 32, 128]" = view_2.view(s72, -1, 128);  view_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:178 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_11: "bf16[s72, 32, 128]" = view_5[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_12: "bf16[s72, 32, 0]" = view_5[(Ellipsis, slice(128, None, None))];  view_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2)
            to: "bf16[s72, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2)
            to_1: "bf16[s72, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 32, 64]" = chunk_1[0]
            getitem_14: "bf16[s72, 32, 64]" = chunk_1[1];  chunk_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_1: "bf16[s72, 32, 64]" = getitem_13 * to
            mul_2: "bf16[s72, 32, 64]" = getitem_14 * to_1
            sub: "bf16[s72, 32, 64]" = mul_1 - mul_2;  mul_1 = mul_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_3: "bf16[s72, 32, 64]" = getitem_14 * to;  getitem_14 = to = None
            mul_4: "bf16[s72, 32, 64]" = getitem_13 * to_1;  getitem_13 = to_1 = None
            add: "bf16[s72, 32, 64]" = mul_3 + mul_4;  mul_3 = mul_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 32, 128]" = torch.cat((sub, add), dim = -1);  sub = add = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:186 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 32, 128]" = torch.cat((cat, getitem_12), dim = -1);  cat = getitem_12 = None
            reshape: "bf16[s72, 4096]" = cat_1.reshape(sym_size_int_2, 4096);  cat_1 = sym_size_int_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:191 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_6: "bf16[s72, 8, 128]" = view_4.view(s72, -1, 128);  view_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:192 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_15: "bf16[s72, 8, 128]" = view_6[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:193 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_16: "bf16[s72, 8, 0]" = view_6[(Ellipsis, slice(128, None, None))];  view_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2);  getitem_9 = None
            to_2: "bf16[s72, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2);  getitem_10 = None
            to_3: "bf16[s72, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_15, 2, dim = -1);  getitem_15 = None
            getitem_17: "bf16[s72, 8, 64]" = chunk_2[0]
            getitem_18: "bf16[s72, 8, 64]" = chunk_2[1];  chunk_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 8, 64]" = getitem_17 * to_2
            mul_6: "bf16[s72, 8, 64]" = getitem_18 * to_3
            sub_1: "bf16[s72, 8, 64]" = mul_5 - mul_6;  mul_5 = mul_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 8, 64]" = getitem_18 * to_2;  getitem_18 = to_2 = None
            mul_8: "bf16[s72, 8, 64]" = getitem_17 * to_3;  getitem_17 = to_3 = None
            add_1: "bf16[s72, 8, 64]" = mul_7 + mul_8;  mul_7 = mul_8 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 8, 128]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:200 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 8, 128]" = torch.cat((cat_2, getitem_16), dim = -1);  cat_2 = getitem_16 = None
            reshape_1: "bf16[s72, 1024]" = cat_3.reshape(sym_size_int_3, 1024);  cat_3 = sym_size_int_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:519 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s72, 4096]);  s72 = None
            empty: "bf16[s72, 4096]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:524 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_7: "bf16[s72, 32, 128]" = reshape.view(-1, 32, 128);  reshape = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:525 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_8: "bf16[s72, 32, 128]" = empty.view(-1, 32, 128);  empty = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:527 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_9: "bf16[s72, 8, 128]" = reshape_1.view(-1, 8, 128);  reshape_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_10: "bf16[s72, 8, 128]" = getitem_8.view(-1, 8, 128);  getitem_8 = None
            return (view_9, view_10, view_7, view_8, getitem_5)

    class submod_5(torch.nn.Module):
        def forward(self, key_8: "bf16[s72, 8, 128]", s72: "Sym(s72)", value_2: "bf16[s72, 8, 128]", synthetic_local_tmp_4_ : vllm_utils_torch_utils_LayerName, query_8: "bf16[s72, 32, 128]", output_11: "bf16[s72, 32, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:559 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key_8, value_2, synthetic_local_tmp_4_)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:562 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_8, key_8, value_2, output_11, synthetic_local_tmp_4_, kv_cache_dummy_dep = unified_kv_cache_update);  query_8 = key_8 = value_2 = output_11 = synthetic_local_tmp_4_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_6(torch.nn.Module):
        def forward(self, output_11: "bf16[s72, 32, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", residual_3: "bf16[s72, 4096]", l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "bf16[4096]", l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:570 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 4096]" = output_11.view(-1, 4096);  output_11 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 4096]" = torch._C._nn.linear(view, l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_3, _get_data_attr, 1e-06, None);  linear = residual_3 = _get_data_attr = None
            getitem: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[0]
            getitem_1: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_1: "bf16[s72, 24576]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py:137 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(None, 12288, None))]
            silu: "bf16[s72, 12288]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(12288, None, None))];  linear_1 = None
            mul: "bf16[s72, 12288]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_2: "bf16[s72, 4096]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr_1: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
            getitem_4: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[0]
            getitem_5: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_3: "bf16[s72, 6144]" = torch._C._nn.linear(getitem_4, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  getitem_4 = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([4096, 1024, 1024], dim = -1);  linear_3 = None
            getitem_6: "bf16[s72, 4096]" = split[0]

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_6, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_7: "bf16[s72, 1024]" = split[1]

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_7, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_8: "bf16[s72, 1024]" = split[2];  split = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:278 in forward, code: q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            view_1: "bf16[s72, 32, 128]" = getitem_6.view(s72, 32, 128);  getitem_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_2: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_);  l_self_modules_layers_modules_3_modules_self_attn_modules_q_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s72, 32, 128]" = torch.ops.vllm_ir.rms_norm.default(view_1, _get_data_attr_2, 1e-06, None);  view_1 = _get_data_attr_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:279 in forward, code: ).view(q_shape)
            view_2: "bf16[s72, 4096]" = rms_norm_default.view(sym_size_int, 4096);  rms_norm_default = sym_size_int = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s72)" = torch.ops.aten.sym_size.int(view_2, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:281 in forward, code: k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            view_3: "bf16[s72, 8, 128]" = getitem_7.view(s72, 8, 128);  getitem_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_3: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_);  l_self_modules_layers_modules_3_modules_self_attn_modules_k_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s72, 8, 128]" = torch.ops.vllm_ir.rms_norm.default(view_3, _get_data_attr_3, 1e-06, None);  view_3 = _get_data_attr_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:282 in forward, code: ).view(k_shape)
            view_4: "bf16[s72, 1024]" = rms_norm_default_1.view(sym_size_int_1, 1024);  rms_norm_default_1 = sym_size_int_1 = None

            # No stacktrace found for following nodes
            sym_size_int_3: "Sym(s72)" = torch.ops.aten.sym_size.int(view_4, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:173 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 128]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:174 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_9: "bf16[s72, 64]" = chunk[0]
            getitem_10: "bf16[s72, 64]" = chunk[1];  chunk = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:177 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_5: "bf16[s72, 32, 128]" = view_2.view(s72, -1, 128);  view_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:178 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_11: "bf16[s72, 32, 128]" = view_5[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_12: "bf16[s72, 32, 0]" = view_5[(Ellipsis, slice(128, None, None))];  view_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2)
            to: "bf16[s72, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2)
            to_1: "bf16[s72, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 32, 64]" = chunk_1[0]
            getitem_14: "bf16[s72, 32, 64]" = chunk_1[1];  chunk_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_1: "bf16[s72, 32, 64]" = getitem_13 * to
            mul_2: "bf16[s72, 32, 64]" = getitem_14 * to_1
            sub: "bf16[s72, 32, 64]" = mul_1 - mul_2;  mul_1 = mul_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_3: "bf16[s72, 32, 64]" = getitem_14 * to;  getitem_14 = to = None
            mul_4: "bf16[s72, 32, 64]" = getitem_13 * to_1;  getitem_13 = to_1 = None
            add: "bf16[s72, 32, 64]" = mul_3 + mul_4;  mul_3 = mul_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 32, 128]" = torch.cat((sub, add), dim = -1);  sub = add = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:186 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 32, 128]" = torch.cat((cat, getitem_12), dim = -1);  cat = getitem_12 = None
            reshape: "bf16[s72, 4096]" = cat_1.reshape(sym_size_int_2, 4096);  cat_1 = sym_size_int_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:191 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_6: "bf16[s72, 8, 128]" = view_4.view(s72, -1, 128);  view_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:192 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_15: "bf16[s72, 8, 128]" = view_6[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:193 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_16: "bf16[s72, 8, 0]" = view_6[(Ellipsis, slice(128, None, None))];  view_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2);  getitem_9 = None
            to_2: "bf16[s72, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2);  getitem_10 = None
            to_3: "bf16[s72, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_15, 2, dim = -1);  getitem_15 = None
            getitem_17: "bf16[s72, 8, 64]" = chunk_2[0]
            getitem_18: "bf16[s72, 8, 64]" = chunk_2[1];  chunk_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 8, 64]" = getitem_17 * to_2
            mul_6: "bf16[s72, 8, 64]" = getitem_18 * to_3
            sub_1: "bf16[s72, 8, 64]" = mul_5 - mul_6;  mul_5 = mul_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 8, 64]" = getitem_18 * to_2;  getitem_18 = to_2 = None
            mul_8: "bf16[s72, 8, 64]" = getitem_17 * to_3;  getitem_17 = to_3 = None
            add_1: "bf16[s72, 8, 64]" = mul_7 + mul_8;  mul_7 = mul_8 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 8, 128]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:200 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 8, 128]" = torch.cat((cat_2, getitem_16), dim = -1);  cat_2 = getitem_16 = None
            reshape_1: "bf16[s72, 1024]" = cat_3.reshape(sym_size_int_3, 1024);  cat_3 = sym_size_int_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:519 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s72, 4096]);  s72 = None
            empty: "bf16[s72, 4096]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:524 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_7: "bf16[s72, 32, 128]" = reshape.view(-1, 32, 128);  reshape = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:525 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_8: "bf16[s72, 32, 128]" = empty.view(-1, 32, 128);  empty = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:527 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_9: "bf16[s72, 8, 128]" = reshape_1.view(-1, 8, 128);  reshape_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_10: "bf16[s72, 8, 128]" = getitem_8.view(-1, 8, 128);  getitem_8 = None
            return (view_9, view_10, view_7, view_8, getitem_5)

    class submod_7(torch.nn.Module):
        def forward(self, key_11: "bf16[s72, 8, 128]", s72: "Sym(s72)", value_3: "bf16[s72, 8, 128]", synthetic_local_tmp_6_ : vllm_utils_torch_utils_LayerName, query_11: "bf16[s72, 32, 128]", output_15: "bf16[s72, 32, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:559 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key_11, value_3, synthetic_local_tmp_6_)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:562 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_11, key_11, value_3, output_15, synthetic_local_tmp_6_, kv_cache_dummy_dep = unified_kv_cache_update);  query_11 = key_11 = value_3 = output_15 = synthetic_local_tmp_6_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_8(torch.nn.Module):
        def forward(self, output_15: "bf16[s72, 32, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", residual_5: "bf16[s72, 4096]", l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "bf16[4096]", l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[6144, 4096]", l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[128]", l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[128]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[40960, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:570 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 4096]" = output_15.view(-1, 4096);  output_15 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 4096]" = torch._C._nn.linear(view, l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_5, _get_data_attr, 1e-06, None);  linear = residual_5 = _get_data_attr = None
            getitem: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[0]
            getitem_1: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_1: "bf16[s72, 24576]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py:137 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(None, 12288, None))]
            silu: "bf16[s72, 12288]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(12288, None, None))];  linear_1 = None
            mul: "bf16[s72, 12288]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_2: "bf16[s72, 4096]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr_1: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
            getitem_4: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[0]
            getitem_5: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_3: "bf16[s72, 6144]" = torch._C._nn.linear(getitem_4, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  getitem_4 = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([4096, 1024, 1024], dim = -1);  linear_3 = None
            getitem_6: "bf16[s72, 4096]" = split[0]

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_6, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_7: "bf16[s72, 1024]" = split[1]

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s72)" = torch.ops.aten.sym_size.int(getitem_7, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:273 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            getitem_8: "bf16[s72, 1024]" = split[2];  split = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:278 in forward, code: q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            view_1: "bf16[s72, 32, 128]" = getitem_6.view(s72, 32, 128);  getitem_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_2: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_);  l_self_modules_layers_modules_4_modules_self_attn_modules_q_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s72, 32, 128]" = torch.ops.vllm_ir.rms_norm.default(view_1, _get_data_attr_2, 1e-06, None);  view_1 = _get_data_attr_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:279 in forward, code: ).view(q_shape)
            view_2: "bf16[s72, 4096]" = rms_norm_default.view(sym_size_int, 4096);  rms_norm_default = sym_size_int = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s72)" = torch.ops.aten.sym_size.int(view_2, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:281 in forward, code: k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            view_3: "bf16[s72, 8, 128]" = getitem_7.view(s72, 8, 128);  getitem_7 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:83 in forward_native, code: self.weight.data if self.pass_weight else None,
            _get_data_attr_3: "bf16[128]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_);  l_self_modules_layers_modules_4_modules_self_attn_modules_k_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s72, 8, 128]" = torch.ops.vllm_ir.rms_norm.default(view_3, _get_data_attr_3, 1e-06, None);  view_3 = _get_data_attr_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py:282 in forward, code: ).view(k_shape)
            view_4: "bf16[s72, 1024]" = rms_norm_default_1.view(sym_size_int_1, 1024);  rms_norm_default_1 = sym_size_int_1 = None

            # No stacktrace found for following nodes
            sym_size_int_3: "Sym(s72)" = torch.ops.aten.sym_size.int(view_4, 0)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:173 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 128]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:174 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_9: "bf16[s72, 64]" = chunk[0]
            getitem_10: "bf16[s72, 64]" = chunk[1];  chunk = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:177 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_5: "bf16[s72, 32, 128]" = view_2.view(s72, -1, 128);  view_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:178 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_11: "bf16[s72, 32, 128]" = view_5[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_12: "bf16[s72, 32, 0]" = view_5[(Ellipsis, slice(128, None, None))];  view_5 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2)
            to: "bf16[s72, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2)
            to_1: "bf16[s72, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 32, 64]" = chunk_1[0]
            getitem_14: "bf16[s72, 32, 64]" = chunk_1[1];  chunk_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_1: "bf16[s72, 32, 64]" = getitem_13 * to
            mul_2: "bf16[s72, 32, 64]" = getitem_14 * to_1
            sub: "bf16[s72, 32, 64]" = mul_1 - mul_2;  mul_1 = mul_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_3: "bf16[s72, 32, 64]" = getitem_14 * to;  getitem_14 = to = None
            mul_4: "bf16[s72, 32, 64]" = getitem_13 * to_1;  getitem_13 = to_1 = None
            add: "bf16[s72, 32, 64]" = mul_3 + mul_4;  mul_3 = mul_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 32, 128]" = torch.cat((sub, add), dim = -1);  sub = add = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:186 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 32, 128]" = torch.cat((cat, getitem_12), dim = -1);  cat = getitem_12 = None
            reshape: "bf16[s72, 4096]" = cat_1.reshape(sym_size_int_2, 4096);  cat_1 = sym_size_int_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:191 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_6: "bf16[s72, 8, 128]" = view_4.view(s72, -1, 128);  view_4 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:192 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_15: "bf16[s72, 8, 128]" = view_6[(Ellipsis, slice(None, 128, None))]

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:193 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_16: "bf16[s72, 8, 0]" = view_6[(Ellipsis, slice(128, None, None))];  view_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 64]" = getitem_9.unsqueeze(-2);  getitem_9 = None
            to_2: "bf16[s72, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 64]" = getitem_10.unsqueeze(-2);  getitem_10 = None
            to_3: "bf16[s72, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_15, 2, dim = -1);  getitem_15 = None
            getitem_17: "bf16[s72, 8, 64]" = chunk_2[0]
            getitem_18: "bf16[s72, 8, 64]" = chunk_2[1];  chunk_2 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 8, 64]" = getitem_17 * to_2
            mul_6: "bf16[s72, 8, 64]" = getitem_18 * to_3
            sub_1: "bf16[s72, 8, 64]" = mul_5 - mul_6;  mul_5 = mul_6 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:176 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 8, 64]" = getitem_18 * to_2;  getitem_18 = to_2 = None
            mul_8: "bf16[s72, 8, 64]" = getitem_17 * to_3;  getitem_17 = to_3 = None
            add_1: "bf16[s72, 8, 64]" = mul_7 + mul_8;  mul_7 = mul_8 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:179 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 8, 128]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:200 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 8, 128]" = torch.cat((cat_2, getitem_16), dim = -1);  cat_2 = getitem_16 = None
            reshape_1: "bf16[s72, 1024]" = cat_3.reshape(sym_size_int_3, 1024);  cat_3 = sym_size_int_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:519 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s72, 4096]);  s72 = None
            empty: "bf16[s72, 4096]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:524 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_7: "bf16[s72, 32, 128]" = reshape.view(-1, 32, 128);  reshape = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:525 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_8: "bf16[s72, 32, 128]" = empty.view(-1, 32, 128);  empty = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:527 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_9: "bf16[s72, 8, 128]" = reshape_1.view(-1, 8, 128);  reshape_1 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_10: "bf16[s72, 8, 128]" = getitem_8.view(-1, 8, 128);  getitem_8 = None
            return (view_9, view_10, view_7, view_8, getitem_5)

    class submod_9(torch.nn.Module):
        def forward(self, key_14: "bf16[s72, 8, 128]", s72: "Sym(s72)", value_4: "bf16[s72, 8, 128]", synthetic_local_tmp_8_ : vllm_utils_torch_utils_LayerName, query_14: "bf16[s72, 32, 128]", output_19: "bf16[s72, 32, 128]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:559 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key_14, value_4, synthetic_local_tmp_8_)

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:562 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_14, key_14, value_4, output_19, synthetic_local_tmp_8_, kv_cache_dummy_dep = unified_kv_cache_update);  query_14 = key_14 = value_4 = output_19 = synthetic_local_tmp_8_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_10(torch.nn.Module):
        def forward(self, output_19: "bf16[s72, 32, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[4096, 4096]", l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_: "bf16[4096]", residual_7: "bf16[s72, 4096]", l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[24576, 4096]", l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "bf16[4096, 12288]", l_self_modules_norm_parameters_weight_: "bf16[4096]"):
            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py:570 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 4096]" = output_19.view(-1, 4096);  output_19 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s72, 4096]" = torch._C._nn.linear(view, l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.default(linear, residual_7, _get_data_attr, 1e-06, None);  linear = residual_7 = _get_data_attr = None
            getitem: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[0]
            getitem_1: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_1: "bf16[s72, 24576]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py:137 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(None, 12288, None))]
            silu: "bf16[s72, 12288]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s72, 12288]" = linear_1[(Ellipsis, slice(12288, None, None))];  linear_1 = None
            mul: "bf16[s72, 12288]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear_2: "bf16[s72, 4096]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight_add else None,
            _get_data_attr_1: "bf16[4096]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None

            # File: /home/yashas.kotre/opsd/.venv/lib/python3.12/site-packages/vllm/ir/op.py:534 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
            getitem_4: "bf16[s72, 4096]" = fused_add_rms_norm_maybe_inplace_1[0];  fused_add_rms_norm_maybe_inplace_1 = None
            return (getitem_4,)
