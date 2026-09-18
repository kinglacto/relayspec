
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*i64', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=142, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': None, 'xnumel_0': None, 'no_x_dim_1': None, 'xnumel_1': None}, 'kernel_name': 'triton_per_fused_3', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'max_persistent_rblock': 128}
)
@triton.jit
def triton_per_fused_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, xnumel_0, xnumel_1, XBLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 128
        R0_BLOCK_0: tl.constexpr = 128
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK_0
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_index = tl.arange(0, R0_BLOCK_0)[None, :]
        r0_offset = 0
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        x0 = (xindex % 32)
        x1 = xindex // 32
        x3 = xindex
        tmp0 = tl.load(in_ptr0 + (r0_2 + 128*x0 + 6144*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK_0])
        tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
        tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
        tmp7 = (r0_2).to(tl.int32)
        tmp8 = tl.full([1, 1], 0, tl.int64)
        tmp9 = tmp7 >= tmp8
        tmp10 = (r0_2).to(tl.int64)
        tmp11 = (tmp10).to(tl.int64)
        tmp12 = tl.full([1, 1], 64, tl.int64)
        tmp13 = tmp11 < tmp12
        tmp14 = tl.load(in_ptr0 + (128*x0 + 6144*x1 + (r0_2)), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tl.full([1, 1], 128.0, tl.float32)
        tmp17 = (tmp6 / tmp16)
        tmp18 = tl.full([1, 1], 1e-06, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp15 * tmp20
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tl.load(in_ptr1 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK_0])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp24 = tmp22 * tmp23
        tmp25 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK_0])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0)
        tmp26 = (tl.full([1, 1], 40960, tl.int32)).to(tl.int32)
        tmp27 = tmp25 + tmp26
        tmp28 = tmp25 < 0
        tmp29 = tl.where(tmp28, tmp27, tmp25)
        tl.device_assert(((0 <= tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK_0])) & (tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK_0]) < 40960)) | ~(r0_mask & tmp13 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK_0]) < 40960")
        tmp31 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp29 + (r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp32 = tmp24 * tmp31
        tmp33 = tl.load(in_ptr0 + (64 + 128*x0 + 6144*x1 + (r0_2)), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp34 = tmp33.to(tl.float32)
        tmp35 = tmp34 * tmp20
        tmp36 = tmp35.to(tl.float32)
        tmp37 = tl.load(in_ptr1 + (tl.broadcast_to(64 + (r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp38 = tmp36 * tmp37
        tmp39 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp29 + (r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp40 = tmp38 * tmp39
        tmp41 = tmp32 - tmp40
        tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
        tmp43 = tl.where(tmp13, tmp41, tmp42)
        tmp44 = tmp7 >= tmp12
        tmp45 = tl.full([1, 1], 128, tl.int64)
        tmp46 = tmp7 < tmp45
        tmp47 = tl.load(in_ptr0 + (64 + 128*x0 + 6144*x1 + ((-64) + r0_2)), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp48 = tmp47.to(tl.float32)
        tmp49 = tl.full([1, 1], 128.0, tl.float32)
        tmp50 = (tmp6 / tmp49)
        tmp51 = tl.full([1, 1], 1e-06, tl.float32)
        tmp52 = tmp50 + tmp51
        tmp53 = libdevice.rsqrt(tmp52)
        tmp54 = tmp48 * tmp53
        tmp55 = tmp54.to(tl.float32)
        tmp56 = tl.load(in_ptr1 + (tl.broadcast_to(64 + ((-64) + r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp57 = tmp55 * tmp56
        tmp58 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK_0])), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0)
        tmp59 = (tl.full([1, 1], 40960, tl.int32)).to(tl.int32)
        tmp60 = tmp58 + tmp59
        tmp61 = tmp58 < 0
        tmp62 = tl.where(tmp61, tmp60, tmp58)
        tl.device_assert(((0 <= tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK_0])) & (tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK_0]) < 40960)) | ~(r0_mask & tmp44 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK_0]) < 40960")
        tmp64 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp62 + ((-64) + r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp65 = tmp57 * tmp64
        tmp66 = tl.load(in_ptr0 + (128*x0 + 6144*x1 + ((-64) + r0_2)), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp67 = tmp66.to(tl.float32)
        tmp68 = tmp67 * tmp53
        tmp69 = tmp68.to(tl.float32)
        tmp70 = tl.load(in_ptr1 + (tl.broadcast_to((-64) + r0_2, [XBLOCK, R0_BLOCK_0])), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp71 = tmp69 * tmp70
        tmp72 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp62 + ((-64) + r0_2), [XBLOCK, R0_BLOCK_0])), r0_mask & tmp44 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp73 = tmp71 * tmp72
        tmp74 = tmp65 + tmp73
        tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
        tmp76 = tl.where(tmp44, tmp74, tmp75)
        tmp77 = tl.where(tmp13, tmp43, tmp76)
        tl.store(out_ptr1 + (r0_2 + 128*x3), tmp77, r0_mask & xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 128
        R0_BLOCK_1: tl.constexpr = 128
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK_1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_index = tl.arange(0, R0_BLOCK_1)[None, :]
        r0_offset = 0
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_6 = r0_index
        x4 = (xindex % 8)
        x5 = xindex // 8
        x7 = xindex
        tmp78 = tl.load(in_ptr0 + (4096 + r0_6 + 128*x4 + 6144*x5), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp79 = tmp78.to(tl.float32)
        tmp80 = tmp79 * tmp79
        tmp81 = tl.broadcast_to(tmp80, [XBLOCK, R0_BLOCK_1])
        tmp83 = tl.where(r0_mask & xmask, tmp81, 0)
        tmp84 = tl.sum(tmp83, 1)[:, None].to(tl.float32)
        tmp85 = (r0_6).to(tl.int32)
        tmp86 = tl.full([1, 1], 0, tl.int64)
        tmp87 = tmp85 >= tmp86
        tmp88 = (r0_6).to(tl.int64)
        tmp89 = (tmp88).to(tl.int64)
        tmp90 = tl.full([1, 1], 64, tl.int64)
        tmp91 = tmp89 < tmp90
        tmp92 = tl.load(in_ptr0 + (4096 + 128*x4 + 6144*x5 + (r0_6)), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp93 = tmp92.to(tl.float32)
        tmp94 = tl.full([1, 1], 128.0, tl.float32)
        tmp95 = (tmp84 / tmp94)
        tmp96 = tl.full([1, 1], 1e-06, tl.float32)
        tmp97 = tmp95 + tmp96
        tmp98 = libdevice.rsqrt(tmp97)
        tmp99 = tmp93 * tmp98
        tmp100 = tmp99.to(tl.float32)
        tmp101 = tl.load(in_ptr4 + (tl.broadcast_to(r0_6, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp102 = tmp100 * tmp101
        tmp103 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0)
        tmp104 = (tl.full([1, 1], 40960, tl.int32)).to(tl.int32)
        tmp105 = tmp103 + tmp104
        tmp106 = tmp103 < 0
        tmp107 = tl.where(tmp106, tmp105, tmp103)
        tl.device_assert(((0 <= tl.broadcast_to(tmp107, [XBLOCK, R0_BLOCK_1])) & (tl.broadcast_to(tmp107, [XBLOCK, R0_BLOCK_1]) < 40960)) | ~(r0_mask & tmp91 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp107, [XBLOCK, R0_BLOCK_1]) < 40960")
        tmp109 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp107 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp110 = tmp102 * tmp109
        tmp111 = tl.load(in_ptr0 + (4160 + 128*x4 + 6144*x5 + (r0_6)), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp112 = tmp111.to(tl.float32)
        tmp113 = tmp112 * tmp98
        tmp114 = tmp113.to(tl.float32)
        tmp115 = tl.load(in_ptr4 + (tl.broadcast_to(64 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp116 = tmp114 * tmp115
        tmp117 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp107 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp91 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp118 = tmp116 * tmp117
        tmp119 = tmp110 - tmp118
        tmp120 = tl.full(tmp119.shape, 0.0, tmp119.dtype)
        tmp121 = tl.where(tmp91, tmp119, tmp120)
        tmp122 = tmp85 >= tmp90
        tmp123 = tl.full([1, 1], 128, tl.int64)
        tmp124 = tmp85 < tmp123
        tmp125 = tl.load(in_ptr0 + (4160 + 128*x4 + 6144*x5 + ((-64) + r0_6)), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp126 = tmp125.to(tl.float32)
        tmp127 = tl.full([1, 1], 128.0, tl.float32)
        tmp128 = (tmp84 / tmp127)
        tmp129 = tl.full([1, 1], 1e-06, tl.float32)
        tmp130 = tmp128 + tmp129
        tmp131 = libdevice.rsqrt(tmp130)
        tmp132 = tmp126 * tmp131
        tmp133 = tmp132.to(tl.float32)
        tmp134 = tl.load(in_ptr4 + (tl.broadcast_to(64 + ((-64) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp135 = tmp133 * tmp134
        tmp136 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0)
        tmp137 = (tl.full([1, 1], 40960, tl.int32)).to(tl.int32)
        tmp138 = tmp136 + tmp137
        tmp139 = tmp136 < 0
        tmp140 = tl.where(tmp139, tmp138, tmp136)
        tl.device_assert(((0 <= tl.broadcast_to(tmp140, [XBLOCK, R0_BLOCK_1])) & (tl.broadcast_to(tmp140, [XBLOCK, R0_BLOCK_1]) < 40960)) | ~(r0_mask & tmp122 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp140, [XBLOCK, R0_BLOCK_1]) < 40960")
        tmp142 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp140 + ((-64) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp143 = tmp135 * tmp142
        tmp144 = tl.load(in_ptr0 + (4096 + 128*x4 + 6144*x5 + ((-64) + r0_6)), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp145 = tmp144.to(tl.float32)
        tmp146 = tmp145 * tmp131
        tmp147 = tmp146.to(tl.float32)
        tmp148 = tl.load(in_ptr4 + (tl.broadcast_to((-64) + r0_6, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp149 = tmp147 * tmp148
        tmp150 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp140 + ((-64) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp122 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp151 = tmp149 * tmp150
        tmp152 = tmp143 + tmp151
        tmp153 = tl.full(tmp152.shape, 0.0, tmp152.dtype)
        tmp154 = tl.where(tmp122, tmp152, tmp153)
        tmp155 = tl.where(tmp91, tmp121, tmp154)
        tl.store(out_ptr3 + (r0_6 + 128*x7), tmp155, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((256, 6144), (6144, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.int64)
    arg_3 = rand_strided((40960, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((256, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((256, 8, 128), (1024, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, 8192, 2048,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        raw_stream0 = get_raw_stream(0)
        triton_per_fused_3.run(*args, stream=raw_stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_per_fused_3.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.013111807999999999
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
