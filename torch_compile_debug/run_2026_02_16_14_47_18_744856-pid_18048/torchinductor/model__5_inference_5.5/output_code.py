# AOT ID: ['5_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid, grid_combo_kernels, start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\zq\czqqpyz7qwfuurip62owf7vy5vuy5ig3r22rk4b4arnduf7clcpw.py
# Topologically Sorted Source Nodes: [sub, mul, u_fused, s_new], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   mul => mul
#   s_new => add_1
#   sub => sub
#   u_fused => add
# Graph fragment:
#   %sub : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg9_1, %arg10_1), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %sub), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mul), kwargs = {})
#   %add_1 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %add), kwargs = {})
triton_poi_fused_add_mul_sub_0 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[131072], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*bf16', 2: '*fp32', 3: '*bf16', 4: '*fp32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 67584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x2 = xindex
    x1 = (xindex // 256)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x2), None).to(tl.float32)
    tmp3 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr3 + (x2), None).to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp5 = tmp4 - tmp1
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp3 * tmp6
    tmp8 = tmp2 + tmp7
    tmp9 = tmp0 + tmp8
    tl.store(out_ptr0 + (x2), tmp9, None)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\w3\cw3hcw5aybmmcpdsji3p2ymbufpwuacfyx2hlqu6e7m55qpjylkv.py
# Topologically Sorted Source Nodes: [mean], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   mean => mean
# Graph fragment:
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%arg12_1,), kwargs = {})
triton_per_fused_mean_1 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.persistent_reduction(
    size_hints=[1, 512],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: 'i32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {2: 1}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1), equal_to_1=(2,))]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mean_1', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': True, 'num_load': 1, 'num_reduction': 1, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_(in_out_ptr0, in_ptr0, xnumel, rnumel):
    xnumel = 1
    XBLOCK: tl.constexpr = 1
    rnumel = 264
    RBLOCK: tl.constexpr = 512
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([RBLOCK], True, tl.int1)
    rindex = tl.arange(0, RBLOCK)[:]
    roffset = 0
    rmask = rindex < rnumel
    r0 = rindex
    tmp0 = tl.load(in_ptr0 + (r0), rmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [RBLOCK])
    tmp3 = tl.where(rmask, tmp1, 0)
    tmp4 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp5 = 264.0
    tmp6 = tmp4 / tmp5
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (tl.full([1], 0, tl.int32)), tmp6, None)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\7i\c7iw4puaks4geevxnfptfgvhu3kipulwianncnmbjwcjhrmts2bq.py
# Topologically Sorted Source Nodes: [mean_1], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   mean_1 => mean_1
# Graph fragment:
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%arg13_1,), kwargs = {})
triton_per_fused_mean_2 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.persistent_reduction(
    size_hints=[1, 512],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {2: 1}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1), equal_to_1=(2,))]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mean_2', 'mutated_arg_names': [], 'no_x_dim': True, 'num_load': 1, 'num_reduction': 1, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_(in_ptr0, out_ptr1, xnumel, rnumel):
    xnumel = 1
    XBLOCK: tl.constexpr = 1
    rnumel = 264
    RBLOCK: tl.constexpr = 512
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([RBLOCK], True, tl.int1)
    rindex = tl.arange(0, RBLOCK)[:]
    roffset = 0
    rmask = rindex < rnumel
    r0 = rindex
    tmp0 = tl.load(in_ptr0 + (r0), rmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [RBLOCK])
    tmp4 = tl.where(rmask, tmp2, 0)
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp4, 0))
    tmp6 = 264.0
    tmp7 = tmp5 / tmp6
    tmp8 = tmp7.to(tl.float32)
    tl.store(out_ptr1 + (tl.full([1], 0, tl.int32)), tmp8, None)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1 = args
    args.clear()
    assert_size_stride(arg0_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg1_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg2_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg3_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg4_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg5_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg6_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg7_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg8_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg9_1, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(arg10_1, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(arg11_1, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(arg12_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg13_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(arg14_1, (2, 132, 1), (132, 1, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf0 = empty_strided_cuda((2, 132, 256), (33792, 256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [sub, mul, u_fused, s_new], Original ATen: [aten.sub, aten.mul, aten.add]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_mul_sub_0.run(arg11_1, arg10_1, arg0_1, arg9_1, buf0, 67584, grid=grid(67584), stream=stream0)
        del arg10_1
        del arg11_1
        del arg9_1
        buf1 = empty_strided_cuda((), (), torch.float32)
        buf13 = buf1; del buf1  # reuse
        # Topologically Sorted Source Nodes: [mean], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf13, arg12_1, 1, 264, grid=grid(1), stream=stream0)
        buf14 = empty_strided_cuda((), (), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mean_1], Original ATen: [aten.mean]
        triton_per_fused_mean_2.run(arg13_1, buf14, 1, 264, grid=grid(1), stream=stream0)
        buf15 = empty_strided_cuda((), (), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mean_2], Original ATen: [aten.mean]
        triton_per_fused_mean_2.run(arg14_1, buf15, 1, 264, grid=grid(1), stream=stream0)
        buf4 = empty_strided_cuda((), (), torch.float32)
        buf16 = buf4; del buf4  # reuse
        # Topologically Sorted Source Nodes: [mean_3], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf16, arg1_1, 1, 264, grid=grid(1), stream=stream0)
        buf5 = empty_strided_cuda((), (), torch.float32)
        buf17 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [mean_4], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf17, arg0_1, 1, 264, grid=grid(1), stream=stream0)
        buf6 = empty_strided_cuda((), (), torch.float32)
        buf18 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [mean_5], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf18, arg2_1, 1, 264, grid=grid(1), stream=stream0)
        buf7 = empty_strided_cuda((), (), torch.float32)
        buf19 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [mean_6], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf19, arg3_1, 1, 264, grid=grid(1), stream=stream0)
        buf8 = empty_strided_cuda((), (), torch.float32)
        buf20 = buf8; del buf8  # reuse
        # Topologically Sorted Source Nodes: [mean_7], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf20, arg4_1, 1, 264, grid=grid(1), stream=stream0)
        buf9 = empty_strided_cuda((), (), torch.float32)
        buf21 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [mean_8], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf21, arg5_1, 1, 264, grid=grid(1), stream=stream0)
        buf10 = empty_strided_cuda((), (), torch.float32)
        buf22 = buf10; del buf10  # reuse
        # Topologically Sorted Source Nodes: [mean_9], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf22, arg6_1, 1, 264, grid=grid(1), stream=stream0)
        buf11 = empty_strided_cuda((), (), torch.float32)
        buf23 = buf11; del buf11  # reuse
        # Topologically Sorted Source Nodes: [mean_10], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf23, arg7_1, 1, 264, grid=grid(1), stream=stream0)
        buf12 = empty_strided_cuda((), (), torch.float32)
        buf24 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [mean_11], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf24, arg8_1, 1, 264, grid=grid(1), stream=stream0)
    return (buf0, buf13, buf14, buf15, buf16, buf17, buf18, buf19, buf20, buf21, buf22, buf23, buf24, arg12_1, arg13_1, arg14_1, arg1_1, arg0_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg10_1 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.bfloat16)
    arg14_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
