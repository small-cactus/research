# AOT ID: ['13_forward']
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


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\bc\cbctf3nr37pdc4rxntzizf3aehxzm2m36nthyalaa6vbiwdhrpjx.py
# Topologically Sorted Source Nodes: [sub, mul, u_fused, s_new], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   mul => mul
#   s_new => add_1
#   sub => sub
#   u_fused => add
# Graph fragment:
#   %sub : [num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_10, %primals_11), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_1, %sub), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_11, %mul), kwargs = {})
#   %add_1 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_12, %add), kwargs = {})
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*fp32', 3: '*fp32', 4: '*bf16', 5: '*fp32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 67584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    x2 = (xindex // 256)
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x0), None).to(tl.float32)
    tmp3 = tl.load(in_ptr2 + (x0), None)
    tmp5 = tl.load(in_ptr3 + (x2), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp1.to(tl.float32)
    tmp6 = tmp2.to(tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tmp3 + tmp8
    tl.store(out_ptr0 + (x0), tmp2, None)
    tl.store(out_ptr1 + (x0), tmp9, None)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\w3\cw3hcw5aybmmcpdsji3p2ymbufpwuacfyx2hlqu6e7m55qpjylkv.py
# Topologically Sorted Source Nodes: [mean], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   mean => mean
# Graph fragment:
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%primals_13,), kwargs = {})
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
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%primals_14,), kwargs = {})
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
    primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15 = args
    args.clear()
    assert_size_stride(primals_1, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_2, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_3, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_4, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_5, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_6, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_7, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_8, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_9, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_10, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(primals_11, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(primals_12, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(primals_13, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_14, (2, 132, 1), (132, 1, 1))
    assert_size_stride(primals_15, (2, 132, 1), (132, 1, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf0 = empty_strided_cuda((2, 132, 256), (33792, 256, 1), torch.bfloat16)
        buf1 = empty_strided_cuda((2, 132, 256), (33792, 256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [sub, mul, u_fused, s_new], Original ATen: [aten.sub, aten.mul, aten.add]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_mul_sub_0.run(primals_10, primals_11, primals_12, primals_1, buf0, buf1, 67584, grid=grid(67584), stream=stream0)
        del primals_10
        del primals_11
        del primals_12
        buf2 = empty_strided_cuda((), (), torch.float32)
        buf14 = buf2; del buf2  # reuse
        # Topologically Sorted Source Nodes: [mean], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf14, primals_13, 1, 264, grid=grid(1), stream=stream0)
        del primals_13
        buf15 = empty_strided_cuda((), (), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mean_1], Original ATen: [aten.mean]
        triton_per_fused_mean_2.run(primals_14, buf15, 1, 264, grid=grid(1), stream=stream0)
        del primals_14
        buf16 = empty_strided_cuda((), (), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mean_2], Original ATen: [aten.mean]
        triton_per_fused_mean_2.run(primals_15, buf16, 1, 264, grid=grid(1), stream=stream0)
        del primals_15
        buf5 = empty_strided_cuda((), (), torch.float32)
        buf17 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [mean_3], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf17, primals_2, 1, 264, grid=grid(1), stream=stream0)
        del primals_2
        buf6 = empty_strided_cuda((), (), torch.float32)
        buf18 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [mean_4], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf18, primals_1, 1, 264, grid=grid(1), stream=stream0)
        buf7 = empty_strided_cuda((), (), torch.float32)
        buf19 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [mean_5], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf19, primals_3, 1, 264, grid=grid(1), stream=stream0)
        del primals_3
        buf8 = empty_strided_cuda((), (), torch.float32)
        buf20 = buf8; del buf8  # reuse
        # Topologically Sorted Source Nodes: [mean_6], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf20, primals_4, 1, 264, grid=grid(1), stream=stream0)
        del primals_4
        buf9 = empty_strided_cuda((), (), torch.float32)
        buf21 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [mean_7], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf21, primals_5, 1, 264, grid=grid(1), stream=stream0)
        del primals_5
        buf10 = empty_strided_cuda((), (), torch.float32)
        buf22 = buf10; del buf10  # reuse
        # Topologically Sorted Source Nodes: [mean_8], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf22, primals_6, 1, 264, grid=grid(1), stream=stream0)
        del primals_6
        buf11 = empty_strided_cuda((), (), torch.float32)
        buf23 = buf11; del buf11  # reuse
        # Topologically Sorted Source Nodes: [mean_9], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf23, primals_7, 1, 264, grid=grid(1), stream=stream0)
        del primals_7
        buf12 = empty_strided_cuda((), (), torch.float32)
        buf24 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [mean_10], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf24, primals_8, 1, 264, grid=grid(1), stream=stream0)
        del primals_8
        buf13 = empty_strided_cuda((), (), torch.float32)
        buf25 = buf13; del buf13  # reuse
        # Topologically Sorted Source Nodes: [mean_11], Original ATen: [aten.mean]
        triton_per_fused_mean_1.run(buf25, primals_9, 1, 264, grid=grid(1), stream=stream0)
        del primals_9
    return (buf1, buf14, buf15, buf16, buf17, buf18, buf19, buf20, buf21, buf22, buf23, buf24, buf25, primals_1, buf0, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_11 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_12 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_15 = rand_strided((2, 132, 1), (132, 1, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
