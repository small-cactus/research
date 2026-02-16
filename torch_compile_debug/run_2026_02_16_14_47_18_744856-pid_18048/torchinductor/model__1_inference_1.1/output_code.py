# AOT ID: ['1_inference']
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


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\bf\cbfdx6a3r64by7h66zbikgytf45zmkamzdevaufqdhn5z6k4t4oy.py
# Topologically Sorted Source Nodes: [s_g, gate_logits], Original ATen: [aten.native_layer_norm, aten._to_copy]
# Source node to ATen node mapping:
#   gate_logits => convert_element_type_1
#   s_g => add, add_1, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%arg0_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %getitem_1), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg1_1), kwargs = {})
#   %add_1 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg2_1), kwargs = {})
#   %convert_element_type_1 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1, torch.bfloat16), kwargs = {})
triton_per_fused__to_copy_native_layer_norm_0 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.persistent_reduction(
    size_hints=[512, 256],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_native_layer_norm_0', 'mutated_arg_names': [], 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, rnumel):
    xnumel = 264
    XBLOCK: tl.constexpr = 1
    rnumel = 256
    RBLOCK: tl.constexpr = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([RBLOCK], True, tl.int1)
    rindex = tl.arange(0, RBLOCK)[:]
    roffset = 0
    rmask = tl.full([RBLOCK], True, tl.int1)
    r1 = rindex
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r1 + (256*x0)), None)
    tmp21 = tl.load(in_ptr1 + (r1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr2 + (r1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [RBLOCK])
    tmp3 = tl.broadcast_to(tmp1, [RBLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 256, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tmp5 / tmp7
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [RBLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 256.0
    tmp16 = tmp13 / tmp15
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tmp25 = tmp24.to(tl.float32)
    tl.store(out_ptr2 + (r1 + (256*x0)), tmp25, None)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\zg\czggd5kvaw7wfaln5hr3susvo26i67onr26z2apucn5iwuloizxn.py
# Topologically Sorted Source Nodes: [gate_logits], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   gate_logits => convert_element_type
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg3_1, torch.bfloat16), kwargs = {})
triton_poi_fused__to_copy_1 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[1048576], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_1', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\4i\c4i4i2pb2n4ossn2hkgacaxtvjptoknkqvuplpk6rnulqoeojykz.py
# Topologically Sorted Source Nodes: [logp], Original ATen: [aten._to_copy, aten._log_softmax]
# Source node to ATen node mapping:
#   logp => amax, convert_element_type_4, exp, sub_1, sum_1
# Graph fragment:
#   %convert_element_type_4 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_1, torch.float32), kwargs = {})
#   %amax : [num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%convert_element_type_4, [-1], True), kwargs = {})
#   %sub_1 : [num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_4, %amax), kwargs = {})
#   %exp : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_1,), kwargs = {})
#   %sum_1 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp, [-1], True), kwargs = {})
triton_red_fused__log_softmax__to_copy_2 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.reduction(
    size_hints=[512, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*fp32', 3: 'i32', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__log_softmax__to_copy_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 2, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_(in_ptr0, out_ptr0, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 264
    rnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp3 = tl.full([XBLOCK, RBLOCK], float("-inf"), tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, RBLOCK])
        tmp4 = triton_helpers.maximum(_tmp3, tmp2)
        _tmp3 = tl.where(rmask & xmask, tmp4, _tmp3)
    tmp3 = triton_helpers.max2(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp3, xmask)
    _tmp10 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp5 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp6 - tmp3
        tmp8 = tl_math.exp(tmp7)
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, RBLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(rmask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tl.store(out_ptr1 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\f6\cf6wutr3dfjay2um4ej63mpis4zqa4cikjw6oaj5zlhektbeizly.py
# Topologically Sorted Source Nodes: [delta_seq, delta, setitem], Original ATen: [aten.zeros, aten.neg, aten.copy]
# Source node to ATen node mapping:
#   delta => neg
#   delta_seq => full
#   setitem => copy
# Graph fragment:
#   %full : [num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([2, 132, 1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_1,), kwargs = {})
#   %copy : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_7, %neg), kwargs = {})
#   %slice_scatter_default : [num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full, %copy, 1, 1, 9223372036854775807), kwargs = {})
triton_poi_fused_copy_neg_zeros_3 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_copy_neg_zeros_3', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 132
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([XBLOCK], 4096, tl.int32)
    tmp5 = tmp3 + tmp4
    tmp6 = tmp3 < 0
    tmp7 = tl.where(tmp6, tmp5, tmp3)
    tl.device_assert(((0 <= tl.broadcast_to(tmp7, [XBLOCK])) & (tl.broadcast_to(tmp7, [XBLOCK]) < 4096)) | ~(tmp2 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp7, [XBLOCK]) < 4096")
    tmp9 = tl.load(in_ptr1 + ((-4096) + tmp7 + (4096*x2)), tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tmp9.to(tl.float32)
    tmp11 = tl.load(in_ptr2 + ((-1) + x2), tmp2 & xmask, other=0.0)
    tmp12 = tmp10 - tmp11
    tmp13 = tl.load(in_ptr3 + ((-1) + x2), tmp2 & xmask, other=0.0)
    tmp14 = tl_math.log(tmp13)
    tmp15 = tmp12 - tmp14
    tmp16 = -tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp2, tmp16, tmp17)
    tmp19 = 0.0
    tmp20 = tl.where(tmp2, tmp18, tmp19)
    tl.store(out_ptr0 + (x2), tmp20, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\fh\cfhrji3uadx5fng5tci57celohmk4fnejha5hx5rmmkel66224lr.py
# Topologically Sorted Source Nodes: [mul_3, add_2], Original ATen: [aten.mul, aten.add]
# Source node to ATen node mapping:
#   add_2 => add_4
#   mul_3 => mul_5
# Graph fragment:
#   %mul_5 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_58, 0.81450625), kwargs = {})
#   %add_4 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_61, %mul_5), kwargs = {})
triton_poi_fused_add_mul_4 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[256], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_4', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 18, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 128
    x1 = (xindex // 128)
    x2 = xindex
    tmp46 = tl.load(in_ptr0 + (x0 + (132*x1)), xmask)
    tmp93 = tl.load(in_ptr0 + (4 + x0 + (132*x1)), xmask)
    tmp0 = x0
    tmp1 = tl.full([1], 2, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 >= tmp3
    tmp5 = tmp4 & tmp2
    tmp6 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp5 & xmask, other=0.0)
    tmp7 = 0.05
    tmp8 = tmp6 * tmp7
    tmp9 = tl.load(in_ptr0 + ((-1) + x0 + (132*x1)), tmp5 & xmask, other=0.0)
    tmp10 = tmp9 * tmp7
    tmp11 = 0.95
    tmp12 = tmp10 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp5, tmp13, tmp14)
    tmp16 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp2 & xmask, other=0.0)
    tmp17 = tmp16 * tmp7
    tmp18 = tl.where(tmp4, tmp15, tmp17)
    tmp19 = (-2) + x0
    tmp20 = tmp19 >= tmp3
    tmp21 = tmp20 & tmp2
    tmp22 = tl.load(in_ptr0 + ((-2) + x0 + (132*x1)), tmp21 & xmask, other=0.0)
    tmp23 = tmp22 * tmp7
    tmp24 = tl.load(in_ptr0 + ((-3) + x0 + (132*x1)), tmp21 & xmask, other=0.0)
    tmp25 = tmp24 * tmp7
    tmp26 = tmp25 * tmp11
    tmp27 = tmp23 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp21, tmp27, tmp28)
    tmp30 = tl.load(in_ptr0 + ((-2) + x0 + (132*x1)), tmp2 & xmask, other=0.0)
    tmp31 = tmp30 * tmp7
    tmp32 = tl.where(tmp20, tmp29, tmp31)
    tmp33 = 0.9025
    tmp34 = tmp32 * tmp33
    tmp35 = tmp18 + tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp2, tmp35, tmp36)
    tmp38 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp4 & xmask, other=0.0)
    tmp39 = tmp38 * tmp7
    tmp40 = tl.load(in_ptr0 + ((-1) + x0 + (132*x1)), tmp4 & xmask, other=0.0)
    tmp41 = tmp40 * tmp7
    tmp42 = tmp41 * tmp11
    tmp43 = tmp39 + tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp4, tmp43, tmp44)
    tmp47 = tmp46 * tmp7
    tmp48 = tl.where(tmp4, tmp45, tmp47)
    tmp49 = tl.where(tmp2, tmp37, tmp48)
    tmp50 = 0.81450625
    tmp51 = tmp49 * tmp50
    tmp52 = 4 + x0
    tmp53 = tmp52 >= tmp1
    tmp54 = tmp52 >= tmp3
    tmp55 = tmp54 & tmp53
    tmp56 = tl.load(in_ptr0 + (4 + x0 + (132*x1)), tmp55 & xmask, other=0.0)
    tmp57 = tmp56 * tmp7
    tmp58 = tl.load(in_ptr0 + (3 + x0 + (132*x1)), tmp55 & xmask, other=0.0)
    tmp59 = tmp58 * tmp7
    tmp60 = tmp59 * tmp11
    tmp61 = tmp57 + tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp55, tmp61, tmp62)
    tmp64 = tl.load(in_ptr0 + (4 + x0 + (132*x1)), tmp53 & xmask, other=0.0)
    tmp65 = tmp64 * tmp7
    tmp66 = tl.where(tmp54, tmp63, tmp65)
    tmp67 = 2 + x0
    tmp68 = tmp67 >= tmp3
    tmp69 = tmp68 & tmp53
    tmp70 = tl.load(in_ptr0 + (2 + x0 + (132*x1)), tmp69 & xmask, other=0.0)
    tmp71 = tmp70 * tmp7
    tmp72 = tl.load(in_ptr0 + (1 + x0 + (132*x1)), tmp69 & xmask, other=0.0)
    tmp73 = tmp72 * tmp7
    tmp74 = tmp73 * tmp11
    tmp75 = tmp71 + tmp74
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp69, tmp75, tmp76)
    tmp78 = tl.load(in_ptr0 + (2 + x0 + (132*x1)), tmp53 & xmask, other=0.0)
    tmp79 = tmp78 * tmp7
    tmp80 = tl.where(tmp68, tmp77, tmp79)
    tmp81 = tmp80 * tmp33
    tmp82 = tmp66 + tmp81
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp53, tmp82, tmp83)
    tmp85 = tl.load(in_ptr0 + (4 + x0 + (132*x1)), tmp54 & xmask, other=0.0)
    tmp86 = tmp85 * tmp7
    tmp87 = tl.load(in_ptr0 + (3 + x0 + (132*x1)), tmp54 & xmask, other=0.0)
    tmp88 = tmp87 * tmp7
    tmp89 = tmp88 * tmp11
    tmp90 = tmp86 + tmp89
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp54, tmp90, tmp91)
    tmp94 = tmp93 * tmp7
    tmp95 = tl.where(tmp54, tmp92, tmp94)
    tmp96 = tl.where(tmp53, tmp84, tmp95)
    tmp97 = tmp96 + tmp51
    tl.store(in_out_ptr0 + (x2), tmp97, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\s5\cs542zuole3i5rmd4le5hhlmdimqn2qfxm2d53vyjjtp3jk4yexe.py
# Topologically Sorted Source Nodes: [y, mul_1, add, setitem_1, mul_2, add_1, setitem_2, setitem_3], Original ATen: [aten.mul, aten.add, aten.copy]
# Source node to ATen node mapping:
#   add => add_2
#   add_1 => add_3
#   mul_1 => mul_3
#   mul_2 => mul_4
#   setitem_1 => copy_1
#   setitem_2 => copy_2
#   setitem_3 => copy_3
#   y => mul_2
# Graph fragment:
#   %mul_2 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default, 0.05), kwargs = {})
#   %mul_3 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_18, 0.95), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_15, %mul_3), kwargs = {})
#   %copy_1 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_21, %add_2), kwargs = {})
#   %slice_scatter_default_1 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%mul_2, %copy_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_4 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_35, 0.9025), kwargs = {})
#   %add_3 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_38, %mul_4), kwargs = {})
#   %copy_2 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_44, %add_3), kwargs = {})
#   %slice_scatter_default_2 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_1, %copy_2, 1, 2, 9223372036854775807), kwargs = {})
#   %copy_3 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_67, %add_4), kwargs = {})
#   %slice_scatter_default_3 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_2, %copy_3, 1, 4, 9223372036854775807), kwargs = {})
triton_poi_fused_add_copy_mul_5 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_copy_mul_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 132
    x1 = (xindex // 132)
    x2 = xindex
    tmp49 = tl.load(in_ptr1 + (x2), xmask)
    tmp0 = x0
    tmp1 = tl.full([1], 4, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + ((-4) + x0 + (128*x1)), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 2, tl.int64)
    tmp5 = tmp0 >= tmp4
    tmp6 = tl.full([1], 1, tl.int64)
    tmp7 = tmp0 >= tmp6
    tmp8 = tmp7 & tmp5
    tmp9 = tl.load(in_ptr1 + (x2), tmp8 & xmask, other=0.0)
    tmp10 = 0.05
    tmp11 = tmp9 * tmp10
    tmp12 = tl.load(in_ptr1 + ((-1) + x2), tmp8 & xmask, other=0.0)
    tmp13 = tmp12 * tmp10
    tmp14 = 0.95
    tmp15 = tmp13 * tmp14
    tmp16 = tmp11 + tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp8, tmp16, tmp17)
    tmp19 = tl.load(in_ptr1 + (x2), tmp5 & xmask, other=0.0)
    tmp20 = tmp19 * tmp10
    tmp21 = tl.where(tmp7, tmp18, tmp20)
    tmp22 = (-2) + x0
    tmp23 = tmp22 >= tmp6
    tmp24 = tmp23 & tmp5
    tmp25 = tl.load(in_ptr1 + ((-2) + x2), tmp24 & xmask, other=0.0)
    tmp26 = tmp25 * tmp10
    tmp27 = tl.load(in_ptr1 + ((-3) + x2), tmp24 & xmask, other=0.0)
    tmp28 = tmp27 * tmp10
    tmp29 = tmp28 * tmp14
    tmp30 = tmp26 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp24, tmp30, tmp31)
    tmp33 = tl.load(in_ptr1 + ((-2) + x2), tmp5 & xmask, other=0.0)
    tmp34 = tmp33 * tmp10
    tmp35 = tl.where(tmp23, tmp32, tmp34)
    tmp36 = 0.9025
    tmp37 = tmp35 * tmp36
    tmp38 = tmp21 + tmp37
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp5, tmp38, tmp39)
    tmp41 = tl.load(in_ptr1 + (x2), tmp7 & xmask, other=0.0)
    tmp42 = tmp41 * tmp10
    tmp43 = tl.load(in_ptr1 + ((-1) + x2), tmp7 & xmask, other=0.0)
    tmp44 = tmp43 * tmp10
    tmp45 = tmp44 * tmp14
    tmp46 = tmp42 + tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp7, tmp46, tmp47)
    tmp50 = tmp49 * tmp10
    tmp51 = tl.where(tmp7, tmp48, tmp50)
    tmp52 = tl.where(tmp5, tmp40, tmp51)
    tmp53 = tl.where(tmp2, tmp3, tmp52)
    tl.store(out_ptr0 + (x2), tmp53, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\q2\cq2vdjifobovsdloqgcvkjhgmqc6afwwllaj7vtfkdrvwkitylgb.py
# Topologically Sorted Source Nodes: [mul_6, add_5], Original ATen: [aten.mul, aten.add]
# Source node to ATen node mapping:
#   add_5 => add_7
#   mul_6 => mul_8
# Graph fragment:
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_127, 0.19371148445850112), kwargs = {})
#   %add_7 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_130, %mul_8), kwargs = {})
triton_poi_fused_add_mul_6 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[256], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 18, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 100
    x1 = (xindex // 100)
    x2 = xindex
    tmp37 = tl.load(in_ptr0 + (32 + x0 + (132*x1)), xmask)
    tmp73 = tl.load(in_ptr0 + (x0 + (132*x1)), xmask)
    tmp0 = 32 + x0
    tmp1 = tl.full([1], 16, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 8, tl.int64)
    tmp4 = tmp0 >= tmp3
    tmp5 = tmp4 & tmp2
    tmp6 = tl.load(in_ptr0 + (32 + x0 + (132*x1)), tmp5 & xmask, other=0.0)
    tmp7 = tl.load(in_ptr0 + (24 + x0 + (132*x1)), tmp5 & xmask, other=0.0)
    tmp8 = 0.6634204312890625
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp5, tmp10, tmp11)
    tmp13 = tl.load(in_ptr0 + (32 + x0 + (132*x1)), tmp2 & xmask, other=0.0)
    tmp14 = tl.where(tmp4, tmp12, tmp13)
    tmp15 = 16 + x0
    tmp16 = tmp15 >= tmp3
    tmp17 = tmp16 & tmp2
    tmp18 = tl.load(in_ptr0 + (16 + x0 + (132*x1)), tmp17 & xmask, other=0.0)
    tmp19 = tl.load(in_ptr0 + (8 + x0 + (132*x1)), tmp17 & xmask, other=0.0)
    tmp20 = tmp19 * tmp8
    tmp21 = tmp18 + tmp20
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp17, tmp21, tmp22)
    tmp24 = tl.load(in_ptr0 + (16 + x0 + (132*x1)), tmp2 & xmask, other=0.0)
    tmp25 = tl.where(tmp16, tmp23, tmp24)
    tmp26 = 0.44012666865176564
    tmp27 = tmp25 * tmp26
    tmp28 = tmp14 + tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp2, tmp28, tmp29)
    tmp31 = tl.load(in_ptr0 + (32 + x0 + (132*x1)), tmp4 & xmask, other=0.0)
    tmp32 = tl.load(in_ptr0 + (24 + x0 + (132*x1)), tmp4 & xmask, other=0.0)
    tmp33 = tmp32 * tmp8
    tmp34 = tmp31 + tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp4, tmp34, tmp35)
    tmp38 = tl.where(tmp4, tmp36, tmp37)
    tmp39 = tl.where(tmp2, tmp30, tmp38)
    tmp40 = x0
    tmp41 = tmp40 >= tmp1
    tmp42 = tmp40 >= tmp3
    tmp43 = tmp42 & tmp41
    tmp44 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp43 & xmask, other=0.0)
    tmp45 = tl.load(in_ptr0 + ((-8) + x0 + (132*x1)), tmp43 & xmask, other=0.0)
    tmp46 = tmp45 * tmp8
    tmp47 = tmp44 + tmp46
    tmp48 = tl.full(tmp47.shape, 0.0, tmp47.dtype)
    tmp49 = tl.where(tmp43, tmp47, tmp48)
    tmp50 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp41 & xmask, other=0.0)
    tmp51 = tl.where(tmp42, tmp49, tmp50)
    tmp52 = (-16) + x0
    tmp53 = tmp52 >= tmp3
    tmp54 = tmp53 & tmp41
    tmp55 = tl.load(in_ptr0 + ((-16) + x0 + (132*x1)), tmp54 & xmask, other=0.0)
    tmp56 = tl.load(in_ptr0 + ((-24) + x0 + (132*x1)), tmp54 & xmask, other=0.0)
    tmp57 = tmp56 * tmp8
    tmp58 = tmp55 + tmp57
    tmp59 = tl.full(tmp58.shape, 0.0, tmp58.dtype)
    tmp60 = tl.where(tmp54, tmp58, tmp59)
    tmp61 = tl.load(in_ptr0 + ((-16) + x0 + (132*x1)), tmp41 & xmask, other=0.0)
    tmp62 = tl.where(tmp53, tmp60, tmp61)
    tmp63 = tmp62 * tmp26
    tmp64 = tmp51 + tmp63
    tmp65 = tl.full(tmp64.shape, 0.0, tmp64.dtype)
    tmp66 = tl.where(tmp41, tmp64, tmp65)
    tmp67 = tl.load(in_ptr0 + (x0 + (132*x1)), tmp42 & xmask, other=0.0)
    tmp68 = tl.load(in_ptr0 + ((-8) + x0 + (132*x1)), tmp42 & xmask, other=0.0)
    tmp69 = tmp68 * tmp8
    tmp70 = tmp67 + tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp42, tmp70, tmp71)
    tmp74 = tl.where(tmp42, tmp72, tmp73)
    tmp75 = tl.where(tmp41, tmp66, tmp74)
    tmp76 = 0.19371148445850112
    tmp77 = tmp75 * tmp76
    tmp78 = tmp39 + tmp77
    tl.store(out_ptr0 + (x2), tmp78, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\j3\cj3gqglhh56vjmoe55b6ntjwi3vdehfzj2lrrajaao7aynrppqaq.py
# Topologically Sorted Source Nodes: [mul_4, add_3, setitem_4, mul_5, add_4, setitem_5, setitem_6], Original ATen: [aten.mul, aten.add, aten.copy]
# Source node to ATen node mapping:
#   add_3 => add_5
#   add_4 => add_6
#   mul_4 => mul_6
#   mul_5 => mul_7
#   setitem_4 => copy_4
#   setitem_5 => copy_5
#   setitem_6 => copy_6
# Graph fragment:
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_81, 0.6634204312890625), kwargs = {})
#   %add_5 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_84, %mul_6), kwargs = {})
#   %copy_4 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_90, %add_5), kwargs = {})
#   %slice_scatter_default_4 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_3, %copy_4, 1, 8, 9223372036854775807), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_104, 0.44012666865176564), kwargs = {})
#   %add_6 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_107, %mul_7), kwargs = {})
#   %copy_5 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_113, %add_6), kwargs = {})
#   %slice_scatter_default_5 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_4, %copy_5, 1, 16, 9223372036854775807), kwargs = {})
#   %copy_6 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_136, %add_7), kwargs = {})
#   %slice_scatter_default_6 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_5, %copy_6, 1, 32, 9223372036854775807), kwargs = {})
triton_poi_fused_add_copy_mul_7 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_copy_mul_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 132
    x1 = (xindex // 132)
    x2 = xindex
    tmp40 = tl.load(in_ptr1 + (x2), xmask)
    tmp0 = x0
    tmp1 = tl.full([1], 32, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + ((-32) + x0 + (100*x1)), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 16, tl.int64)
    tmp5 = tmp0 >= tmp4
    tmp6 = tl.full([1], 8, tl.int64)
    tmp7 = tmp0 >= tmp6
    tmp8 = tmp7 & tmp5
    tmp9 = tl.load(in_ptr1 + (x2), tmp8 & xmask, other=0.0)
    tmp10 = tl.load(in_ptr1 + ((-8) + x2), tmp8 & xmask, other=0.0)
    tmp11 = 0.6634204312890625
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.load(in_ptr1 + (x2), tmp5 & xmask, other=0.0)
    tmp17 = tl.where(tmp7, tmp15, tmp16)
    tmp18 = (-16) + x0
    tmp19 = tmp18 >= tmp6
    tmp20 = tmp19 & tmp5
    tmp21 = tl.load(in_ptr1 + ((-16) + x2), tmp20 & xmask, other=0.0)
    tmp22 = tl.load(in_ptr1 + ((-24) + x2), tmp20 & xmask, other=0.0)
    tmp23 = tmp22 * tmp11
    tmp24 = tmp21 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp20, tmp24, tmp25)
    tmp27 = tl.load(in_ptr1 + ((-16) + x2), tmp5 & xmask, other=0.0)
    tmp28 = tl.where(tmp19, tmp26, tmp27)
    tmp29 = 0.44012666865176564
    tmp30 = tmp28 * tmp29
    tmp31 = tmp17 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp5, tmp31, tmp32)
    tmp34 = tl.load(in_ptr1 + (x2), tmp7 & xmask, other=0.0)
    tmp35 = tl.load(in_ptr1 + ((-8) + x2), tmp7 & xmask, other=0.0)
    tmp36 = tmp35 * tmp11
    tmp37 = tmp34 + tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp7, tmp37, tmp38)
    tmp41 = tl.where(tmp7, tmp39, tmp40)
    tmp42 = tl.where(tmp5, tmp33, tmp41)
    tmp43 = tl.where(tmp2, tmp3, tmp42)
    tl.store(out_ptr0 + (x2), tmp43, xmask)
''', device_str='cuda')


# kernel path: C:\Users\antma\AppData\Local\Temp\torchinductor_antma\qm\cqmpwiyuzsvehkmvnqpfkhsx3sfcfjxwqymdt7yocafrscbm57xq.py
# Topologically Sorted Source Nodes: [mul_7, add_6, setitem_7, mul_8, add_7, setitem_8, g, mul_9, G_seq], Original ATen: [aten.mul, aten.add, aten.copy, aten.sub, aten.sigmoid]
# Source node to ATen node mapping:
#   G_seq => sigmoid
#   add_6 => add_8
#   add_7 => add_9
#   g => sub_3
#   mul_7 => mul_9
#   mul_8 => mul_10
#   mul_9 => mul_11
#   setitem_7 => copy_7
#   setitem_8 => copy_8
# Graph fragment:
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_150, 0.037524139211116116), kwargs = {})
#   %add_8 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_153, %mul_9), kwargs = {})
#   %copy_7 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_159, %add_8), kwargs = {})
#   %slice_scatter_default_7 : [num_users=5] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_6, %copy_7, 1, 64, 9223372036854775807), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_173, 0.001408061023535222), kwargs = {})
#   %add_9 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_176, %mul_10), kwargs = {})
#   %copy_8 : [num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%slice_182, %add_9), kwargs = {})
#   %slice_scatter_default_8 : [num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_7, %copy_8, 1, 128, 9223372036854775807), kwargs = {})
#   %sub_3 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_scatter_default, %slice_scatter_default_8), kwargs = {})
#   %mul_11 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, 0.5), kwargs = {})
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%mul_11,), kwargs = {})
triton_poi_fused_add_copy_mul_sigmoid_sub_8 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.pointwise(
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, multi_processor_count=38), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_copy_mul_sigmoid_sub_8', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '79F7FB435E9DC51BDFFD72DD72B93392C955CEB434E9294CA2A758DF040F98FE', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 132
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp38 = tl.load(in_ptr1 + (x2), xmask)
    tmp1 = x0
    tmp2 = tl.full([1], 128, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 64, tl.int64)
    tmp5 = tmp1 >= tmp4
    tmp6 = tmp5 & tmp3
    tmp7 = tl.load(in_ptr1 + (x2), tmp6 & xmask, other=0.0)
    tmp8 = tl.load(in_ptr1 + ((-64) + x2), tmp6 & xmask, other=0.0)
    tmp9 = 0.037524139211116116
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 + tmp10
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tl.load(in_ptr1 + (x2), tmp3 & xmask, other=0.0)
    tmp15 = tl.where(tmp5, tmp13, tmp14)
    tmp16 = (-128) + x0
    tmp17 = tmp16 >= tmp4
    tmp18 = tmp17 & tmp3
    tmp19 = tl.load(in_ptr1 + ((-128) + x2), tmp18 & xmask, other=0.0)
    tmp20 = tl.load(in_ptr1 + ((-192) + x2), tmp18 & xmask, other=0.0)
    tmp21 = tmp20 * tmp9
    tmp22 = tmp19 + tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp18, tmp22, tmp23)
    tmp25 = tl.load(in_ptr1 + ((-128) + x2), tmp3 & xmask, other=0.0)
    tmp26 = tl.where(tmp17, tmp24, tmp25)
    tmp27 = 0.001408061023535222
    tmp28 = tmp26 * tmp27
    tmp29 = tmp15 + tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp3, tmp29, tmp30)
    tmp32 = tl.load(in_ptr1 + (x2), tmp5 & xmask, other=0.0)
    tmp33 = tl.load(in_ptr1 + ((-64) + x2), tmp5 & xmask, other=0.0)
    tmp34 = tmp33 * tmp9
    tmp35 = tmp32 + tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp5, tmp35, tmp36)
    tmp39 = tl.where(tmp5, tmp37, tmp38)
    tmp40 = tl.where(tmp3, tmp31, tmp39)
    tmp41 = tmp0 - tmp40
    tmp42 = 0.5
    tmp43 = tmp41 * tmp42
    tmp44 = tl.sigmoid(tmp43)
    tl.store(out_ptr0 + (x2), tmp44, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1 = args
    args.clear()
    assert_size_stride(arg0_1, (2, 132, 256), (33792, 256, 1))
    assert_size_stride(arg1_1, (256, ), (1, ))
    assert_size_stride(arg2_1, (256, ), (1, ))
    assert_size_stride(arg3_1, (4096, 256), (256, 1))
    assert_size_stride(arg4_1, (2, 132), (132, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf3 = empty_strided_cuda((2, 132, 256), (33792, 256, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [s_g, gate_logits], Original ATen: [aten.native_layer_norm, aten._to_copy]
        stream0 = get_raw_stream(0)
        triton_per_fused__to_copy_native_layer_norm_0.run(arg0_1, arg1_1, arg2_1, buf3, 264, 256, grid=grid(264), stream=stream0)
        del arg0_1
        del arg1_1
        del arg2_1
        buf4 = empty_strided_cuda((4096, 256), (256, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [gate_logits], Original ATen: [aten._to_copy]
        triton_poi_fused__to_copy_1.run(arg3_1, buf4, 1048576, grid=grid(1048576), stream=stream0)
        del arg3_1
        buf5 = empty_strided_cuda((264, 4096), (4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [gate_logits], Original ATen: [aten.mm]
        extern_kernels.mm(reinterpret_tensor(buf3, (264, 256), (256, 1), 0), reinterpret_tensor(buf4, (256, 4096), (1, 256), 0), out=buf5)
        del buf3
        del buf4
        buf6 = empty_strided_cuda((2, 132, 1), (132, 1, 264), torch.float32)
        buf7 = empty_strided_cuda((2, 132, 1), (132, 1, 264), torch.float32)
        # Topologically Sorted Source Nodes: [logp], Original ATen: [aten._to_copy, aten._log_softmax]
        triton_red_fused__log_softmax__to_copy_2.run(buf5, buf6, buf7, 264, 4096, grid=grid(264), stream=stream0)
        buf8 = empty_strided_cuda((2, 132, 1), (132, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [delta_seq, delta, setitem], Original ATen: [aten.zeros, aten.neg, aten.copy]
        triton_poi_fused_copy_neg_zeros_3.run(arg4_1, buf5, buf6, buf7, buf8, 264, grid=grid(264), stream=stream0)
        del arg4_1
        del buf5
        buf9 = empty_strided_cuda((2, 128, 1), (128, 1, 256), torch.float32)
        buf10 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [mul_3, add_2], Original ATen: [aten.mul, aten.add]
        triton_poi_fused_add_mul_4.run(buf10, buf8, 256, grid=grid(256), stream=stream0)
        buf11 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [y, mul_1, add, setitem_1, mul_2, add_1, setitem_2, setitem_3], Original ATen: [aten.mul, aten.add, aten.copy]
        triton_poi_fused_add_copy_mul_5.run(buf10, buf8, buf11, 264, grid=grid(264), stream=stream0)
        del buf10
        buf12 = empty_strided_cuda((2, 100, 1), (100, 1, 200), torch.float32)
        # Topologically Sorted Source Nodes: [mul_6, add_5], Original ATen: [aten.mul, aten.add]
        triton_poi_fused_add_mul_6.run(buf11, buf12, 200, grid=grid(200), stream=stream0)
        buf13 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [mul_4, add_3, setitem_4, mul_5, add_4, setitem_5, setitem_6], Original ATen: [aten.mul, aten.add, aten.copy]
        triton_poi_fused_add_copy_mul_7.run(buf12, buf11, buf13, 264, grid=grid(264), stream=stream0)
        del buf12
        buf14 = reinterpret_tensor(buf11, (2, 132, 1), (132, 1, 1), 0); del buf11  # reuse
        # Topologically Sorted Source Nodes: [mul_7, add_6, setitem_7, mul_8, add_7, setitem_8, g, mul_9, G_seq], Original ATen: [aten.mul, aten.add, aten.copy, aten.sub, aten.sigmoid]
        triton_poi_fused_add_copy_mul_sigmoid_sub_8.run(buf8, buf13, buf14, 264, grid=grid(264), stream=stream0)
        del buf13
    return (buf14, buf8, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((2, 132, 256), (33792, 256, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((4096, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((2, 132), (132, 1), device='cuda:0', dtype=torch.int64)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
