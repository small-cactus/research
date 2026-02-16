
import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims

import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config






isolate_fails_code_str = None



# torch version: 2.5.1+cu121
# torch cuda version: 12.1
# torch git version: a8d6afb511a69687bbb2b7e88a3cf67917e1697e


# CUDA Info: 
# nvcc not found
# GPU Hardware Info: 
# NVIDIA GeForce RTX 3060 Ti : 1 


from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, primals_2, primals_4, primals_8, div, add, sigmoid, clamp_min_5, div_2, add_8, sigmoid_1, add_13, exp_3, clamp_min_10, div_4, add_16, sigmoid_2, add_21, exp_5, clamp_min_15, div_6, add_24, sigmoid_3, add_29, exp_7, clamp_min_20, div_8, add_32, sigmoid_4, add_37, exp_9, clamp_min_25, div_10, add_40, sigmoid_5, add_45, exp_11, clamp_min_30, div_12, add_48, sigmoid_6, add_53, exp_13, clamp_min_35, div_14, add_56, sigmoid_7, add_61, exp_15, clamp_min_40, div_16, add_64, sigmoid_8, add_69, exp_17, clamp_min_45, div_18, add_72, sigmoid_9, add_77, exp_19, clamp_min_50, div_20, add_80, sigmoid_10, add_85, exp_21, clamp_min_55, div_22, add_88, sigmoid_11, add_93, exp_23, clamp_min_60, div_24, add_96, sigmoid_12, add_101, exp_25, clamp_min_65, div_26, add_104, sigmoid_13, add_109, exp_27, clamp_min_70, div_28, add_112, sigmoid_14, add_117, exp_29, clamp_min_75, div_30, add_120, sigmoid_15, add_125, exp_31, clamp_min_80, div_32, add_128, sigmoid_16, add_133, exp_33, clamp_min_85, div_34, add_136, sigmoid_17, add_141, exp_35, clamp_min_90, div_36, add_144, sigmoid_18, add_149, exp_37, clamp_min_95, div_38, add_152, sigmoid_19, add_157, exp_39, clamp_min_100, div_40, add_160, sigmoid_20, add_165, exp_41, clamp_min_105, div_42, add_168, sigmoid_21, add_173, exp_43, clamp_min_110, div_44, add_176, sigmoid_22, add_181, exp_45, clamp_min_115, div_46, add_184, sigmoid_23, add_189, exp_47, clamp_min_120, div_48, add_192, sigmoid_24, add_197, exp_49, clamp_min_125, div_50, add_200, sigmoid_25, add_205, exp_51, clamp_min_130, div_52, add_208, sigmoid_26, add_213, exp_53, clamp_min_135, div_54, add_216, sigmoid_27, add_221, exp_55, clamp_min_140, div_56, add_224, sigmoid_28, add_229, exp_57, clamp_min_145, div_58, add_232, sigmoid_29, add_237, exp_59, clamp_min_150, div_60, add_240, sigmoid_30, add_245, exp_61, clamp_min_155, div_62, add_248, sigmoid_31, add_253, exp_63, clamp_min_160, div_64, add_256, sigmoid_32, add_261, exp_65, clamp_min_165, div_66, add_264, sigmoid_33, add_269, exp_67, clamp_min_170, div_68, add_272, sigmoid_34, add_277, exp_69, clamp_min_175, div_70, add_280, sigmoid_35, add_285, exp_71, clamp_min_180, div_72, add_288, sigmoid_36, add_293, exp_73, clamp_min_185, div_74, add_296, sigmoid_37, add_301, exp_75, clamp_min_190, div_76, add_304, sigmoid_38, add_309, exp_77, clamp_min_195, div_78, add_312, sigmoid_39, add_317, exp_79, clamp_min_200, div_80, add_320, sigmoid_40, add_325, exp_81, clamp_min_205, div_82, add_328, sigmoid_41, add_333, exp_83, clamp_min_210, div_84, add_336, sigmoid_42, add_341, exp_85, clamp_min_215, div_86, add_344, sigmoid_43, add_349, exp_87, clamp_min_220, div_88, add_352, sigmoid_44, add_357, exp_89, clamp_min_225, div_90, add_360, sigmoid_45, add_365, exp_91, clamp_min_230, div_92, add_368, sigmoid_46, add_373, exp_93, clamp_min_235, div_94, add_376, sigmoid_47, add_381, exp_95, clamp_min_240, div_96, add_384, sigmoid_48, add_389, exp_97, clamp_min_245, div_98, add_392, sigmoid_49, add_397, exp_99, clamp_min_250, div_100, add_400, sigmoid_50, add_405, exp_101, clamp_min_255, div_102, add_408, sigmoid_51, add_413, exp_103, clamp_min_260, div_104, add_416, sigmoid_52, add_421, exp_105, clamp_min_265, div_106, add_424, sigmoid_53, add_429, exp_107, clamp_min_270, div_108, add_432, sigmoid_54, add_437, exp_109, clamp_min_275, div_110, add_440, sigmoid_55, add_445, exp_111, clamp_min_280, div_112, add_448, sigmoid_56, add_453, exp_113, clamp_min_285, div_114, add_456, sigmoid_57, add_461, exp_115, clamp_min_290, div_116, add_464, sigmoid_58, add_469, exp_117, clamp_min_295, div_118, add_472, sigmoid_59, add_477, exp_119, clamp_min_300, div_120, add_480, sigmoid_60, add_485, exp_121, clamp_min_305, div_122, add_488, sigmoid_61, add_493, exp_123, clamp_min_310, div_124, add_496, sigmoid_62, add_501, exp_125, clamp_min_315, div_126, add_504, sigmoid_63, add_509, exp_127, logical_and, ge_3, logical_and_1, ge_8, logical_and_2, ge_13, logical_and_3, ge_18, logical_and_4, ge_23, logical_and_5, ge_28, logical_and_6, ge_33, logical_and_7, ge_38, logical_and_8, ge_43, logical_and_9, ge_48, logical_and_10, ge_53, logical_and_11, ge_58, logical_and_12, ge_63, logical_and_13, ge_68, logical_and_14, ge_73, logical_and_15, ge_78, logical_and_16, ge_83, logical_and_17, ge_88, logical_and_18, ge_93, logical_and_19, ge_98, logical_and_20, ge_103, logical_and_21, ge_108, logical_and_22, ge_113, logical_and_23, ge_118, logical_and_24, ge_123, logical_and_25, ge_128, logical_and_26, ge_133, logical_and_27, ge_138, logical_and_28, ge_143, logical_and_29, ge_148, logical_and_30, ge_153, logical_and_31, ge_158, logical_and_32, ge_163, logical_and_33, ge_168, logical_and_34, ge_173, logical_and_35, ge_178, logical_and_36, ge_183, logical_and_37, ge_188, logical_and_38, ge_193, logical_and_39, ge_198, logical_and_40, ge_203, logical_and_41, ge_208, logical_and_42, ge_213, logical_and_43, ge_218, logical_and_44, ge_223, logical_and_45, ge_228, logical_and_46, ge_233, logical_and_47, ge_238, logical_and_48, ge_243, logical_and_49, ge_248, logical_and_50, ge_253, logical_and_51, ge_258, logical_and_52, ge_263, logical_and_53, ge_268, logical_and_54, ge_273, logical_and_55, ge_278, logical_and_56, ge_283, logical_and_57, ge_288, logical_and_58, ge_293, logical_and_59, ge_298, logical_and_60, ge_303, logical_and_61, ge_308, logical_and_62, ge_313, ge_318, tangents_1, tangents_2, tangents_3, tangents_4, tangents_5, tangents_6, tangents_7, tangents_8, tangents_9, tangents_10, tangents_11, tangents_12, tangents_13, tangents_14):
        slice_8618 = torch.ops.aten.slice.Tensor(tangents_9, 1, 63, 64)
        clone = torch.ops.aten.clone.default(slice_8618, memory_format = torch.contiguous_format)
        full_default = torch.ops.aten.full.default([2, 1, 1], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        copy_577 = torch.ops.aten.copy.default(slice_8618, full_default);  slice_8618 = None
        slice_scatter_1729 = torch.ops.aten.slice_scatter.default(tangents_9, copy_577, 1, 63, 64);  tangents_9 = copy_577 = None
        add_512 = torch.ops.aten.add.Tensor(tangents_14, clone);  tangents_14 = clone = None
        slice_8629 = torch.ops.aten.slice.Tensor(tangents_8, 1, 63, 64)
        clone_1 = torch.ops.aten.clone.default(slice_8629, memory_format = torch.contiguous_format)
        copy_579 = torch.ops.aten.copy.default(slice_8629, full_default);  slice_8629 = None
        slice_scatter_1732 = torch.ops.aten.slice_scatter.default(tangents_8, copy_579, 1, 63, 64);  tangents_8 = copy_579 = None
        add_513 = torch.ops.aten.add.Tensor(tangents_13, clone_1);  tangents_13 = clone_1 = None
        slice_8640 = torch.ops.aten.slice.Tensor(tangents_7, 1, 63, 64)
        clone_2 = torch.ops.aten.clone.default(slice_8640, memory_format = torch.contiguous_format)
        copy_581 = torch.ops.aten.copy.default(slice_8640, full_default);  slice_8640 = None
        slice_scatter_1735 = torch.ops.aten.slice_scatter.default(tangents_7, copy_581, 1, 63, 64);  tangents_7 = copy_581 = None
        add_514 = torch.ops.aten.add.Tensor(tangents_12, clone_2);  tangents_12 = clone_2 = None
        slice_8651 = torch.ops.aten.slice.Tensor(tangents_6, 1, 63, 64)
        clone_3 = torch.ops.aten.clone.default(slice_8651, memory_format = torch.contiguous_format)
        copy_583 = torch.ops.aten.copy.default(slice_8651, full_default);  slice_8651 = None
        slice_scatter_1738 = torch.ops.aten.slice_scatter.default(tangents_6, copy_583, 1, 63, 64);  tangents_6 = copy_583 = None
        add_515 = torch.ops.aten.add.Tensor(tangents_11, clone_3);  tangents_11 = clone_3 = None
        slice_8662 = torch.ops.aten.slice.Tensor(tangents_5, 1, 63, 64)
        clone_4 = torch.ops.aten.clone.default(slice_8662, memory_format = torch.contiguous_format)
        copy_585 = torch.ops.aten.copy.default(slice_8662, full_default);  slice_8662 = None
        slice_scatter_1741 = torch.ops.aten.slice_scatter.default(tangents_5, copy_585, 1, 63, 64);  tangents_5 = copy_585 = None
        slice_8673 = torch.ops.aten.slice.Tensor(tangents_4, 1, 63, 64)
        clone_5 = torch.ops.aten.clone.default(slice_8673, memory_format = torch.contiguous_format)
        copy_587 = torch.ops.aten.copy.default(slice_8673, full_default);  slice_8673 = None
        slice_scatter_1744 = torch.ops.aten.slice_scatter.default(tangents_4, copy_587, 1, 63, 64);  tangents_4 = copy_587 = None
        slice_8684 = torch.ops.aten.slice.Tensor(tangents_3, 1, 63, 64)
        clone_6 = torch.ops.aten.clone.default(slice_8684, memory_format = torch.contiguous_format)
        copy_589 = torch.ops.aten.copy.default(slice_8684, full_default);  slice_8684 = None
        slice_scatter_1747 = torch.ops.aten.slice_scatter.default(tangents_3, copy_589, 1, 63, 64);  tangents_3 = copy_589 = None
        slice_8695 = torch.ops.aten.slice.Tensor(tangents_2, 1, 63, 64)
        clone_7 = torch.ops.aten.clone.default(slice_8695, memory_format = torch.contiguous_format)
        copy_591 = torch.ops.aten.copy.default(slice_8695, full_default);  slice_8695 = None
        slice_scatter_1750 = torch.ops.aten.slice_scatter.default(tangents_2, copy_591, 1, 63, 64);  tangents_2 = copy_591 = None
        slice_8706 = torch.ops.aten.slice.Tensor(tangents_1, 1, 63, 64)
        clone_8 = torch.ops.aten.clone.default(slice_8706, memory_format = torch.contiguous_format)
        copy_593 = torch.ops.aten.copy.default(slice_8706, full_default);  slice_8706 = None
        slice_scatter_1753 = torch.ops.aten.slice_scatter.default(tangents_1, copy_593, 1, 63, 64);  tangents_1 = copy_593 = None
        full_default_9 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        add_510 = torch.ops.aten.add.Tensor(add_509, clamp_min_315)
        clamp_min_317 = torch.ops.aten.clamp_min.default(add_510, 1e-06)
        div_127 = torch.ops.aten.div.Tensor(add_509, clamp_min_317)
        sub_255 = torch.ops.aten.sub.Tensor(1.0, div_127)
        mul_895 = torch.ops.aten.mul.Tensor(sub_255, add_509)
        ge = torch.ops.aten.ge.Scalar(mul_895, 1e-06);  mul_895 = None
        where = torch.ops.aten.where.self(ge, add_515, full_default_9);  ge = add_515 = None
        mul_896 = torch.ops.aten.mul.Tensor(where, sub_255);  sub_255 = None
        mul_897 = torch.ops.aten.mul.Tensor(where, add_509);  where = add_509 = None
        neg = torch.ops.aten.neg.default(mul_897);  mul_897 = None
        add_516 = torch.ops.aten.add.Tensor(clone_8, neg);  clone_8 = neg = None
        mul_898 = torch.ops.aten.mul.Tensor(clone_4, exp_127);  clone_4 = exp_127 = None
        add_517 = torch.ops.aten.add.Tensor(tangents_10, mul_898);  tangents_10 = mul_898 = None
        where_1 = torch.ops.aten.where.self(logical_and, add_517, full_default_9);  logical_and = add_517 = None
        mul_899 = torch.ops.aten.mul.Tensor(where_1, 0.02)
        slice_8486 = torch.ops.aten.slice.Tensor(primals_4, 1, 63, 64)
        mul_892 = torch.ops.aten.mul.Tensor(add_504, slice_8486);  add_504 = None
        mul_900 = torch.ops.aten.mul.Tensor(mul_899, mul_892);  mul_892 = None
        sub_252 = torch.ops.aten.sub.Tensor(div_126, 1.0)
        mul_901 = torch.ops.aten.mul.Tensor(mul_899, sub_252);  mul_899 = None
        mul_902 = torch.ops.aten.mul.Tensor(mul_901, slice_8486);  mul_901 = slice_8486 = None
        add_518 = torch.ops.aten.add.Tensor(add_512, mul_902);  add_512 = mul_902 = None
        div_129 = torch.ops.aten.div.Tensor(div_127, clamp_min_317);  div_127 = None
        neg_1 = torch.ops.aten.neg.default(add_516)
        mul_903 = torch.ops.aten.mul.Tensor(neg_1, div_129);  neg_1 = div_129 = None
        div_130 = torch.ops.aten.div.Tensor(add_516, clamp_min_317);  add_516 = clamp_min_317 = None
        add_519 = torch.ops.aten.add.Tensor(mul_896, div_130);  mul_896 = div_130 = None
        ge_2 = torch.ops.aten.ge.Scalar(add_510, 1e-06);  add_510 = None
        where_2 = torch.ops.aten.where.self(ge_2, mul_903, full_default_9);  ge_2 = mul_903 = None
        add_520 = torch.ops.aten.add.Tensor(add_519, where_2);  add_519 = None
        add_521 = torch.ops.aten.add.Tensor(clone_5, where_2);  clone_5 = where_2 = None
        mul_904 = torch.ops.aten.mul.Tensor(add_520, 0.25)
        add_522 = torch.ops.aten.add.Tensor(clone_6, mul_904);  clone_6 = mul_904 = None
        sub_256 = torch.ops.aten.sub.Tensor(1, sigmoid_63)
        mul_905 = torch.ops.aten.mul.Tensor(sigmoid_63, sub_256);  sigmoid_63 = sub_256 = None
        mul_906 = torch.ops.aten.mul.Tensor(add_522, mul_905);  add_522 = mul_905 = None
        mul_907 = torch.ops.aten.mul.Tensor(mul_906, 2.0)
        add_523 = torch.ops.aten.add.Tensor(add_513, mul_907);  add_513 = mul_907 = None
        mul_908 = torch.ops.aten.mul.Tensor(mul_906, 4.0);  mul_906 = None
        add_524 = torch.ops.aten.add.Tensor(add_514, mul_908);  add_514 = mul_908 = None
        where_3 = torch.ops.aten.where.self(ge_3, add_523, full_default_9);  ge_3 = add_523 = None
        mul_909 = torch.ops.aten.mul.Tensor(where_3, 0.05)
        mul_910 = torch.ops.aten.mul.Tensor(mul_909, sub_252);  mul_909 = sub_252 = None
        add_525 = torch.ops.aten.add.Tensor(mul_900, mul_910);  mul_900 = None
        add_526 = torch.ops.aten.add.Tensor(add_525, mul_910);  add_525 = mul_910 = None
        mul_912 = torch.ops.aten.mul.Tensor(where_3, 0.95);  where_3 = None
        add_527 = torch.ops.aten.add.Tensor(clone_7, add_526);  clone_7 = add_526 = None
        mul_913 = torch.ops.aten.mul.Tensor(add_524, 0.05)
        add_528 = torch.ops.aten.add.Tensor(add_527, mul_913);  add_527 = mul_913 = None
        mul_914 = torch.ops.aten.mul.Tensor(add_524, 0.95);  add_524 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(add_518, torch.bfloat16)
        mul_915 = torch.ops.aten.mul.Tensor(convert_element_type, 0.05);  convert_element_type = None
        mul_916 = torch.ops.aten.mul.Tensor(add_518, 0.95);  add_518 = None
        div_132 = torch.ops.aten.div.Tensor(div_126, clamp_min_315);  div_126 = None
        neg_2 = torch.ops.aten.neg.default(add_528)
        mul_917 = torch.ops.aten.mul.Tensor(neg_2, div_132);  neg_2 = div_132 = None
        div_133 = torch.ops.aten.div.Tensor(add_528, clamp_min_315);  add_528 = clamp_min_315 = None
        add_529 = torch.ops.aten.add.Tensor(add_521, mul_917);  add_521 = mul_917 = None
        full_default_14 = torch.ops.aten.full.default([2, 64, 1], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter_1756 = torch.ops.aten.slice_scatter.default(full_default_14, mul_915, 1, 63, 64);  mul_915 = None
        full_default_17 = torch.ops.aten.full.default([2, 64, 1], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter_1759 = torch.ops.aten.slice_scatter.default(full_default_17, div_133, 1, 63, 64);  div_133 = None
        ge_4 = torch.ops.aten.ge.Scalar(exp_125, 1e-06)
        where_4 = torch.ops.aten.where.self(ge_4, add_529, full_default_9);  ge_4 = add_529 = None
        mul_918 = torch.ops.aten.mul.Tensor(where_4, exp_125);  where_4 = None
        add_530 = torch.ops.aten.add.Tensor(where_1, mul_918);  where_1 = mul_918 = None
        slice_8717 = torch.ops.aten.slice.Tensor(slice_scatter_1729, 1, 62, 63)
        clone_9 = torch.ops.aten.clone.default(slice_8717, memory_format = torch.contiguous_format)
        copy_595 = torch.ops.aten.copy.default(slice_8717, full_default);  slice_8717 = None
        slice_scatter_1762 = torch.ops.aten.slice_scatter.default(slice_scatter_1729, copy_595, 1, 62, 63);  slice_scatter_1729 = copy_595 = None
        add_531 = torch.ops.aten.add.Tensor(mul_916, clone_9);  mul_916 = clone_9 = None
        slice_8728 = torch.ops.aten.slice.Tensor(slice_scatter_1732, 1, 62, 63)
        clone_10 = torch.ops.aten.clone.default(slice_8728, memory_format = torch.contiguous_format)
        copy_597 = torch.ops.aten.copy.default(slice_8728, full_default);  slice_8728 = None
        slice_scatter_1765 = torch.ops.aten.slice_scatter.default(slice_scatter_1732, copy_597, 1, 62, 63);  slice_scatter_1732 = copy_597 = None
        add_532 = torch.ops.aten.add.Tensor(mul_912, clone_10);  mul_912 = clone_10 = None
        slice_8739 = torch.ops.aten.slice.Tensor(slice_scatter_1735, 1, 62, 63)
        clone_11 = torch.ops.aten.clone.default(slice_8739, memory_format = torch.contiguous_format)
        copy_599 = torch.ops.aten.copy.default(slice_8739, full_default);  slice_8739 = None
        slice_scatter_1768 = torch.ops.aten.slice_scatter.default(slice_scatter_1735, copy_599, 1, 62, 63);  slice_scatter_1735 = copy_599 = None
        add_533 = torch.ops.aten.add.Tensor(mul_914, clone_11);  mul_914 = clone_11 = None
        slice_8750 = torch.ops.aten.slice.Tensor(slice_scatter_1738, 1, 62, 63)
        clone_12 = torch.ops.aten.clone.default(slice_8750, memory_format = torch.contiguous_format)
        copy_601 = torch.ops.aten.copy.default(slice_8750, full_default);  slice_8750 = None
        slice_scatter_1771 = torch.ops.aten.slice_scatter.default(slice_scatter_1738, copy_601, 1, 62, 63);  slice_scatter_1738 = copy_601 = None
        add_534 = torch.ops.aten.add.Tensor(add_520, clone_12);  add_520 = clone_12 = None
        slice_8761 = torch.ops.aten.slice.Tensor(slice_scatter_1741, 1, 62, 63)
        clone_13 = torch.ops.aten.clone.default(slice_8761, memory_format = torch.contiguous_format)
        copy_603 = torch.ops.aten.copy.default(slice_8761, full_default);  slice_8761 = None
        slice_scatter_1774 = torch.ops.aten.slice_scatter.default(slice_scatter_1741, copy_603, 1, 62, 63);  slice_scatter_1741 = copy_603 = None
        slice_8772 = torch.ops.aten.slice.Tensor(slice_scatter_1744, 1, 62, 63)
        clone_14 = torch.ops.aten.clone.default(slice_8772, memory_format = torch.contiguous_format)
        copy_605 = torch.ops.aten.copy.default(slice_8772, full_default);  slice_8772 = None
        slice_scatter_1777 = torch.ops.aten.slice_scatter.default(slice_scatter_1744, copy_605, 1, 62, 63);  slice_scatter_1744 = copy_605 = None
        slice_8783 = torch.ops.aten.slice.Tensor(slice_scatter_1747, 1, 62, 63)
        clone_15 = torch.ops.aten.clone.default(slice_8783, memory_format = torch.contiguous_format)
        copy_607 = torch.ops.aten.copy.default(slice_8783, full_default);  slice_8783 = None
        slice_scatter_1780 = torch.ops.aten.slice_scatter.default(slice_scatter_1747, copy_607, 1, 62, 63);  slice_scatter_1747 = copy_607 = None
        slice_8794 = torch.ops.aten.slice.Tensor(slice_scatter_1750, 1, 62, 63)
        clone_16 = torch.ops.aten.clone.default(slice_8794, memory_format = torch.contiguous_format)
        copy_609 = torch.ops.aten.copy.default(slice_8794, full_default);  slice_8794 = None
        slice_scatter_1783 = torch.ops.aten.slice_scatter.default(slice_scatter_1750, copy_609, 1, 62, 63);  slice_scatter_1750 = copy_609 = None
        slice_8805 = torch.ops.aten.slice.Tensor(slice_scatter_1753, 1, 62, 63)
        clone_17 = torch.ops.aten.clone.default(slice_8805, memory_format = torch.contiguous_format)
        copy_611 = torch.ops.aten.copy.default(slice_8805, full_default);  slice_8805 = None
        slice_scatter_1786 = torch.ops.aten.slice_scatter.default(slice_scatter_1753, copy_611, 1, 62, 63);  slice_scatter_1753 = copy_611 = None
        add_502 = torch.ops.aten.add.Tensor(add_501, clamp_min_310)
        clamp_min_312 = torch.ops.aten.clamp_min.default(add_502, 1e-06)
        div_125 = torch.ops.aten.div.Tensor(add_501, clamp_min_312)
        sub_251 = torch.ops.aten.sub.Tensor(1.0, div_125)
        mul_881 = torch.ops.aten.mul.Tensor(sub_251, add_501)
        ge_5 = torch.ops.aten.ge.Scalar(mul_881, 1e-06);  mul_881 = None
        where_5 = torch.ops.aten.where.self(ge_5, add_534, full_default_9);  ge_5 = add_534 = None
        mul_919 = torch.ops.aten.mul.Tensor(where_5, sub_251);  sub_251 = None
        mul_920 = torch.ops.aten.mul.Tensor(where_5, add_501);  where_5 = add_501 = None
        neg_3 = torch.ops.aten.neg.default(mul_920);  mul_920 = None
        add_535 = torch.ops.aten.add.Tensor(clone_17, neg_3);  clone_17 = neg_3 = None
        mul_921 = torch.ops.aten.mul.Tensor(clone_13, exp_125);  clone_13 = exp_125 = None
        add_536 = torch.ops.aten.add.Tensor(add_530, mul_921);  add_530 = mul_921 = None
        where_6 = torch.ops.aten.where.self(logical_and_1, add_536, full_default_9);  logical_and_1 = add_536 = None
        mul_922 = torch.ops.aten.mul.Tensor(where_6, 0.02)
        slice_8351 = torch.ops.aten.slice.Tensor(primals_4, 1, 62, 63)
        mul_878 = torch.ops.aten.mul.Tensor(add_496, slice_8351);  add_496 = None
        mul_923 = torch.ops.aten.mul.Tensor(mul_922, mul_878);  mul_878 = None
        sub_248 = torch.ops.aten.sub.Tensor(div_124, 1.0)
        mul_924 = torch.ops.aten.mul.Tensor(mul_922, sub_248);  mul_922 = None
        mul_925 = torch.ops.aten.mul.Tensor(mul_924, slice_8351);  mul_924 = slice_8351 = None
        add_537 = torch.ops.aten.add.Tensor(add_531, mul_925);  add_531 = mul_925 = None
        div_135 = torch.ops.aten.div.Tensor(div_125, clamp_min_312);  div_125 = None
        neg_4 = torch.ops.aten.neg.default(add_535)
        mul_926 = torch.ops.aten.mul.Tensor(neg_4, div_135);  neg_4 = div_135 = None
        div_136 = torch.ops.aten.div.Tensor(add_535, clamp_min_312);  add_535 = clamp_min_312 = None
        add_538 = torch.ops.aten.add.Tensor(mul_919, div_136);  mul_919 = div_136 = None
        ge_7 = torch.ops.aten.ge.Scalar(add_502, 1e-06);  add_502 = None
        where_7 = torch.ops.aten.where.self(ge_7, mul_926, full_default_9);  ge_7 = mul_926 = None
        add_539 = torch.ops.aten.add.Tensor(add_538, where_7);  add_538 = None
        add_540 = torch.ops.aten.add.Tensor(clone_14, where_7);  clone_14 = where_7 = None
        mul_927 = torch.ops.aten.mul.Tensor(add_539, 0.25)
        add_541 = torch.ops.aten.add.Tensor(clone_15, mul_927);  clone_15 = mul_927 = None
        sub_257 = torch.ops.aten.sub.Tensor(1, sigmoid_62)
        mul_928 = torch.ops.aten.mul.Tensor(sigmoid_62, sub_257);  sigmoid_62 = sub_257 = None
        mul_929 = torch.ops.aten.mul.Tensor(add_541, mul_928);  add_541 = mul_928 = None
        mul_930 = torch.ops.aten.mul.Tensor(mul_929, 2.0)
        add_542 = torch.ops.aten.add.Tensor(add_532, mul_930);  add_532 = mul_930 = None
        mul_931 = torch.ops.aten.mul.Tensor(mul_929, 4.0);  mul_929 = None
        add_543 = torch.ops.aten.add.Tensor(add_533, mul_931);  add_533 = mul_931 = None
        where_8 = torch.ops.aten.where.self(ge_8, add_542, full_default_9);  ge_8 = add_542 = None
        mul_932 = torch.ops.aten.mul.Tensor(where_8, 0.05)
        mul_933 = torch.ops.aten.mul.Tensor(mul_932, sub_248);  mul_932 = sub_248 = None
        add_544 = torch.ops.aten.add.Tensor(mul_923, mul_933);  mul_923 = None
        add_545 = torch.ops.aten.add.Tensor(add_544, mul_933);  add_544 = mul_933 = None
        mul_935 = torch.ops.aten.mul.Tensor(where_8, 0.95);  where_8 = None
        add_546 = torch.ops.aten.add.Tensor(clone_16, add_545);  clone_16 = add_545 = None
        mul_936 = torch.ops.aten.mul.Tensor(add_543, 0.05)
        add_547 = torch.ops.aten.add.Tensor(add_546, mul_936);  add_546 = mul_936 = None
        mul_937 = torch.ops.aten.mul.Tensor(add_543, 0.95);  add_543 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(add_537, torch.bfloat16)
        mul_938 = torch.ops.aten.mul.Tensor(convert_element_type_1, 0.05);  convert_element_type_1 = None
        mul_939 = torch.ops.aten.mul.Tensor(add_537, 0.95);  add_537 = None
        div_138 = torch.ops.aten.div.Tensor(div_124, clamp_min_310);  div_124 = None
        neg_5 = torch.ops.aten.neg.default(add_547)
        mul_940 = torch.ops.aten.mul.Tensor(neg_5, div_138);  neg_5 = div_138 = None
        div_139 = torch.ops.aten.div.Tensor(add_547, clamp_min_310);  add_547 = clamp_min_310 = None
        add_548 = torch.ops.aten.add.Tensor(add_540, mul_940);  add_540 = mul_940 = None
        slice_scatter_1789 = torch.ops.aten.slice_scatter.default(full_default_14, mul_938, 1, 62, 63);  mul_938 = None
        add_549 = torch.ops.aten.add.Tensor(slice_scatter_1756, slice_scatter_1789);  slice_scatter_1756 = slice_scatter_1789 = None
        slice_scatter_1792 = torch.ops.aten.slice_scatter.default(full_default_17, div_139, 1, 62, 63);  div_139 = None
        add_550 = torch.ops.aten.add.Tensor(slice_scatter_1759, slice_scatter_1792);  slice_scatter_1759 = slice_scatter_1792 = None
        ge_9 = torch.ops.aten.ge.Scalar(exp_123, 1e-06)
        where_9 = torch.ops.aten.where.self(ge_9, add_548, full_default_9);  ge_9 = add_548 = None
        mul_941 = torch.ops.aten.mul.Tensor(where_9, exp_123);  where_9 = None
        add_551 = torch.ops.aten.add.Tensor(where_6, mul_941);  where_6 = mul_941 = None
        slice_8816 = torch.ops.aten.slice.Tensor(slice_scatter_1762, 1, 61, 62)
        clone_18 = torch.ops.aten.clone.default(slice_8816, memory_format = torch.contiguous_format)
        copy_613 = torch.ops.aten.copy.default(slice_8816, full_default);  slice_8816 = None
        slice_scatter_1795 = torch.ops.aten.slice_scatter.default(slice_scatter_1762, copy_613, 1, 61, 62);  slice_scatter_1762 = copy_613 = None
        add_552 = torch.ops.aten.add.Tensor(mul_939, clone_18);  mul_939 = clone_18 = None
        slice_8827 = torch.ops.aten.slice.Tensor(slice_scatter_1765, 1, 61, 62)
        clone_19 = torch.ops.aten.clone.default(slice_8827, memory_format = torch.contiguous_format)
        copy_615 = torch.ops.aten.copy.default(slice_8827, full_default);  slice_8827 = None
        slice_scatter_1798 = torch.ops.aten.slice_scatter.default(slice_scatter_1765, copy_615, 1, 61, 62);  slice_scatter_1765 = copy_615 = None
        add_553 = torch.ops.aten.add.Tensor(mul_935, clone_19);  mul_935 = clone_19 = None
        slice_8838 = torch.ops.aten.slice.Tensor(slice_scatter_1768, 1, 61, 62)
        clone_20 = torch.ops.aten.clone.default(slice_8838, memory_format = torch.contiguous_format)
        copy_617 = torch.ops.aten.copy.default(slice_8838, full_default);  slice_8838 = None
        slice_scatter_1801 = torch.ops.aten.slice_scatter.default(slice_scatter_1768, copy_617, 1, 61, 62);  slice_scatter_1768 = copy_617 = None
        add_554 = torch.ops.aten.add.Tensor(mul_937, clone_20);  mul_937 = clone_20 = None
        slice_8849 = torch.ops.aten.slice.Tensor(slice_scatter_1771, 1, 61, 62)
        clone_21 = torch.ops.aten.clone.default(slice_8849, memory_format = torch.contiguous_format)
        copy_619 = torch.ops.aten.copy.default(slice_8849, full_default);  slice_8849 = None
        slice_scatter_1804 = torch.ops.aten.slice_scatter.default(slice_scatter_1771, copy_619, 1, 61, 62);  slice_scatter_1771 = copy_619 = None
        add_555 = torch.ops.aten.add.Tensor(add_539, clone_21);  add_539 = clone_21 = None
        slice_8860 = torch.ops.aten.slice.Tensor(slice_scatter_1774, 1, 61, 62)
        clone_22 = torch.ops.aten.clone.default(slice_8860, memory_format = torch.contiguous_format)
        copy_621 = torch.ops.aten.copy.default(slice_8860, full_default);  slice_8860 = None
        slice_scatter_1807 = torch.ops.aten.slice_scatter.default(slice_scatter_1774, copy_621, 1, 61, 62);  slice_scatter_1774 = copy_621 = None
        slice_8871 = torch.ops.aten.slice.Tensor(slice_scatter_1777, 1, 61, 62)
        clone_23 = torch.ops.aten.clone.default(slice_8871, memory_format = torch.contiguous_format)
        copy_623 = torch.ops.aten.copy.default(slice_8871, full_default);  slice_8871 = None
        slice_scatter_1810 = torch.ops.aten.slice_scatter.default(slice_scatter_1777, copy_623, 1, 61, 62);  slice_scatter_1777 = copy_623 = None
        slice_8882 = torch.ops.aten.slice.Tensor(slice_scatter_1780, 1, 61, 62)
        clone_24 = torch.ops.aten.clone.default(slice_8882, memory_format = torch.contiguous_format)
        copy_625 = torch.ops.aten.copy.default(slice_8882, full_default);  slice_8882 = None
        slice_scatter_1813 = torch.ops.aten.slice_scatter.default(slice_scatter_1780, copy_625, 1, 61, 62);  slice_scatter_1780 = copy_625 = None
        slice_8893 = torch.ops.aten.slice.Tensor(slice_scatter_1783, 1, 61, 62)
        clone_25 = torch.ops.aten.clone.default(slice_8893, memory_format = torch.contiguous_format)
        copy_627 = torch.ops.aten.copy.default(slice_8893, full_default);  slice_8893 = None
        slice_scatter_1816 = torch.ops.aten.slice_scatter.default(slice_scatter_1783, copy_627, 1, 61, 62);  slice_scatter_1783 = copy_627 = None
        slice_8904 = torch.ops.aten.slice.Tensor(slice_scatter_1786, 1, 61, 62)
        clone_26 = torch.ops.aten.clone.default(slice_8904, memory_format = torch.contiguous_format)
        copy_629 = torch.ops.aten.copy.default(slice_8904, full_default);  slice_8904 = None
        slice_scatter_1819 = torch.ops.aten.slice_scatter.default(slice_scatter_1786, copy_629, 1, 61, 62);  slice_scatter_1786 = copy_629 = None
        add_494 = torch.ops.aten.add.Tensor(add_493, clamp_min_305)
        clamp_min_307 = torch.ops.aten.clamp_min.default(add_494, 1e-06)
        div_123 = torch.ops.aten.div.Tensor(add_493, clamp_min_307)
        sub_247 = torch.ops.aten.sub.Tensor(1.0, div_123)
        mul_867 = torch.ops.aten.mul.Tensor(sub_247, add_493)
        ge_10 = torch.ops.aten.ge.Scalar(mul_867, 1e-06);  mul_867 = None
        where_10 = torch.ops.aten.where.self(ge_10, add_555, full_default_9);  ge_10 = add_555 = None
        mul_942 = torch.ops.aten.mul.Tensor(where_10, sub_247);  sub_247 = None
        mul_943 = torch.ops.aten.mul.Tensor(where_10, add_493);  where_10 = add_493 = None
        neg_6 = torch.ops.aten.neg.default(mul_943);  mul_943 = None
        add_556 = torch.ops.aten.add.Tensor(clone_26, neg_6);  clone_26 = neg_6 = None
        mul_944 = torch.ops.aten.mul.Tensor(clone_22, exp_123);  clone_22 = exp_123 = None
        add_557 = torch.ops.aten.add.Tensor(add_551, mul_944);  add_551 = mul_944 = None
        where_11 = torch.ops.aten.where.self(logical_and_2, add_557, full_default_9);  logical_and_2 = add_557 = None
        mul_945 = torch.ops.aten.mul.Tensor(where_11, 0.02)
        slice_8216 = torch.ops.aten.slice.Tensor(primals_4, 1, 61, 62)
        mul_864 = torch.ops.aten.mul.Tensor(add_488, slice_8216);  add_488 = None
        mul_946 = torch.ops.aten.mul.Tensor(mul_945, mul_864);  mul_864 = None
        sub_244 = torch.ops.aten.sub.Tensor(div_122, 1.0)
        mul_947 = torch.ops.aten.mul.Tensor(mul_945, sub_244);  mul_945 = None
        mul_948 = torch.ops.aten.mul.Tensor(mul_947, slice_8216);  mul_947 = slice_8216 = None
        add_558 = torch.ops.aten.add.Tensor(add_552, mul_948);  add_552 = mul_948 = None
        div_141 = torch.ops.aten.div.Tensor(div_123, clamp_min_307);  div_123 = None
        neg_7 = torch.ops.aten.neg.default(add_556)
        mul_949 = torch.ops.aten.mul.Tensor(neg_7, div_141);  neg_7 = div_141 = None
        div_142 = torch.ops.aten.div.Tensor(add_556, clamp_min_307);  add_556 = clamp_min_307 = None
        add_559 = torch.ops.aten.add.Tensor(mul_942, div_142);  mul_942 = div_142 = None
        ge_12 = torch.ops.aten.ge.Scalar(add_494, 1e-06);  add_494 = None
        where_12 = torch.ops.aten.where.self(ge_12, mul_949, full_default_9);  ge_12 = mul_949 = None
        add_560 = torch.ops.aten.add.Tensor(add_559, where_12);  add_559 = None
        add_561 = torch.ops.aten.add.Tensor(clone_23, where_12);  clone_23 = where_12 = None
        mul_950 = torch.ops.aten.mul.Tensor(add_560, 0.25)
        add_562 = torch.ops.aten.add.Tensor(clone_24, mul_950);  clone_24 = mul_950 = None
        sub_258 = torch.ops.aten.sub.Tensor(1, sigmoid_61)
        mul_951 = torch.ops.aten.mul.Tensor(sigmoid_61, sub_258);  sigmoid_61 = sub_258 = None
        mul_952 = torch.ops.aten.mul.Tensor(add_562, mul_951);  add_562 = mul_951 = None
        mul_953 = torch.ops.aten.mul.Tensor(mul_952, 2.0)
        add_563 = torch.ops.aten.add.Tensor(add_553, mul_953);  add_553 = mul_953 = None
        mul_954 = torch.ops.aten.mul.Tensor(mul_952, 4.0);  mul_952 = None
        add_564 = torch.ops.aten.add.Tensor(add_554, mul_954);  add_554 = mul_954 = None
        where_13 = torch.ops.aten.where.self(ge_13, add_563, full_default_9);  ge_13 = add_563 = None
        mul_955 = torch.ops.aten.mul.Tensor(where_13, 0.05)
        mul_956 = torch.ops.aten.mul.Tensor(mul_955, sub_244);  mul_955 = sub_244 = None
        add_565 = torch.ops.aten.add.Tensor(mul_946, mul_956);  mul_946 = None
        add_566 = torch.ops.aten.add.Tensor(add_565, mul_956);  add_565 = mul_956 = None
        mul_958 = torch.ops.aten.mul.Tensor(where_13, 0.95);  where_13 = None
        add_567 = torch.ops.aten.add.Tensor(clone_25, add_566);  clone_25 = add_566 = None
        mul_959 = torch.ops.aten.mul.Tensor(add_564, 0.05)
        add_568 = torch.ops.aten.add.Tensor(add_567, mul_959);  add_567 = mul_959 = None
        mul_960 = torch.ops.aten.mul.Tensor(add_564, 0.95);  add_564 = None
        convert_element_type_2 = torch.ops.prims.convert_element_type.default(add_558, torch.bfloat16)
        mul_961 = torch.ops.aten.mul.Tensor(convert_element_type_2, 0.05);  convert_element_type_2 = None
        mul_962 = torch.ops.aten.mul.Tensor(add_558, 0.95);  add_558 = None
        div_144 = torch.ops.aten.div.Tensor(div_122, clamp_min_305);  div_122 = None
        neg_8 = torch.ops.aten.neg.default(add_568)
        mul_963 = torch.ops.aten.mul.Tensor(neg_8, div_144);  neg_8 = div_144 = None
        div_145 = torch.ops.aten.div.Tensor(add_568, clamp_min_305);  add_568 = clamp_min_305 = None
        add_569 = torch.ops.aten.add.Tensor(add_561, mul_963);  add_561 = mul_963 = None
        slice_scatter_1822 = torch.ops.aten.slice_scatter.default(full_default_14, mul_961, 1, 61, 62);  mul_961 = None
        add_570 = torch.ops.aten.add.Tensor(add_549, slice_scatter_1822);  add_549 = slice_scatter_1822 = None
        slice_scatter_1825 = torch.ops.aten.slice_scatter.default(full_default_17, div_145, 1, 61, 62);  div_145 = None
        add_571 = torch.ops.aten.add.Tensor(add_550, slice_scatter_1825);  add_550 = slice_scatter_1825 = None
        ge_14 = torch.ops.aten.ge.Scalar(exp_121, 1e-06)
        where_14 = torch.ops.aten.where.self(ge_14, add_569, full_default_9);  ge_14 = add_569 = None
        mul_964 = torch.ops.aten.mul.Tensor(where_14, exp_121);  where_14 = None
        add_572 = torch.ops.aten.add.Tensor(where_11, mul_964);  where_11 = mul_964 = None
        slice_8915 = torch.ops.aten.slice.Tensor(slice_scatter_1795, 1, 60, 61)
        clone_27 = torch.ops.aten.clone.default(slice_8915, memory_format = torch.contiguous_format)
        copy_631 = torch.ops.aten.copy.default(slice_8915, full_default);  slice_8915 = None
        slice_scatter_1828 = torch.ops.aten.slice_scatter.default(slice_scatter_1795, copy_631, 1, 60, 61);  slice_scatter_1795 = copy_631 = None
        add_573 = torch.ops.aten.add.Tensor(mul_962, clone_27);  mul_962 = clone_27 = None
        slice_8926 = torch.ops.aten.slice.Tensor(slice_scatter_1798, 1, 60, 61)
        clone_28 = torch.ops.aten.clone.default(slice_8926, memory_format = torch.contiguous_format)
        copy_633 = torch.ops.aten.copy.default(slice_8926, full_default);  slice_8926 = None
        slice_scatter_1831 = torch.ops.aten.slice_scatter.default(slice_scatter_1798, copy_633, 1, 60, 61);  slice_scatter_1798 = copy_633 = None
        add_574 = torch.ops.aten.add.Tensor(mul_958, clone_28);  mul_958 = clone_28 = None
        slice_8937 = torch.ops.aten.slice.Tensor(slice_scatter_1801, 1, 60, 61)
        clone_29 = torch.ops.aten.clone.default(slice_8937, memory_format = torch.contiguous_format)
        copy_635 = torch.ops.aten.copy.default(slice_8937, full_default);  slice_8937 = None
        slice_scatter_1834 = torch.ops.aten.slice_scatter.default(slice_scatter_1801, copy_635, 1, 60, 61);  slice_scatter_1801 = copy_635 = None
        add_575 = torch.ops.aten.add.Tensor(mul_960, clone_29);  mul_960 = clone_29 = None
        slice_8948 = torch.ops.aten.slice.Tensor(slice_scatter_1804, 1, 60, 61)
        clone_30 = torch.ops.aten.clone.default(slice_8948, memory_format = torch.contiguous_format)
        copy_637 = torch.ops.aten.copy.default(slice_8948, full_default);  slice_8948 = None
        slice_scatter_1837 = torch.ops.aten.slice_scatter.default(slice_scatter_1804, copy_637, 1, 60, 61);  slice_scatter_1804 = copy_637 = None
        add_576 = torch.ops.aten.add.Tensor(add_560, clone_30);  add_560 = clone_30 = None
        slice_8959 = torch.ops.aten.slice.Tensor(slice_scatter_1807, 1, 60, 61)
        clone_31 = torch.ops.aten.clone.default(slice_8959, memory_format = torch.contiguous_format)
        copy_639 = torch.ops.aten.copy.default(slice_8959, full_default);  slice_8959 = None
        slice_scatter_1840 = torch.ops.aten.slice_scatter.default(slice_scatter_1807, copy_639, 1, 60, 61);  slice_scatter_1807 = copy_639 = None
        slice_8970 = torch.ops.aten.slice.Tensor(slice_scatter_1810, 1, 60, 61)
        clone_32 = torch.ops.aten.clone.default(slice_8970, memory_format = torch.contiguous_format)
        copy_641 = torch.ops.aten.copy.default(slice_8970, full_default);  slice_8970 = None
        slice_scatter_1843 = torch.ops.aten.slice_scatter.default(slice_scatter_1810, copy_641, 1, 60, 61);  slice_scatter_1810 = copy_641 = None
        slice_8981 = torch.ops.aten.slice.Tensor(slice_scatter_1813, 1, 60, 61)
        clone_33 = torch.ops.aten.clone.default(slice_8981, memory_format = torch.contiguous_format)
        copy_643 = torch.ops.aten.copy.default(slice_8981, full_default);  slice_8981 = None
        slice_scatter_1846 = torch.ops.aten.slice_scatter.default(slice_scatter_1813, copy_643, 1, 60, 61);  slice_scatter_1813 = copy_643 = None
        slice_8992 = torch.ops.aten.slice.Tensor(slice_scatter_1816, 1, 60, 61)
        clone_34 = torch.ops.aten.clone.default(slice_8992, memory_format = torch.contiguous_format)
        copy_645 = torch.ops.aten.copy.default(slice_8992, full_default);  slice_8992 = None
        slice_scatter_1849 = torch.ops.aten.slice_scatter.default(slice_scatter_1816, copy_645, 1, 60, 61);  slice_scatter_1816 = copy_645 = None
        slice_9003 = torch.ops.aten.slice.Tensor(slice_scatter_1819, 1, 60, 61)
        clone_35 = torch.ops.aten.clone.default(slice_9003, memory_format = torch.contiguous_format)
        copy_647 = torch.ops.aten.copy.default(slice_9003, full_default);  slice_9003 = None
        slice_scatter_1852 = torch.ops.aten.slice_scatter.default(slice_scatter_1819, copy_647, 1, 60, 61);  slice_scatter_1819 = copy_647 = None
        add_486 = torch.ops.aten.add.Tensor(add_485, clamp_min_300)
        clamp_min_302 = torch.ops.aten.clamp_min.default(add_486, 1e-06)
        div_121 = torch.ops.aten.div.Tensor(add_485, clamp_min_302)
        sub_243 = torch.ops.aten.sub.Tensor(1.0, div_121)
        mul_853 = torch.ops.aten.mul.Tensor(sub_243, add_485)
        ge_15 = torch.ops.aten.ge.Scalar(mul_853, 1e-06);  mul_853 = None
        where_15 = torch.ops.aten.where.self(ge_15, add_576, full_default_9);  ge_15 = add_576 = None
        mul_965 = torch.ops.aten.mul.Tensor(where_15, sub_243);  sub_243 = None
        mul_966 = torch.ops.aten.mul.Tensor(where_15, add_485);  where_15 = add_485 = None
        neg_9 = torch.ops.aten.neg.default(mul_966);  mul_966 = None
        add_577 = torch.ops.aten.add.Tensor(clone_35, neg_9);  clone_35 = neg_9 = None
        mul_967 = torch.ops.aten.mul.Tensor(clone_31, exp_121);  clone_31 = exp_121 = None
        add_578 = torch.ops.aten.add.Tensor(add_572, mul_967);  add_572 = mul_967 = None
        where_16 = torch.ops.aten.where.self(logical_and_3, add_578, full_default_9);  logical_and_3 = add_578 = None
        mul_968 = torch.ops.aten.mul.Tensor(where_16, 0.02)
        slice_8081 = torch.ops.aten.slice.Tensor(primals_4, 1, 60, 61)
        mul_850 = torch.ops.aten.mul.Tensor(add_480, slice_8081);  add_480 = None
        mul_969 = torch.ops.aten.mul.Tensor(mul_968, mul_850);  mul_850 = None
        sub_240 = torch.ops.aten.sub.Tensor(div_120, 1.0)
        mul_970 = torch.ops.aten.mul.Tensor(mul_968, sub_240);  mul_968 = None
        mul_971 = torch.ops.aten.mul.Tensor(mul_970, slice_8081);  mul_970 = slice_8081 = None
        add_579 = torch.ops.aten.add.Tensor(add_573, mul_971);  add_573 = mul_971 = None
        div_147 = torch.ops.aten.div.Tensor(div_121, clamp_min_302);  div_121 = None
        neg_10 = torch.ops.aten.neg.default(add_577)
        mul_972 = torch.ops.aten.mul.Tensor(neg_10, div_147);  neg_10 = div_147 = None
        div_148 = torch.ops.aten.div.Tensor(add_577, clamp_min_302);  add_577 = clamp_min_302 = None
        add_580 = torch.ops.aten.add.Tensor(mul_965, div_148);  mul_965 = div_148 = None
        ge_17 = torch.ops.aten.ge.Scalar(add_486, 1e-06);  add_486 = None
        where_17 = torch.ops.aten.where.self(ge_17, mul_972, full_default_9);  ge_17 = mul_972 = None
        add_581 = torch.ops.aten.add.Tensor(add_580, where_17);  add_580 = None
        add_582 = torch.ops.aten.add.Tensor(clone_32, where_17);  clone_32 = where_17 = None
        mul_973 = torch.ops.aten.mul.Tensor(add_581, 0.25)
        add_583 = torch.ops.aten.add.Tensor(clone_33, mul_973);  clone_33 = mul_973 = None
        sub_259 = torch.ops.aten.sub.Tensor(1, sigmoid_60)
        mul_974 = torch.ops.aten.mul.Tensor(sigmoid_60, sub_259);  sigmoid_60 = sub_259 = None
        mul_975 = torch.ops.aten.mul.Tensor(add_583, mul_974);  add_583 = mul_974 = None
        mul_976 = torch.ops.aten.mul.Tensor(mul_975, 2.0)
        add_584 = torch.ops.aten.add.Tensor(add_574, mul_976);  add_574 = mul_976 = None
        mul_977 = torch.ops.aten.mul.Tensor(mul_975, 4.0);  mul_975 = None
        add_585 = torch.ops.aten.add.Tensor(add_575, mul_977);  add_575 = mul_977 = None
        where_18 = torch.ops.aten.where.self(ge_18, add_584, full_default_9);  ge_18 = add_584 = None
        mul_978 = torch.ops.aten.mul.Tensor(where_18, 0.05)
        mul_979 = torch.ops.aten.mul.Tensor(mul_978, sub_240);  mul_978 = sub_240 = None
        add_586 = torch.ops.aten.add.Tensor(mul_969, mul_979);  mul_969 = None
        add_587 = torch.ops.aten.add.Tensor(add_586, mul_979);  add_586 = mul_979 = None
        mul_981 = torch.ops.aten.mul.Tensor(where_18, 0.95);  where_18 = None
        add_588 = torch.ops.aten.add.Tensor(clone_34, add_587);  clone_34 = add_587 = None
        mul_982 = torch.ops.aten.mul.Tensor(add_585, 0.05)
        add_589 = torch.ops.aten.add.Tensor(add_588, mul_982);  add_588 = mul_982 = None
        mul_983 = torch.ops.aten.mul.Tensor(add_585, 0.95);  add_585 = None
        convert_element_type_3 = torch.ops.prims.convert_element_type.default(add_579, torch.bfloat16)
        mul_984 = torch.ops.aten.mul.Tensor(convert_element_type_3, 0.05);  convert_element_type_3 = None
        mul_985 = torch.ops.aten.mul.Tensor(add_579, 0.95);  add_579 = None
        div_150 = torch.ops.aten.div.Tensor(div_120, clamp_min_300);  div_120 = None
        neg_11 = torch.ops.aten.neg.default(add_589)
        mul_986 = torch.ops.aten.mul.Tensor(neg_11, div_150);  neg_11 = div_150 = None
        div_151 = torch.ops.aten.div.Tensor(add_589, clamp_min_300);  add_589 = clamp_min_300 = None
        add_590 = torch.ops.aten.add.Tensor(add_582, mul_986);  add_582 = mul_986 = None
        slice_scatter_1855 = torch.ops.aten.slice_scatter.default(full_default_14, mul_984, 1, 60, 61);  mul_984 = None
        add_591 = torch.ops.aten.add.Tensor(add_570, slice_scatter_1855);  add_570 = slice_scatter_1855 = None
        slice_scatter_1858 = torch.ops.aten.slice_scatter.default(full_default_17, div_151, 1, 60, 61);  div_151 = None
        add_592 = torch.ops.aten.add.Tensor(add_571, slice_scatter_1858);  add_571 = slice_scatter_1858 = None
        ge_19 = torch.ops.aten.ge.Scalar(exp_119, 1e-06)
        where_19 = torch.ops.aten.where.self(ge_19, add_590, full_default_9);  ge_19 = add_590 = None
        mul_987 = torch.ops.aten.mul.Tensor(where_19, exp_119);  where_19 = None
        add_593 = torch.ops.aten.add.Tensor(where_16, mul_987);  where_16 = mul_987 = None
        slice_9014 = torch.ops.aten.slice.Tensor(slice_scatter_1828, 1, 59, 60)
        clone_36 = torch.ops.aten.clone.default(slice_9014, memory_format = torch.contiguous_format)
        copy_649 = torch.ops.aten.copy.default(slice_9014, full_default);  slice_9014 = None
        slice_scatter_1861 = torch.ops.aten.slice_scatter.default(slice_scatter_1828, copy_649, 1, 59, 60);  slice_scatter_1828 = copy_649 = None
        add_594 = torch.ops.aten.add.Tensor(mul_985, clone_36);  mul_985 = clone_36 = None
        slice_9025 = torch.ops.aten.slice.Tensor(slice_scatter_1831, 1, 59, 60)
        clone_37 = torch.ops.aten.clone.default(slice_9025, memory_format = torch.contiguous_format)
        copy_651 = torch.ops.aten.copy.default(slice_9025, full_default);  slice_9025 = None
        slice_scatter_1864 = torch.ops.aten.slice_scatter.default(slice_scatter_1831, copy_651, 1, 59, 60);  slice_scatter_1831 = copy_651 = None
        add_595 = torch.ops.aten.add.Tensor(mul_981, clone_37);  mul_981 = clone_37 = None
        slice_9036 = torch.ops.aten.slice.Tensor(slice_scatter_1834, 1, 59, 60)
        clone_38 = torch.ops.aten.clone.default(slice_9036, memory_format = torch.contiguous_format)
        copy_653 = torch.ops.aten.copy.default(slice_9036, full_default);  slice_9036 = None
        slice_scatter_1867 = torch.ops.aten.slice_scatter.default(slice_scatter_1834, copy_653, 1, 59, 60);  slice_scatter_1834 = copy_653 = None
        add_596 = torch.ops.aten.add.Tensor(mul_983, clone_38);  mul_983 = clone_38 = None
        slice_9047 = torch.ops.aten.slice.Tensor(slice_scatter_1837, 1, 59, 60)
        clone_39 = torch.ops.aten.clone.default(slice_9047, memory_format = torch.contiguous_format)
        copy_655 = torch.ops.aten.copy.default(slice_9047, full_default);  slice_9047 = None
        slice_scatter_1870 = torch.ops.aten.slice_scatter.default(slice_scatter_1837, copy_655, 1, 59, 60);  slice_scatter_1837 = copy_655 = None
        add_597 = torch.ops.aten.add.Tensor(add_581, clone_39);  add_581 = clone_39 = None
        slice_9058 = torch.ops.aten.slice.Tensor(slice_scatter_1840, 1, 59, 60)
        clone_40 = torch.ops.aten.clone.default(slice_9058, memory_format = torch.contiguous_format)
        copy_657 = torch.ops.aten.copy.default(slice_9058, full_default);  slice_9058 = None
        slice_scatter_1873 = torch.ops.aten.slice_scatter.default(slice_scatter_1840, copy_657, 1, 59, 60);  slice_scatter_1840 = copy_657 = None
        slice_9069 = torch.ops.aten.slice.Tensor(slice_scatter_1843, 1, 59, 60)
        clone_41 = torch.ops.aten.clone.default(slice_9069, memory_format = torch.contiguous_format)
        copy_659 = torch.ops.aten.copy.default(slice_9069, full_default);  slice_9069 = None
        slice_scatter_1876 = torch.ops.aten.slice_scatter.default(slice_scatter_1843, copy_659, 1, 59, 60);  slice_scatter_1843 = copy_659 = None
        slice_9080 = torch.ops.aten.slice.Tensor(slice_scatter_1846, 1, 59, 60)
        clone_42 = torch.ops.aten.clone.default(slice_9080, memory_format = torch.contiguous_format)
        copy_661 = torch.ops.aten.copy.default(slice_9080, full_default);  slice_9080 = None
        slice_scatter_1879 = torch.ops.aten.slice_scatter.default(slice_scatter_1846, copy_661, 1, 59, 60);  slice_scatter_1846 = copy_661 = None
        slice_9091 = torch.ops.aten.slice.Tensor(slice_scatter_1849, 1, 59, 60)
        clone_43 = torch.ops.aten.clone.default(slice_9091, memory_format = torch.contiguous_format)
        copy_663 = torch.ops.aten.copy.default(slice_9091, full_default);  slice_9091 = None
        slice_scatter_1882 = torch.ops.aten.slice_scatter.default(slice_scatter_1849, copy_663, 1, 59, 60);  slice_scatter_1849 = copy_663 = None
        slice_9102 = torch.ops.aten.slice.Tensor(slice_scatter_1852, 1, 59, 60)
        clone_44 = torch.ops.aten.clone.default(slice_9102, memory_format = torch.contiguous_format)
        copy_665 = torch.ops.aten.copy.default(slice_9102, full_default);  slice_9102 = None
        slice_scatter_1885 = torch.ops.aten.slice_scatter.default(slice_scatter_1852, copy_665, 1, 59, 60);  slice_scatter_1852 = copy_665 = None
        add_478 = torch.ops.aten.add.Tensor(add_477, clamp_min_295)
        clamp_min_297 = torch.ops.aten.clamp_min.default(add_478, 1e-06)
        div_119 = torch.ops.aten.div.Tensor(add_477, clamp_min_297)
        sub_239 = torch.ops.aten.sub.Tensor(1.0, div_119)
        mul_839 = torch.ops.aten.mul.Tensor(sub_239, add_477)
        ge_20 = torch.ops.aten.ge.Scalar(mul_839, 1e-06);  mul_839 = None
        where_20 = torch.ops.aten.where.self(ge_20, add_597, full_default_9);  ge_20 = add_597 = None
        mul_988 = torch.ops.aten.mul.Tensor(where_20, sub_239);  sub_239 = None
        mul_989 = torch.ops.aten.mul.Tensor(where_20, add_477);  where_20 = add_477 = None
        neg_12 = torch.ops.aten.neg.default(mul_989);  mul_989 = None
        add_598 = torch.ops.aten.add.Tensor(clone_44, neg_12);  clone_44 = neg_12 = None
        mul_990 = torch.ops.aten.mul.Tensor(clone_40, exp_119);  clone_40 = exp_119 = None
        add_599 = torch.ops.aten.add.Tensor(add_593, mul_990);  add_593 = mul_990 = None
        where_21 = torch.ops.aten.where.self(logical_and_4, add_599, full_default_9);  logical_and_4 = add_599 = None
        mul_991 = torch.ops.aten.mul.Tensor(where_21, 0.02)
        slice_7946 = torch.ops.aten.slice.Tensor(primals_4, 1, 59, 60)
        mul_836 = torch.ops.aten.mul.Tensor(add_472, slice_7946);  add_472 = None
        mul_992 = torch.ops.aten.mul.Tensor(mul_991, mul_836);  mul_836 = None
        sub_236 = torch.ops.aten.sub.Tensor(div_118, 1.0)
        mul_993 = torch.ops.aten.mul.Tensor(mul_991, sub_236);  mul_991 = None
        mul_994 = torch.ops.aten.mul.Tensor(mul_993, slice_7946);  mul_993 = slice_7946 = None
        add_600 = torch.ops.aten.add.Tensor(add_594, mul_994);  add_594 = mul_994 = None
        div_153 = torch.ops.aten.div.Tensor(div_119, clamp_min_297);  div_119 = None
        neg_13 = torch.ops.aten.neg.default(add_598)
        mul_995 = torch.ops.aten.mul.Tensor(neg_13, div_153);  neg_13 = div_153 = None
        div_154 = torch.ops.aten.div.Tensor(add_598, clamp_min_297);  add_598 = clamp_min_297 = None
        add_601 = torch.ops.aten.add.Tensor(mul_988, div_154);  mul_988 = div_154 = None
        ge_22 = torch.ops.aten.ge.Scalar(add_478, 1e-06);  add_478 = None
        where_22 = torch.ops.aten.where.self(ge_22, mul_995, full_default_9);  ge_22 = mul_995 = None
        add_602 = torch.ops.aten.add.Tensor(add_601, where_22);  add_601 = None
        add_603 = torch.ops.aten.add.Tensor(clone_41, where_22);  clone_41 = where_22 = None
        mul_996 = torch.ops.aten.mul.Tensor(add_602, 0.25)
        add_604 = torch.ops.aten.add.Tensor(clone_42, mul_996);  clone_42 = mul_996 = None
        sub_260 = torch.ops.aten.sub.Tensor(1, sigmoid_59)
        mul_997 = torch.ops.aten.mul.Tensor(sigmoid_59, sub_260);  sigmoid_59 = sub_260 = None
        mul_998 = torch.ops.aten.mul.Tensor(add_604, mul_997);  add_604 = mul_997 = None
        mul_999 = torch.ops.aten.mul.Tensor(mul_998, 2.0)
        add_605 = torch.ops.aten.add.Tensor(add_595, mul_999);  add_595 = mul_999 = None
        mul_1000 = torch.ops.aten.mul.Tensor(mul_998, 4.0);  mul_998 = None
        add_606 = torch.ops.aten.add.Tensor(add_596, mul_1000);  add_596 = mul_1000 = None
        where_23 = torch.ops.aten.where.self(ge_23, add_605, full_default_9);  ge_23 = add_605 = None
        mul_1001 = torch.ops.aten.mul.Tensor(where_23, 0.05)
        mul_1002 = torch.ops.aten.mul.Tensor(mul_1001, sub_236);  mul_1001 = sub_236 = None
        add_607 = torch.ops.aten.add.Tensor(mul_992, mul_1002);  mul_992 = None
        add_608 = torch.ops.aten.add.Tensor(add_607, mul_1002);  add_607 = mul_1002 = None
        mul_1004 = torch.ops.aten.mul.Tensor(where_23, 0.95);  where_23 = None
        add_609 = torch.ops.aten.add.Tensor(clone_43, add_608);  clone_43 = add_608 = None
        mul_1005 = torch.ops.aten.mul.Tensor(add_606, 0.05)
        add_610 = torch.ops.aten.add.Tensor(add_609, mul_1005);  add_609 = mul_1005 = None
        mul_1006 = torch.ops.aten.mul.Tensor(add_606, 0.95);  add_606 = None
        convert_element_type_4 = torch.ops.prims.convert_element_type.default(add_600, torch.bfloat16)
        mul_1007 = torch.ops.aten.mul.Tensor(convert_element_type_4, 0.05);  convert_element_type_4 = None
        mul_1008 = torch.ops.aten.mul.Tensor(add_600, 0.95);  add_600 = None
        div_156 = torch.ops.aten.div.Tensor(div_118, clamp_min_295);  div_118 = None
        neg_14 = torch.ops.aten.neg.default(add_610)
        mul_1009 = torch.ops.aten.mul.Tensor(neg_14, div_156);  neg_14 = div_156 = None
        div_157 = torch.ops.aten.div.Tensor(add_610, clamp_min_295);  add_610 = clamp_min_295 = None
        add_611 = torch.ops.aten.add.Tensor(add_603, mul_1009);  add_603 = mul_1009 = None
        slice_scatter_1888 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1007, 1, 59, 60);  mul_1007 = None
        add_612 = torch.ops.aten.add.Tensor(add_591, slice_scatter_1888);  add_591 = slice_scatter_1888 = None
        slice_scatter_1891 = torch.ops.aten.slice_scatter.default(full_default_17, div_157, 1, 59, 60);  div_157 = None
        add_613 = torch.ops.aten.add.Tensor(add_592, slice_scatter_1891);  add_592 = slice_scatter_1891 = None
        ge_24 = torch.ops.aten.ge.Scalar(exp_117, 1e-06)
        where_24 = torch.ops.aten.where.self(ge_24, add_611, full_default_9);  ge_24 = add_611 = None
        mul_1010 = torch.ops.aten.mul.Tensor(where_24, exp_117);  where_24 = None
        add_614 = torch.ops.aten.add.Tensor(where_21, mul_1010);  where_21 = mul_1010 = None
        slice_9113 = torch.ops.aten.slice.Tensor(slice_scatter_1861, 1, 58, 59)
        clone_45 = torch.ops.aten.clone.default(slice_9113, memory_format = torch.contiguous_format)
        copy_667 = torch.ops.aten.copy.default(slice_9113, full_default);  slice_9113 = None
        slice_scatter_1894 = torch.ops.aten.slice_scatter.default(slice_scatter_1861, copy_667, 1, 58, 59);  slice_scatter_1861 = copy_667 = None
        add_615 = torch.ops.aten.add.Tensor(mul_1008, clone_45);  mul_1008 = clone_45 = None
        slice_9124 = torch.ops.aten.slice.Tensor(slice_scatter_1864, 1, 58, 59)
        clone_46 = torch.ops.aten.clone.default(slice_9124, memory_format = torch.contiguous_format)
        copy_669 = torch.ops.aten.copy.default(slice_9124, full_default);  slice_9124 = None
        slice_scatter_1897 = torch.ops.aten.slice_scatter.default(slice_scatter_1864, copy_669, 1, 58, 59);  slice_scatter_1864 = copy_669 = None
        add_616 = torch.ops.aten.add.Tensor(mul_1004, clone_46);  mul_1004 = clone_46 = None
        slice_9135 = torch.ops.aten.slice.Tensor(slice_scatter_1867, 1, 58, 59)
        clone_47 = torch.ops.aten.clone.default(slice_9135, memory_format = torch.contiguous_format)
        copy_671 = torch.ops.aten.copy.default(slice_9135, full_default);  slice_9135 = None
        slice_scatter_1900 = torch.ops.aten.slice_scatter.default(slice_scatter_1867, copy_671, 1, 58, 59);  slice_scatter_1867 = copy_671 = None
        add_617 = torch.ops.aten.add.Tensor(mul_1006, clone_47);  mul_1006 = clone_47 = None
        slice_9146 = torch.ops.aten.slice.Tensor(slice_scatter_1870, 1, 58, 59)
        clone_48 = torch.ops.aten.clone.default(slice_9146, memory_format = torch.contiguous_format)
        copy_673 = torch.ops.aten.copy.default(slice_9146, full_default);  slice_9146 = None
        slice_scatter_1903 = torch.ops.aten.slice_scatter.default(slice_scatter_1870, copy_673, 1, 58, 59);  slice_scatter_1870 = copy_673 = None
        add_618 = torch.ops.aten.add.Tensor(add_602, clone_48);  add_602 = clone_48 = None
        slice_9157 = torch.ops.aten.slice.Tensor(slice_scatter_1873, 1, 58, 59)
        clone_49 = torch.ops.aten.clone.default(slice_9157, memory_format = torch.contiguous_format)
        copy_675 = torch.ops.aten.copy.default(slice_9157, full_default);  slice_9157 = None
        slice_scatter_1906 = torch.ops.aten.slice_scatter.default(slice_scatter_1873, copy_675, 1, 58, 59);  slice_scatter_1873 = copy_675 = None
        slice_9168 = torch.ops.aten.slice.Tensor(slice_scatter_1876, 1, 58, 59)
        clone_50 = torch.ops.aten.clone.default(slice_9168, memory_format = torch.contiguous_format)
        copy_677 = torch.ops.aten.copy.default(slice_9168, full_default);  slice_9168 = None
        slice_scatter_1909 = torch.ops.aten.slice_scatter.default(slice_scatter_1876, copy_677, 1, 58, 59);  slice_scatter_1876 = copy_677 = None
        slice_9179 = torch.ops.aten.slice.Tensor(slice_scatter_1879, 1, 58, 59)
        clone_51 = torch.ops.aten.clone.default(slice_9179, memory_format = torch.contiguous_format)
        copy_679 = torch.ops.aten.copy.default(slice_9179, full_default);  slice_9179 = None
        slice_scatter_1912 = torch.ops.aten.slice_scatter.default(slice_scatter_1879, copy_679, 1, 58, 59);  slice_scatter_1879 = copy_679 = None
        slice_9190 = torch.ops.aten.slice.Tensor(slice_scatter_1882, 1, 58, 59)
        clone_52 = torch.ops.aten.clone.default(slice_9190, memory_format = torch.contiguous_format)
        copy_681 = torch.ops.aten.copy.default(slice_9190, full_default);  slice_9190 = None
        slice_scatter_1915 = torch.ops.aten.slice_scatter.default(slice_scatter_1882, copy_681, 1, 58, 59);  slice_scatter_1882 = copy_681 = None
        slice_9201 = torch.ops.aten.slice.Tensor(slice_scatter_1885, 1, 58, 59)
        clone_53 = torch.ops.aten.clone.default(slice_9201, memory_format = torch.contiguous_format)
        copy_683 = torch.ops.aten.copy.default(slice_9201, full_default);  slice_9201 = None
        slice_scatter_1918 = torch.ops.aten.slice_scatter.default(slice_scatter_1885, copy_683, 1, 58, 59);  slice_scatter_1885 = copy_683 = None
        add_470 = torch.ops.aten.add.Tensor(add_469, clamp_min_290)
        clamp_min_292 = torch.ops.aten.clamp_min.default(add_470, 1e-06)
        div_117 = torch.ops.aten.div.Tensor(add_469, clamp_min_292)
        sub_235 = torch.ops.aten.sub.Tensor(1.0, div_117)
        mul_825 = torch.ops.aten.mul.Tensor(sub_235, add_469)
        ge_25 = torch.ops.aten.ge.Scalar(mul_825, 1e-06);  mul_825 = None
        where_25 = torch.ops.aten.where.self(ge_25, add_618, full_default_9);  ge_25 = add_618 = None
        mul_1011 = torch.ops.aten.mul.Tensor(where_25, sub_235);  sub_235 = None
        mul_1012 = torch.ops.aten.mul.Tensor(where_25, add_469);  where_25 = add_469 = None
        neg_15 = torch.ops.aten.neg.default(mul_1012);  mul_1012 = None
        add_619 = torch.ops.aten.add.Tensor(clone_53, neg_15);  clone_53 = neg_15 = None
        mul_1013 = torch.ops.aten.mul.Tensor(clone_49, exp_117);  clone_49 = exp_117 = None
        add_620 = torch.ops.aten.add.Tensor(add_614, mul_1013);  add_614 = mul_1013 = None
        where_26 = torch.ops.aten.where.self(logical_and_5, add_620, full_default_9);  logical_and_5 = add_620 = None
        mul_1014 = torch.ops.aten.mul.Tensor(where_26, 0.02)
        slice_7811 = torch.ops.aten.slice.Tensor(primals_4, 1, 58, 59)
        mul_822 = torch.ops.aten.mul.Tensor(add_464, slice_7811);  add_464 = None
        mul_1015 = torch.ops.aten.mul.Tensor(mul_1014, mul_822);  mul_822 = None
        sub_232 = torch.ops.aten.sub.Tensor(div_116, 1.0)
        mul_1016 = torch.ops.aten.mul.Tensor(mul_1014, sub_232);  mul_1014 = None
        mul_1017 = torch.ops.aten.mul.Tensor(mul_1016, slice_7811);  mul_1016 = slice_7811 = None
        add_621 = torch.ops.aten.add.Tensor(add_615, mul_1017);  add_615 = mul_1017 = None
        div_159 = torch.ops.aten.div.Tensor(div_117, clamp_min_292);  div_117 = None
        neg_16 = torch.ops.aten.neg.default(add_619)
        mul_1018 = torch.ops.aten.mul.Tensor(neg_16, div_159);  neg_16 = div_159 = None
        div_160 = torch.ops.aten.div.Tensor(add_619, clamp_min_292);  add_619 = clamp_min_292 = None
        add_622 = torch.ops.aten.add.Tensor(mul_1011, div_160);  mul_1011 = div_160 = None
        ge_27 = torch.ops.aten.ge.Scalar(add_470, 1e-06);  add_470 = None
        where_27 = torch.ops.aten.where.self(ge_27, mul_1018, full_default_9);  ge_27 = mul_1018 = None
        add_623 = torch.ops.aten.add.Tensor(add_622, where_27);  add_622 = None
        add_624 = torch.ops.aten.add.Tensor(clone_50, where_27);  clone_50 = where_27 = None
        mul_1019 = torch.ops.aten.mul.Tensor(add_623, 0.25)
        add_625 = torch.ops.aten.add.Tensor(clone_51, mul_1019);  clone_51 = mul_1019 = None
        sub_261 = torch.ops.aten.sub.Tensor(1, sigmoid_58)
        mul_1020 = torch.ops.aten.mul.Tensor(sigmoid_58, sub_261);  sigmoid_58 = sub_261 = None
        mul_1021 = torch.ops.aten.mul.Tensor(add_625, mul_1020);  add_625 = mul_1020 = None
        mul_1022 = torch.ops.aten.mul.Tensor(mul_1021, 2.0)
        add_626 = torch.ops.aten.add.Tensor(add_616, mul_1022);  add_616 = mul_1022 = None
        mul_1023 = torch.ops.aten.mul.Tensor(mul_1021, 4.0);  mul_1021 = None
        add_627 = torch.ops.aten.add.Tensor(add_617, mul_1023);  add_617 = mul_1023 = None
        where_28 = torch.ops.aten.where.self(ge_28, add_626, full_default_9);  ge_28 = add_626 = None
        mul_1024 = torch.ops.aten.mul.Tensor(where_28, 0.05)
        mul_1025 = torch.ops.aten.mul.Tensor(mul_1024, sub_232);  mul_1024 = sub_232 = None
        add_628 = torch.ops.aten.add.Tensor(mul_1015, mul_1025);  mul_1015 = None
        add_629 = torch.ops.aten.add.Tensor(add_628, mul_1025);  add_628 = mul_1025 = None
        mul_1027 = torch.ops.aten.mul.Tensor(where_28, 0.95);  where_28 = None
        add_630 = torch.ops.aten.add.Tensor(clone_52, add_629);  clone_52 = add_629 = None
        mul_1028 = torch.ops.aten.mul.Tensor(add_627, 0.05)
        add_631 = torch.ops.aten.add.Tensor(add_630, mul_1028);  add_630 = mul_1028 = None
        mul_1029 = torch.ops.aten.mul.Tensor(add_627, 0.95);  add_627 = None
        convert_element_type_5 = torch.ops.prims.convert_element_type.default(add_621, torch.bfloat16)
        mul_1030 = torch.ops.aten.mul.Tensor(convert_element_type_5, 0.05);  convert_element_type_5 = None
        mul_1031 = torch.ops.aten.mul.Tensor(add_621, 0.95);  add_621 = None
        div_162 = torch.ops.aten.div.Tensor(div_116, clamp_min_290);  div_116 = None
        neg_17 = torch.ops.aten.neg.default(add_631)
        mul_1032 = torch.ops.aten.mul.Tensor(neg_17, div_162);  neg_17 = div_162 = None
        div_163 = torch.ops.aten.div.Tensor(add_631, clamp_min_290);  add_631 = clamp_min_290 = None
        add_632 = torch.ops.aten.add.Tensor(add_624, mul_1032);  add_624 = mul_1032 = None
        slice_scatter_1921 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1030, 1, 58, 59);  mul_1030 = None
        add_633 = torch.ops.aten.add.Tensor(add_612, slice_scatter_1921);  add_612 = slice_scatter_1921 = None
        slice_scatter_1924 = torch.ops.aten.slice_scatter.default(full_default_17, div_163, 1, 58, 59);  div_163 = None
        add_634 = torch.ops.aten.add.Tensor(add_613, slice_scatter_1924);  add_613 = slice_scatter_1924 = None
        ge_29 = torch.ops.aten.ge.Scalar(exp_115, 1e-06)
        where_29 = torch.ops.aten.where.self(ge_29, add_632, full_default_9);  ge_29 = add_632 = None
        mul_1033 = torch.ops.aten.mul.Tensor(where_29, exp_115);  where_29 = None
        add_635 = torch.ops.aten.add.Tensor(where_26, mul_1033);  where_26 = mul_1033 = None
        slice_9212 = torch.ops.aten.slice.Tensor(slice_scatter_1894, 1, 57, 58)
        clone_54 = torch.ops.aten.clone.default(slice_9212, memory_format = torch.contiguous_format)
        copy_685 = torch.ops.aten.copy.default(slice_9212, full_default);  slice_9212 = None
        slice_scatter_1927 = torch.ops.aten.slice_scatter.default(slice_scatter_1894, copy_685, 1, 57, 58);  slice_scatter_1894 = copy_685 = None
        add_636 = torch.ops.aten.add.Tensor(mul_1031, clone_54);  mul_1031 = clone_54 = None
        slice_9223 = torch.ops.aten.slice.Tensor(slice_scatter_1897, 1, 57, 58)
        clone_55 = torch.ops.aten.clone.default(slice_9223, memory_format = torch.contiguous_format)
        copy_687 = torch.ops.aten.copy.default(slice_9223, full_default);  slice_9223 = None
        slice_scatter_1930 = torch.ops.aten.slice_scatter.default(slice_scatter_1897, copy_687, 1, 57, 58);  slice_scatter_1897 = copy_687 = None
        add_637 = torch.ops.aten.add.Tensor(mul_1027, clone_55);  mul_1027 = clone_55 = None
        slice_9234 = torch.ops.aten.slice.Tensor(slice_scatter_1900, 1, 57, 58)
        clone_56 = torch.ops.aten.clone.default(slice_9234, memory_format = torch.contiguous_format)
        copy_689 = torch.ops.aten.copy.default(slice_9234, full_default);  slice_9234 = None
        slice_scatter_1933 = torch.ops.aten.slice_scatter.default(slice_scatter_1900, copy_689, 1, 57, 58);  slice_scatter_1900 = copy_689 = None
        add_638 = torch.ops.aten.add.Tensor(mul_1029, clone_56);  mul_1029 = clone_56 = None
        slice_9245 = torch.ops.aten.slice.Tensor(slice_scatter_1903, 1, 57, 58)
        clone_57 = torch.ops.aten.clone.default(slice_9245, memory_format = torch.contiguous_format)
        copy_691 = torch.ops.aten.copy.default(slice_9245, full_default);  slice_9245 = None
        slice_scatter_1936 = torch.ops.aten.slice_scatter.default(slice_scatter_1903, copy_691, 1, 57, 58);  slice_scatter_1903 = copy_691 = None
        add_639 = torch.ops.aten.add.Tensor(add_623, clone_57);  add_623 = clone_57 = None
        slice_9256 = torch.ops.aten.slice.Tensor(slice_scatter_1906, 1, 57, 58)
        clone_58 = torch.ops.aten.clone.default(slice_9256, memory_format = torch.contiguous_format)
        copy_693 = torch.ops.aten.copy.default(slice_9256, full_default);  slice_9256 = None
        slice_scatter_1939 = torch.ops.aten.slice_scatter.default(slice_scatter_1906, copy_693, 1, 57, 58);  slice_scatter_1906 = copy_693 = None
        slice_9267 = torch.ops.aten.slice.Tensor(slice_scatter_1909, 1, 57, 58)
        clone_59 = torch.ops.aten.clone.default(slice_9267, memory_format = torch.contiguous_format)
        copy_695 = torch.ops.aten.copy.default(slice_9267, full_default);  slice_9267 = None
        slice_scatter_1942 = torch.ops.aten.slice_scatter.default(slice_scatter_1909, copy_695, 1, 57, 58);  slice_scatter_1909 = copy_695 = None
        slice_9278 = torch.ops.aten.slice.Tensor(slice_scatter_1912, 1, 57, 58)
        clone_60 = torch.ops.aten.clone.default(slice_9278, memory_format = torch.contiguous_format)
        copy_697 = torch.ops.aten.copy.default(slice_9278, full_default);  slice_9278 = None
        slice_scatter_1945 = torch.ops.aten.slice_scatter.default(slice_scatter_1912, copy_697, 1, 57, 58);  slice_scatter_1912 = copy_697 = None
        slice_9289 = torch.ops.aten.slice.Tensor(slice_scatter_1915, 1, 57, 58)
        clone_61 = torch.ops.aten.clone.default(slice_9289, memory_format = torch.contiguous_format)
        copy_699 = torch.ops.aten.copy.default(slice_9289, full_default);  slice_9289 = None
        slice_scatter_1948 = torch.ops.aten.slice_scatter.default(slice_scatter_1915, copy_699, 1, 57, 58);  slice_scatter_1915 = copy_699 = None
        slice_9300 = torch.ops.aten.slice.Tensor(slice_scatter_1918, 1, 57, 58)
        clone_62 = torch.ops.aten.clone.default(slice_9300, memory_format = torch.contiguous_format)
        copy_701 = torch.ops.aten.copy.default(slice_9300, full_default);  slice_9300 = None
        slice_scatter_1951 = torch.ops.aten.slice_scatter.default(slice_scatter_1918, copy_701, 1, 57, 58);  slice_scatter_1918 = copy_701 = None
        add_462 = torch.ops.aten.add.Tensor(add_461, clamp_min_285)
        clamp_min_287 = torch.ops.aten.clamp_min.default(add_462, 1e-06)
        div_115 = torch.ops.aten.div.Tensor(add_461, clamp_min_287)
        sub_231 = torch.ops.aten.sub.Tensor(1.0, div_115)
        mul_811 = torch.ops.aten.mul.Tensor(sub_231, add_461)
        ge_30 = torch.ops.aten.ge.Scalar(mul_811, 1e-06);  mul_811 = None
        where_30 = torch.ops.aten.where.self(ge_30, add_639, full_default_9);  ge_30 = add_639 = None
        mul_1034 = torch.ops.aten.mul.Tensor(where_30, sub_231);  sub_231 = None
        mul_1035 = torch.ops.aten.mul.Tensor(where_30, add_461);  where_30 = add_461 = None
        neg_18 = torch.ops.aten.neg.default(mul_1035);  mul_1035 = None
        add_640 = torch.ops.aten.add.Tensor(clone_62, neg_18);  clone_62 = neg_18 = None
        mul_1036 = torch.ops.aten.mul.Tensor(clone_58, exp_115);  clone_58 = exp_115 = None
        add_641 = torch.ops.aten.add.Tensor(add_635, mul_1036);  add_635 = mul_1036 = None
        where_31 = torch.ops.aten.where.self(logical_and_6, add_641, full_default_9);  logical_and_6 = add_641 = None
        mul_1037 = torch.ops.aten.mul.Tensor(where_31, 0.02)
        slice_7676 = torch.ops.aten.slice.Tensor(primals_4, 1, 57, 58)
        mul_808 = torch.ops.aten.mul.Tensor(add_456, slice_7676);  add_456 = None
        mul_1038 = torch.ops.aten.mul.Tensor(mul_1037, mul_808);  mul_808 = None
        sub_228 = torch.ops.aten.sub.Tensor(div_114, 1.0)
        mul_1039 = torch.ops.aten.mul.Tensor(mul_1037, sub_228);  mul_1037 = None
        mul_1040 = torch.ops.aten.mul.Tensor(mul_1039, slice_7676);  mul_1039 = slice_7676 = None
        add_642 = torch.ops.aten.add.Tensor(add_636, mul_1040);  add_636 = mul_1040 = None
        div_165 = torch.ops.aten.div.Tensor(div_115, clamp_min_287);  div_115 = None
        neg_19 = torch.ops.aten.neg.default(add_640)
        mul_1041 = torch.ops.aten.mul.Tensor(neg_19, div_165);  neg_19 = div_165 = None
        div_166 = torch.ops.aten.div.Tensor(add_640, clamp_min_287);  add_640 = clamp_min_287 = None
        add_643 = torch.ops.aten.add.Tensor(mul_1034, div_166);  mul_1034 = div_166 = None
        ge_32 = torch.ops.aten.ge.Scalar(add_462, 1e-06);  add_462 = None
        where_32 = torch.ops.aten.where.self(ge_32, mul_1041, full_default_9);  ge_32 = mul_1041 = None
        add_644 = torch.ops.aten.add.Tensor(add_643, where_32);  add_643 = None
        add_645 = torch.ops.aten.add.Tensor(clone_59, where_32);  clone_59 = where_32 = None
        mul_1042 = torch.ops.aten.mul.Tensor(add_644, 0.25)
        add_646 = torch.ops.aten.add.Tensor(clone_60, mul_1042);  clone_60 = mul_1042 = None
        sub_262 = torch.ops.aten.sub.Tensor(1, sigmoid_57)
        mul_1043 = torch.ops.aten.mul.Tensor(sigmoid_57, sub_262);  sigmoid_57 = sub_262 = None
        mul_1044 = torch.ops.aten.mul.Tensor(add_646, mul_1043);  add_646 = mul_1043 = None
        mul_1045 = torch.ops.aten.mul.Tensor(mul_1044, 2.0)
        add_647 = torch.ops.aten.add.Tensor(add_637, mul_1045);  add_637 = mul_1045 = None
        mul_1046 = torch.ops.aten.mul.Tensor(mul_1044, 4.0);  mul_1044 = None
        add_648 = torch.ops.aten.add.Tensor(add_638, mul_1046);  add_638 = mul_1046 = None
        where_33 = torch.ops.aten.where.self(ge_33, add_647, full_default_9);  ge_33 = add_647 = None
        mul_1047 = torch.ops.aten.mul.Tensor(where_33, 0.05)
        mul_1048 = torch.ops.aten.mul.Tensor(mul_1047, sub_228);  mul_1047 = sub_228 = None
        add_649 = torch.ops.aten.add.Tensor(mul_1038, mul_1048);  mul_1038 = None
        add_650 = torch.ops.aten.add.Tensor(add_649, mul_1048);  add_649 = mul_1048 = None
        mul_1050 = torch.ops.aten.mul.Tensor(where_33, 0.95);  where_33 = None
        add_651 = torch.ops.aten.add.Tensor(clone_61, add_650);  clone_61 = add_650 = None
        mul_1051 = torch.ops.aten.mul.Tensor(add_648, 0.05)
        add_652 = torch.ops.aten.add.Tensor(add_651, mul_1051);  add_651 = mul_1051 = None
        mul_1052 = torch.ops.aten.mul.Tensor(add_648, 0.95);  add_648 = None
        convert_element_type_6 = torch.ops.prims.convert_element_type.default(add_642, torch.bfloat16)
        mul_1053 = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.05);  convert_element_type_6 = None
        mul_1054 = torch.ops.aten.mul.Tensor(add_642, 0.95);  add_642 = None
        div_168 = torch.ops.aten.div.Tensor(div_114, clamp_min_285);  div_114 = None
        neg_20 = torch.ops.aten.neg.default(add_652)
        mul_1055 = torch.ops.aten.mul.Tensor(neg_20, div_168);  neg_20 = div_168 = None
        div_169 = torch.ops.aten.div.Tensor(add_652, clamp_min_285);  add_652 = clamp_min_285 = None
        add_653 = torch.ops.aten.add.Tensor(add_645, mul_1055);  add_645 = mul_1055 = None
        slice_scatter_1954 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1053, 1, 57, 58);  mul_1053 = None
        add_654 = torch.ops.aten.add.Tensor(add_633, slice_scatter_1954);  add_633 = slice_scatter_1954 = None
        slice_scatter_1957 = torch.ops.aten.slice_scatter.default(full_default_17, div_169, 1, 57, 58);  div_169 = None
        add_655 = torch.ops.aten.add.Tensor(add_634, slice_scatter_1957);  add_634 = slice_scatter_1957 = None
        ge_34 = torch.ops.aten.ge.Scalar(exp_113, 1e-06)
        where_34 = torch.ops.aten.where.self(ge_34, add_653, full_default_9);  ge_34 = add_653 = None
        mul_1056 = torch.ops.aten.mul.Tensor(where_34, exp_113);  where_34 = None
        add_656 = torch.ops.aten.add.Tensor(where_31, mul_1056);  where_31 = mul_1056 = None
        slice_9311 = torch.ops.aten.slice.Tensor(slice_scatter_1927, 1, 56, 57)
        clone_63 = torch.ops.aten.clone.default(slice_9311, memory_format = torch.contiguous_format)
        copy_703 = torch.ops.aten.copy.default(slice_9311, full_default);  slice_9311 = None
        slice_scatter_1960 = torch.ops.aten.slice_scatter.default(slice_scatter_1927, copy_703, 1, 56, 57);  slice_scatter_1927 = copy_703 = None
        add_657 = torch.ops.aten.add.Tensor(mul_1054, clone_63);  mul_1054 = clone_63 = None
        slice_9322 = torch.ops.aten.slice.Tensor(slice_scatter_1930, 1, 56, 57)
        clone_64 = torch.ops.aten.clone.default(slice_9322, memory_format = torch.contiguous_format)
        copy_705 = torch.ops.aten.copy.default(slice_9322, full_default);  slice_9322 = None
        slice_scatter_1963 = torch.ops.aten.slice_scatter.default(slice_scatter_1930, copy_705, 1, 56, 57);  slice_scatter_1930 = copy_705 = None
        add_658 = torch.ops.aten.add.Tensor(mul_1050, clone_64);  mul_1050 = clone_64 = None
        slice_9333 = torch.ops.aten.slice.Tensor(slice_scatter_1933, 1, 56, 57)
        clone_65 = torch.ops.aten.clone.default(slice_9333, memory_format = torch.contiguous_format)
        copy_707 = torch.ops.aten.copy.default(slice_9333, full_default);  slice_9333 = None
        slice_scatter_1966 = torch.ops.aten.slice_scatter.default(slice_scatter_1933, copy_707, 1, 56, 57);  slice_scatter_1933 = copy_707 = None
        add_659 = torch.ops.aten.add.Tensor(mul_1052, clone_65);  mul_1052 = clone_65 = None
        slice_9344 = torch.ops.aten.slice.Tensor(slice_scatter_1936, 1, 56, 57)
        clone_66 = torch.ops.aten.clone.default(slice_9344, memory_format = torch.contiguous_format)
        copy_709 = torch.ops.aten.copy.default(slice_9344, full_default);  slice_9344 = None
        slice_scatter_1969 = torch.ops.aten.slice_scatter.default(slice_scatter_1936, copy_709, 1, 56, 57);  slice_scatter_1936 = copy_709 = None
        add_660 = torch.ops.aten.add.Tensor(add_644, clone_66);  add_644 = clone_66 = None
        slice_9355 = torch.ops.aten.slice.Tensor(slice_scatter_1939, 1, 56, 57)
        clone_67 = torch.ops.aten.clone.default(slice_9355, memory_format = torch.contiguous_format)
        copy_711 = torch.ops.aten.copy.default(slice_9355, full_default);  slice_9355 = None
        slice_scatter_1972 = torch.ops.aten.slice_scatter.default(slice_scatter_1939, copy_711, 1, 56, 57);  slice_scatter_1939 = copy_711 = None
        slice_9366 = torch.ops.aten.slice.Tensor(slice_scatter_1942, 1, 56, 57)
        clone_68 = torch.ops.aten.clone.default(slice_9366, memory_format = torch.contiguous_format)
        copy_713 = torch.ops.aten.copy.default(slice_9366, full_default);  slice_9366 = None
        slice_scatter_1975 = torch.ops.aten.slice_scatter.default(slice_scatter_1942, copy_713, 1, 56, 57);  slice_scatter_1942 = copy_713 = None
        slice_9377 = torch.ops.aten.slice.Tensor(slice_scatter_1945, 1, 56, 57)
        clone_69 = torch.ops.aten.clone.default(slice_9377, memory_format = torch.contiguous_format)
        copy_715 = torch.ops.aten.copy.default(slice_9377, full_default);  slice_9377 = None
        slice_scatter_1978 = torch.ops.aten.slice_scatter.default(slice_scatter_1945, copy_715, 1, 56, 57);  slice_scatter_1945 = copy_715 = None
        slice_9388 = torch.ops.aten.slice.Tensor(slice_scatter_1948, 1, 56, 57)
        clone_70 = torch.ops.aten.clone.default(slice_9388, memory_format = torch.contiguous_format)
        copy_717 = torch.ops.aten.copy.default(slice_9388, full_default);  slice_9388 = None
        slice_scatter_1981 = torch.ops.aten.slice_scatter.default(slice_scatter_1948, copy_717, 1, 56, 57);  slice_scatter_1948 = copy_717 = None
        slice_9399 = torch.ops.aten.slice.Tensor(slice_scatter_1951, 1, 56, 57)
        clone_71 = torch.ops.aten.clone.default(slice_9399, memory_format = torch.contiguous_format)
        copy_719 = torch.ops.aten.copy.default(slice_9399, full_default);  slice_9399 = None
        slice_scatter_1984 = torch.ops.aten.slice_scatter.default(slice_scatter_1951, copy_719, 1, 56, 57);  slice_scatter_1951 = copy_719 = None
        add_454 = torch.ops.aten.add.Tensor(add_453, clamp_min_280)
        clamp_min_282 = torch.ops.aten.clamp_min.default(add_454, 1e-06)
        div_113 = torch.ops.aten.div.Tensor(add_453, clamp_min_282)
        sub_227 = torch.ops.aten.sub.Tensor(1.0, div_113)
        mul_797 = torch.ops.aten.mul.Tensor(sub_227, add_453)
        ge_35 = torch.ops.aten.ge.Scalar(mul_797, 1e-06);  mul_797 = None
        where_35 = torch.ops.aten.where.self(ge_35, add_660, full_default_9);  ge_35 = add_660 = None
        mul_1057 = torch.ops.aten.mul.Tensor(where_35, sub_227);  sub_227 = None
        mul_1058 = torch.ops.aten.mul.Tensor(where_35, add_453);  where_35 = add_453 = None
        neg_21 = torch.ops.aten.neg.default(mul_1058);  mul_1058 = None
        add_661 = torch.ops.aten.add.Tensor(clone_71, neg_21);  clone_71 = neg_21 = None
        mul_1059 = torch.ops.aten.mul.Tensor(clone_67, exp_113);  clone_67 = exp_113 = None
        add_662 = torch.ops.aten.add.Tensor(add_656, mul_1059);  add_656 = mul_1059 = None
        where_36 = torch.ops.aten.where.self(logical_and_7, add_662, full_default_9);  logical_and_7 = add_662 = None
        mul_1060 = torch.ops.aten.mul.Tensor(where_36, 0.02)
        slice_7541 = torch.ops.aten.slice.Tensor(primals_4, 1, 56, 57)
        mul_794 = torch.ops.aten.mul.Tensor(add_448, slice_7541);  add_448 = None
        mul_1061 = torch.ops.aten.mul.Tensor(mul_1060, mul_794);  mul_794 = None
        sub_224 = torch.ops.aten.sub.Tensor(div_112, 1.0)
        mul_1062 = torch.ops.aten.mul.Tensor(mul_1060, sub_224);  mul_1060 = None
        mul_1063 = torch.ops.aten.mul.Tensor(mul_1062, slice_7541);  mul_1062 = slice_7541 = None
        add_663 = torch.ops.aten.add.Tensor(add_657, mul_1063);  add_657 = mul_1063 = None
        div_171 = torch.ops.aten.div.Tensor(div_113, clamp_min_282);  div_113 = None
        neg_22 = torch.ops.aten.neg.default(add_661)
        mul_1064 = torch.ops.aten.mul.Tensor(neg_22, div_171);  neg_22 = div_171 = None
        div_172 = torch.ops.aten.div.Tensor(add_661, clamp_min_282);  add_661 = clamp_min_282 = None
        add_664 = torch.ops.aten.add.Tensor(mul_1057, div_172);  mul_1057 = div_172 = None
        ge_37 = torch.ops.aten.ge.Scalar(add_454, 1e-06);  add_454 = None
        where_37 = torch.ops.aten.where.self(ge_37, mul_1064, full_default_9);  ge_37 = mul_1064 = None
        add_665 = torch.ops.aten.add.Tensor(add_664, where_37);  add_664 = None
        add_666 = torch.ops.aten.add.Tensor(clone_68, where_37);  clone_68 = where_37 = None
        mul_1065 = torch.ops.aten.mul.Tensor(add_665, 0.25)
        add_667 = torch.ops.aten.add.Tensor(clone_69, mul_1065);  clone_69 = mul_1065 = None
        sub_263 = torch.ops.aten.sub.Tensor(1, sigmoid_56)
        mul_1066 = torch.ops.aten.mul.Tensor(sigmoid_56, sub_263);  sigmoid_56 = sub_263 = None
        mul_1067 = torch.ops.aten.mul.Tensor(add_667, mul_1066);  add_667 = mul_1066 = None
        mul_1068 = torch.ops.aten.mul.Tensor(mul_1067, 2.0)
        add_668 = torch.ops.aten.add.Tensor(add_658, mul_1068);  add_658 = mul_1068 = None
        mul_1069 = torch.ops.aten.mul.Tensor(mul_1067, 4.0);  mul_1067 = None
        add_669 = torch.ops.aten.add.Tensor(add_659, mul_1069);  add_659 = mul_1069 = None
        where_38 = torch.ops.aten.where.self(ge_38, add_668, full_default_9);  ge_38 = add_668 = None
        mul_1070 = torch.ops.aten.mul.Tensor(where_38, 0.05)
        mul_1071 = torch.ops.aten.mul.Tensor(mul_1070, sub_224);  mul_1070 = sub_224 = None
        add_670 = torch.ops.aten.add.Tensor(mul_1061, mul_1071);  mul_1061 = None
        add_671 = torch.ops.aten.add.Tensor(add_670, mul_1071);  add_670 = mul_1071 = None
        mul_1073 = torch.ops.aten.mul.Tensor(where_38, 0.95);  where_38 = None
        add_672 = torch.ops.aten.add.Tensor(clone_70, add_671);  clone_70 = add_671 = None
        mul_1074 = torch.ops.aten.mul.Tensor(add_669, 0.05)
        add_673 = torch.ops.aten.add.Tensor(add_672, mul_1074);  add_672 = mul_1074 = None
        mul_1075 = torch.ops.aten.mul.Tensor(add_669, 0.95);  add_669 = None
        convert_element_type_7 = torch.ops.prims.convert_element_type.default(add_663, torch.bfloat16)
        mul_1076 = torch.ops.aten.mul.Tensor(convert_element_type_7, 0.05);  convert_element_type_7 = None
        mul_1077 = torch.ops.aten.mul.Tensor(add_663, 0.95);  add_663 = None
        div_174 = torch.ops.aten.div.Tensor(div_112, clamp_min_280);  div_112 = None
        neg_23 = torch.ops.aten.neg.default(add_673)
        mul_1078 = torch.ops.aten.mul.Tensor(neg_23, div_174);  neg_23 = div_174 = None
        div_175 = torch.ops.aten.div.Tensor(add_673, clamp_min_280);  add_673 = clamp_min_280 = None
        add_674 = torch.ops.aten.add.Tensor(add_666, mul_1078);  add_666 = mul_1078 = None
        slice_scatter_1987 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1076, 1, 56, 57);  mul_1076 = None
        add_675 = torch.ops.aten.add.Tensor(add_654, slice_scatter_1987);  add_654 = slice_scatter_1987 = None
        slice_scatter_1990 = torch.ops.aten.slice_scatter.default(full_default_17, div_175, 1, 56, 57);  div_175 = None
        add_676 = torch.ops.aten.add.Tensor(add_655, slice_scatter_1990);  add_655 = slice_scatter_1990 = None
        ge_39 = torch.ops.aten.ge.Scalar(exp_111, 1e-06)
        where_39 = torch.ops.aten.where.self(ge_39, add_674, full_default_9);  ge_39 = add_674 = None
        mul_1079 = torch.ops.aten.mul.Tensor(where_39, exp_111);  where_39 = None
        add_677 = torch.ops.aten.add.Tensor(where_36, mul_1079);  where_36 = mul_1079 = None
        slice_9410 = torch.ops.aten.slice.Tensor(slice_scatter_1960, 1, 55, 56)
        clone_72 = torch.ops.aten.clone.default(slice_9410, memory_format = torch.contiguous_format)
        copy_721 = torch.ops.aten.copy.default(slice_9410, full_default);  slice_9410 = None
        slice_scatter_1993 = torch.ops.aten.slice_scatter.default(slice_scatter_1960, copy_721, 1, 55, 56);  slice_scatter_1960 = copy_721 = None
        add_678 = torch.ops.aten.add.Tensor(mul_1077, clone_72);  mul_1077 = clone_72 = None
        slice_9421 = torch.ops.aten.slice.Tensor(slice_scatter_1963, 1, 55, 56)
        clone_73 = torch.ops.aten.clone.default(slice_9421, memory_format = torch.contiguous_format)
        copy_723 = torch.ops.aten.copy.default(slice_9421, full_default);  slice_9421 = None
        slice_scatter_1996 = torch.ops.aten.slice_scatter.default(slice_scatter_1963, copy_723, 1, 55, 56);  slice_scatter_1963 = copy_723 = None
        add_679 = torch.ops.aten.add.Tensor(mul_1073, clone_73);  mul_1073 = clone_73 = None
        slice_9432 = torch.ops.aten.slice.Tensor(slice_scatter_1966, 1, 55, 56)
        clone_74 = torch.ops.aten.clone.default(slice_9432, memory_format = torch.contiguous_format)
        copy_725 = torch.ops.aten.copy.default(slice_9432, full_default);  slice_9432 = None
        slice_scatter_1999 = torch.ops.aten.slice_scatter.default(slice_scatter_1966, copy_725, 1, 55, 56);  slice_scatter_1966 = copy_725 = None
        add_680 = torch.ops.aten.add.Tensor(mul_1075, clone_74);  mul_1075 = clone_74 = None
        slice_9443 = torch.ops.aten.slice.Tensor(slice_scatter_1969, 1, 55, 56)
        clone_75 = torch.ops.aten.clone.default(slice_9443, memory_format = torch.contiguous_format)
        copy_727 = torch.ops.aten.copy.default(slice_9443, full_default);  slice_9443 = None
        slice_scatter_2002 = torch.ops.aten.slice_scatter.default(slice_scatter_1969, copy_727, 1, 55, 56);  slice_scatter_1969 = copy_727 = None
        add_681 = torch.ops.aten.add.Tensor(add_665, clone_75);  add_665 = clone_75 = None
        slice_9454 = torch.ops.aten.slice.Tensor(slice_scatter_1972, 1, 55, 56)
        clone_76 = torch.ops.aten.clone.default(slice_9454, memory_format = torch.contiguous_format)
        copy_729 = torch.ops.aten.copy.default(slice_9454, full_default);  slice_9454 = None
        slice_scatter_2005 = torch.ops.aten.slice_scatter.default(slice_scatter_1972, copy_729, 1, 55, 56);  slice_scatter_1972 = copy_729 = None
        slice_9465 = torch.ops.aten.slice.Tensor(slice_scatter_1975, 1, 55, 56)
        clone_77 = torch.ops.aten.clone.default(slice_9465, memory_format = torch.contiguous_format)
        copy_731 = torch.ops.aten.copy.default(slice_9465, full_default);  slice_9465 = None
        slice_scatter_2008 = torch.ops.aten.slice_scatter.default(slice_scatter_1975, copy_731, 1, 55, 56);  slice_scatter_1975 = copy_731 = None
        slice_9476 = torch.ops.aten.slice.Tensor(slice_scatter_1978, 1, 55, 56)
        clone_78 = torch.ops.aten.clone.default(slice_9476, memory_format = torch.contiguous_format)
        copy_733 = torch.ops.aten.copy.default(slice_9476, full_default);  slice_9476 = None
        slice_scatter_2011 = torch.ops.aten.slice_scatter.default(slice_scatter_1978, copy_733, 1, 55, 56);  slice_scatter_1978 = copy_733 = None
        slice_9487 = torch.ops.aten.slice.Tensor(slice_scatter_1981, 1, 55, 56)
        clone_79 = torch.ops.aten.clone.default(slice_9487, memory_format = torch.contiguous_format)
        copy_735 = torch.ops.aten.copy.default(slice_9487, full_default);  slice_9487 = None
        slice_scatter_2014 = torch.ops.aten.slice_scatter.default(slice_scatter_1981, copy_735, 1, 55, 56);  slice_scatter_1981 = copy_735 = None
        slice_9498 = torch.ops.aten.slice.Tensor(slice_scatter_1984, 1, 55, 56)
        clone_80 = torch.ops.aten.clone.default(slice_9498, memory_format = torch.contiguous_format)
        copy_737 = torch.ops.aten.copy.default(slice_9498, full_default);  slice_9498 = None
        slice_scatter_2017 = torch.ops.aten.slice_scatter.default(slice_scatter_1984, copy_737, 1, 55, 56);  slice_scatter_1984 = copy_737 = None
        add_446 = torch.ops.aten.add.Tensor(add_445, clamp_min_275)
        clamp_min_277 = torch.ops.aten.clamp_min.default(add_446, 1e-06)
        div_111 = torch.ops.aten.div.Tensor(add_445, clamp_min_277)
        sub_223 = torch.ops.aten.sub.Tensor(1.0, div_111)
        mul_783 = torch.ops.aten.mul.Tensor(sub_223, add_445)
        ge_40 = torch.ops.aten.ge.Scalar(mul_783, 1e-06);  mul_783 = None
        where_40 = torch.ops.aten.where.self(ge_40, add_681, full_default_9);  ge_40 = add_681 = None
        mul_1080 = torch.ops.aten.mul.Tensor(where_40, sub_223);  sub_223 = None
        mul_1081 = torch.ops.aten.mul.Tensor(where_40, add_445);  where_40 = add_445 = None
        neg_24 = torch.ops.aten.neg.default(mul_1081);  mul_1081 = None
        add_682 = torch.ops.aten.add.Tensor(clone_80, neg_24);  clone_80 = neg_24 = None
        mul_1082 = torch.ops.aten.mul.Tensor(clone_76, exp_111);  clone_76 = exp_111 = None
        add_683 = torch.ops.aten.add.Tensor(add_677, mul_1082);  add_677 = mul_1082 = None
        where_41 = torch.ops.aten.where.self(logical_and_8, add_683, full_default_9);  logical_and_8 = add_683 = None
        mul_1083 = torch.ops.aten.mul.Tensor(where_41, 0.02)
        slice_7406 = torch.ops.aten.slice.Tensor(primals_4, 1, 55, 56)
        mul_780 = torch.ops.aten.mul.Tensor(add_440, slice_7406);  add_440 = None
        mul_1084 = torch.ops.aten.mul.Tensor(mul_1083, mul_780);  mul_780 = None
        sub_220 = torch.ops.aten.sub.Tensor(div_110, 1.0)
        mul_1085 = torch.ops.aten.mul.Tensor(mul_1083, sub_220);  mul_1083 = None
        mul_1086 = torch.ops.aten.mul.Tensor(mul_1085, slice_7406);  mul_1085 = slice_7406 = None
        add_684 = torch.ops.aten.add.Tensor(add_678, mul_1086);  add_678 = mul_1086 = None
        div_177 = torch.ops.aten.div.Tensor(div_111, clamp_min_277);  div_111 = None
        neg_25 = torch.ops.aten.neg.default(add_682)
        mul_1087 = torch.ops.aten.mul.Tensor(neg_25, div_177);  neg_25 = div_177 = None
        div_178 = torch.ops.aten.div.Tensor(add_682, clamp_min_277);  add_682 = clamp_min_277 = None
        add_685 = torch.ops.aten.add.Tensor(mul_1080, div_178);  mul_1080 = div_178 = None
        ge_42 = torch.ops.aten.ge.Scalar(add_446, 1e-06);  add_446 = None
        where_42 = torch.ops.aten.where.self(ge_42, mul_1087, full_default_9);  ge_42 = mul_1087 = None
        add_686 = torch.ops.aten.add.Tensor(add_685, where_42);  add_685 = None
        add_687 = torch.ops.aten.add.Tensor(clone_77, where_42);  clone_77 = where_42 = None
        mul_1088 = torch.ops.aten.mul.Tensor(add_686, 0.25)
        add_688 = torch.ops.aten.add.Tensor(clone_78, mul_1088);  clone_78 = mul_1088 = None
        sub_264 = torch.ops.aten.sub.Tensor(1, sigmoid_55)
        mul_1089 = torch.ops.aten.mul.Tensor(sigmoid_55, sub_264);  sigmoid_55 = sub_264 = None
        mul_1090 = torch.ops.aten.mul.Tensor(add_688, mul_1089);  add_688 = mul_1089 = None
        mul_1091 = torch.ops.aten.mul.Tensor(mul_1090, 2.0)
        add_689 = torch.ops.aten.add.Tensor(add_679, mul_1091);  add_679 = mul_1091 = None
        mul_1092 = torch.ops.aten.mul.Tensor(mul_1090, 4.0);  mul_1090 = None
        add_690 = torch.ops.aten.add.Tensor(add_680, mul_1092);  add_680 = mul_1092 = None
        where_43 = torch.ops.aten.where.self(ge_43, add_689, full_default_9);  ge_43 = add_689 = None
        mul_1093 = torch.ops.aten.mul.Tensor(where_43, 0.05)
        mul_1094 = torch.ops.aten.mul.Tensor(mul_1093, sub_220);  mul_1093 = sub_220 = None
        add_691 = torch.ops.aten.add.Tensor(mul_1084, mul_1094);  mul_1084 = None
        add_692 = torch.ops.aten.add.Tensor(add_691, mul_1094);  add_691 = mul_1094 = None
        mul_1096 = torch.ops.aten.mul.Tensor(where_43, 0.95);  where_43 = None
        add_693 = torch.ops.aten.add.Tensor(clone_79, add_692);  clone_79 = add_692 = None
        mul_1097 = torch.ops.aten.mul.Tensor(add_690, 0.05)
        add_694 = torch.ops.aten.add.Tensor(add_693, mul_1097);  add_693 = mul_1097 = None
        mul_1098 = torch.ops.aten.mul.Tensor(add_690, 0.95);  add_690 = None
        convert_element_type_8 = torch.ops.prims.convert_element_type.default(add_684, torch.bfloat16)
        mul_1099 = torch.ops.aten.mul.Tensor(convert_element_type_8, 0.05);  convert_element_type_8 = None
        mul_1100 = torch.ops.aten.mul.Tensor(add_684, 0.95);  add_684 = None
        div_180 = torch.ops.aten.div.Tensor(div_110, clamp_min_275);  div_110 = None
        neg_26 = torch.ops.aten.neg.default(add_694)
        mul_1101 = torch.ops.aten.mul.Tensor(neg_26, div_180);  neg_26 = div_180 = None
        div_181 = torch.ops.aten.div.Tensor(add_694, clamp_min_275);  add_694 = clamp_min_275 = None
        add_695 = torch.ops.aten.add.Tensor(add_687, mul_1101);  add_687 = mul_1101 = None
        slice_scatter_2020 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1099, 1, 55, 56);  mul_1099 = None
        add_696 = torch.ops.aten.add.Tensor(add_675, slice_scatter_2020);  add_675 = slice_scatter_2020 = None
        slice_scatter_2023 = torch.ops.aten.slice_scatter.default(full_default_17, div_181, 1, 55, 56);  div_181 = None
        add_697 = torch.ops.aten.add.Tensor(add_676, slice_scatter_2023);  add_676 = slice_scatter_2023 = None
        ge_44 = torch.ops.aten.ge.Scalar(exp_109, 1e-06)
        where_44 = torch.ops.aten.where.self(ge_44, add_695, full_default_9);  ge_44 = add_695 = None
        mul_1102 = torch.ops.aten.mul.Tensor(where_44, exp_109);  where_44 = None
        add_698 = torch.ops.aten.add.Tensor(where_41, mul_1102);  where_41 = mul_1102 = None
        slice_9509 = torch.ops.aten.slice.Tensor(slice_scatter_1993, 1, 54, 55)
        clone_81 = torch.ops.aten.clone.default(slice_9509, memory_format = torch.contiguous_format)
        copy_739 = torch.ops.aten.copy.default(slice_9509, full_default);  slice_9509 = None
        slice_scatter_2026 = torch.ops.aten.slice_scatter.default(slice_scatter_1993, copy_739, 1, 54, 55);  slice_scatter_1993 = copy_739 = None
        add_699 = torch.ops.aten.add.Tensor(mul_1100, clone_81);  mul_1100 = clone_81 = None
        slice_9520 = torch.ops.aten.slice.Tensor(slice_scatter_1996, 1, 54, 55)
        clone_82 = torch.ops.aten.clone.default(slice_9520, memory_format = torch.contiguous_format)
        copy_741 = torch.ops.aten.copy.default(slice_9520, full_default);  slice_9520 = None
        slice_scatter_2029 = torch.ops.aten.slice_scatter.default(slice_scatter_1996, copy_741, 1, 54, 55);  slice_scatter_1996 = copy_741 = None
        add_700 = torch.ops.aten.add.Tensor(mul_1096, clone_82);  mul_1096 = clone_82 = None
        slice_9531 = torch.ops.aten.slice.Tensor(slice_scatter_1999, 1, 54, 55)
        clone_83 = torch.ops.aten.clone.default(slice_9531, memory_format = torch.contiguous_format)
        copy_743 = torch.ops.aten.copy.default(slice_9531, full_default);  slice_9531 = None
        slice_scatter_2032 = torch.ops.aten.slice_scatter.default(slice_scatter_1999, copy_743, 1, 54, 55);  slice_scatter_1999 = copy_743 = None
        add_701 = torch.ops.aten.add.Tensor(mul_1098, clone_83);  mul_1098 = clone_83 = None
        slice_9542 = torch.ops.aten.slice.Tensor(slice_scatter_2002, 1, 54, 55)
        clone_84 = torch.ops.aten.clone.default(slice_9542, memory_format = torch.contiguous_format)
        copy_745 = torch.ops.aten.copy.default(slice_9542, full_default);  slice_9542 = None
        slice_scatter_2035 = torch.ops.aten.slice_scatter.default(slice_scatter_2002, copy_745, 1, 54, 55);  slice_scatter_2002 = copy_745 = None
        add_702 = torch.ops.aten.add.Tensor(add_686, clone_84);  add_686 = clone_84 = None
        slice_9553 = torch.ops.aten.slice.Tensor(slice_scatter_2005, 1, 54, 55)
        clone_85 = torch.ops.aten.clone.default(slice_9553, memory_format = torch.contiguous_format)
        copy_747 = torch.ops.aten.copy.default(slice_9553, full_default);  slice_9553 = None
        slice_scatter_2038 = torch.ops.aten.slice_scatter.default(slice_scatter_2005, copy_747, 1, 54, 55);  slice_scatter_2005 = copy_747 = None
        slice_9564 = torch.ops.aten.slice.Tensor(slice_scatter_2008, 1, 54, 55)
        clone_86 = torch.ops.aten.clone.default(slice_9564, memory_format = torch.contiguous_format)
        copy_749 = torch.ops.aten.copy.default(slice_9564, full_default);  slice_9564 = None
        slice_scatter_2041 = torch.ops.aten.slice_scatter.default(slice_scatter_2008, copy_749, 1, 54, 55);  slice_scatter_2008 = copy_749 = None
        slice_9575 = torch.ops.aten.slice.Tensor(slice_scatter_2011, 1, 54, 55)
        clone_87 = torch.ops.aten.clone.default(slice_9575, memory_format = torch.contiguous_format)
        copy_751 = torch.ops.aten.copy.default(slice_9575, full_default);  slice_9575 = None
        slice_scatter_2044 = torch.ops.aten.slice_scatter.default(slice_scatter_2011, copy_751, 1, 54, 55);  slice_scatter_2011 = copy_751 = None
        slice_9586 = torch.ops.aten.slice.Tensor(slice_scatter_2014, 1, 54, 55)
        clone_88 = torch.ops.aten.clone.default(slice_9586, memory_format = torch.contiguous_format)
        copy_753 = torch.ops.aten.copy.default(slice_9586, full_default);  slice_9586 = None
        slice_scatter_2047 = torch.ops.aten.slice_scatter.default(slice_scatter_2014, copy_753, 1, 54, 55);  slice_scatter_2014 = copy_753 = None
        slice_9597 = torch.ops.aten.slice.Tensor(slice_scatter_2017, 1, 54, 55)
        clone_89 = torch.ops.aten.clone.default(slice_9597, memory_format = torch.contiguous_format)
        copy_755 = torch.ops.aten.copy.default(slice_9597, full_default);  slice_9597 = None
        slice_scatter_2050 = torch.ops.aten.slice_scatter.default(slice_scatter_2017, copy_755, 1, 54, 55);  slice_scatter_2017 = copy_755 = None
        add_438 = torch.ops.aten.add.Tensor(add_437, clamp_min_270)
        clamp_min_272 = torch.ops.aten.clamp_min.default(add_438, 1e-06)
        div_109 = torch.ops.aten.div.Tensor(add_437, clamp_min_272)
        sub_219 = torch.ops.aten.sub.Tensor(1.0, div_109)
        mul_769 = torch.ops.aten.mul.Tensor(sub_219, add_437)
        ge_45 = torch.ops.aten.ge.Scalar(mul_769, 1e-06);  mul_769 = None
        where_45 = torch.ops.aten.where.self(ge_45, add_702, full_default_9);  ge_45 = add_702 = None
        mul_1103 = torch.ops.aten.mul.Tensor(where_45, sub_219);  sub_219 = None
        mul_1104 = torch.ops.aten.mul.Tensor(where_45, add_437);  where_45 = add_437 = None
        neg_27 = torch.ops.aten.neg.default(mul_1104);  mul_1104 = None
        add_703 = torch.ops.aten.add.Tensor(clone_89, neg_27);  clone_89 = neg_27 = None
        mul_1105 = torch.ops.aten.mul.Tensor(clone_85, exp_109);  clone_85 = exp_109 = None
        add_704 = torch.ops.aten.add.Tensor(add_698, mul_1105);  add_698 = mul_1105 = None
        where_46 = torch.ops.aten.where.self(logical_and_9, add_704, full_default_9);  logical_and_9 = add_704 = None
        mul_1106 = torch.ops.aten.mul.Tensor(where_46, 0.02)
        slice_7271 = torch.ops.aten.slice.Tensor(primals_4, 1, 54, 55)
        mul_766 = torch.ops.aten.mul.Tensor(add_432, slice_7271);  add_432 = None
        mul_1107 = torch.ops.aten.mul.Tensor(mul_1106, mul_766);  mul_766 = None
        sub_216 = torch.ops.aten.sub.Tensor(div_108, 1.0)
        mul_1108 = torch.ops.aten.mul.Tensor(mul_1106, sub_216);  mul_1106 = None
        mul_1109 = torch.ops.aten.mul.Tensor(mul_1108, slice_7271);  mul_1108 = slice_7271 = None
        add_705 = torch.ops.aten.add.Tensor(add_699, mul_1109);  add_699 = mul_1109 = None
        div_183 = torch.ops.aten.div.Tensor(div_109, clamp_min_272);  div_109 = None
        neg_28 = torch.ops.aten.neg.default(add_703)
        mul_1110 = torch.ops.aten.mul.Tensor(neg_28, div_183);  neg_28 = div_183 = None
        div_184 = torch.ops.aten.div.Tensor(add_703, clamp_min_272);  add_703 = clamp_min_272 = None
        add_706 = torch.ops.aten.add.Tensor(mul_1103, div_184);  mul_1103 = div_184 = None
        ge_47 = torch.ops.aten.ge.Scalar(add_438, 1e-06);  add_438 = None
        where_47 = torch.ops.aten.where.self(ge_47, mul_1110, full_default_9);  ge_47 = mul_1110 = None
        add_707 = torch.ops.aten.add.Tensor(add_706, where_47);  add_706 = None
        add_708 = torch.ops.aten.add.Tensor(clone_86, where_47);  clone_86 = where_47 = None
        mul_1111 = torch.ops.aten.mul.Tensor(add_707, 0.25)
        add_709 = torch.ops.aten.add.Tensor(clone_87, mul_1111);  clone_87 = mul_1111 = None
        sub_265 = torch.ops.aten.sub.Tensor(1, sigmoid_54)
        mul_1112 = torch.ops.aten.mul.Tensor(sigmoid_54, sub_265);  sigmoid_54 = sub_265 = None
        mul_1113 = torch.ops.aten.mul.Tensor(add_709, mul_1112);  add_709 = mul_1112 = None
        mul_1114 = torch.ops.aten.mul.Tensor(mul_1113, 2.0)
        add_710 = torch.ops.aten.add.Tensor(add_700, mul_1114);  add_700 = mul_1114 = None
        mul_1115 = torch.ops.aten.mul.Tensor(mul_1113, 4.0);  mul_1113 = None
        add_711 = torch.ops.aten.add.Tensor(add_701, mul_1115);  add_701 = mul_1115 = None
        where_48 = torch.ops.aten.where.self(ge_48, add_710, full_default_9);  ge_48 = add_710 = None
        mul_1116 = torch.ops.aten.mul.Tensor(where_48, 0.05)
        mul_1117 = torch.ops.aten.mul.Tensor(mul_1116, sub_216);  mul_1116 = sub_216 = None
        add_712 = torch.ops.aten.add.Tensor(mul_1107, mul_1117);  mul_1107 = None
        add_713 = torch.ops.aten.add.Tensor(add_712, mul_1117);  add_712 = mul_1117 = None
        mul_1119 = torch.ops.aten.mul.Tensor(where_48, 0.95);  where_48 = None
        add_714 = torch.ops.aten.add.Tensor(clone_88, add_713);  clone_88 = add_713 = None
        mul_1120 = torch.ops.aten.mul.Tensor(add_711, 0.05)
        add_715 = torch.ops.aten.add.Tensor(add_714, mul_1120);  add_714 = mul_1120 = None
        mul_1121 = torch.ops.aten.mul.Tensor(add_711, 0.95);  add_711 = None
        convert_element_type_9 = torch.ops.prims.convert_element_type.default(add_705, torch.bfloat16)
        mul_1122 = torch.ops.aten.mul.Tensor(convert_element_type_9, 0.05);  convert_element_type_9 = None
        mul_1123 = torch.ops.aten.mul.Tensor(add_705, 0.95);  add_705 = None
        div_186 = torch.ops.aten.div.Tensor(div_108, clamp_min_270);  div_108 = None
        neg_29 = torch.ops.aten.neg.default(add_715)
        mul_1124 = torch.ops.aten.mul.Tensor(neg_29, div_186);  neg_29 = div_186 = None
        div_187 = torch.ops.aten.div.Tensor(add_715, clamp_min_270);  add_715 = clamp_min_270 = None
        add_716 = torch.ops.aten.add.Tensor(add_708, mul_1124);  add_708 = mul_1124 = None
        slice_scatter_2053 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1122, 1, 54, 55);  mul_1122 = None
        add_717 = torch.ops.aten.add.Tensor(add_696, slice_scatter_2053);  add_696 = slice_scatter_2053 = None
        slice_scatter_2056 = torch.ops.aten.slice_scatter.default(full_default_17, div_187, 1, 54, 55);  div_187 = None
        add_718 = torch.ops.aten.add.Tensor(add_697, slice_scatter_2056);  add_697 = slice_scatter_2056 = None
        ge_49 = torch.ops.aten.ge.Scalar(exp_107, 1e-06)
        where_49 = torch.ops.aten.where.self(ge_49, add_716, full_default_9);  ge_49 = add_716 = None
        mul_1125 = torch.ops.aten.mul.Tensor(where_49, exp_107);  where_49 = None
        add_719 = torch.ops.aten.add.Tensor(where_46, mul_1125);  where_46 = mul_1125 = None
        slice_9608 = torch.ops.aten.slice.Tensor(slice_scatter_2026, 1, 53, 54)
        clone_90 = torch.ops.aten.clone.default(slice_9608, memory_format = torch.contiguous_format)
        copy_757 = torch.ops.aten.copy.default(slice_9608, full_default);  slice_9608 = None
        slice_scatter_2059 = torch.ops.aten.slice_scatter.default(slice_scatter_2026, copy_757, 1, 53, 54);  slice_scatter_2026 = copy_757 = None
        add_720 = torch.ops.aten.add.Tensor(mul_1123, clone_90);  mul_1123 = clone_90 = None
        slice_9619 = torch.ops.aten.slice.Tensor(slice_scatter_2029, 1, 53, 54)
        clone_91 = torch.ops.aten.clone.default(slice_9619, memory_format = torch.contiguous_format)
        copy_759 = torch.ops.aten.copy.default(slice_9619, full_default);  slice_9619 = None
        slice_scatter_2062 = torch.ops.aten.slice_scatter.default(slice_scatter_2029, copy_759, 1, 53, 54);  slice_scatter_2029 = copy_759 = None
        add_721 = torch.ops.aten.add.Tensor(mul_1119, clone_91);  mul_1119 = clone_91 = None
        slice_9630 = torch.ops.aten.slice.Tensor(slice_scatter_2032, 1, 53, 54)
        clone_92 = torch.ops.aten.clone.default(slice_9630, memory_format = torch.contiguous_format)
        copy_761 = torch.ops.aten.copy.default(slice_9630, full_default);  slice_9630 = None
        slice_scatter_2065 = torch.ops.aten.slice_scatter.default(slice_scatter_2032, copy_761, 1, 53, 54);  slice_scatter_2032 = copy_761 = None
        add_722 = torch.ops.aten.add.Tensor(mul_1121, clone_92);  mul_1121 = clone_92 = None
        slice_9641 = torch.ops.aten.slice.Tensor(slice_scatter_2035, 1, 53, 54)
        clone_93 = torch.ops.aten.clone.default(slice_9641, memory_format = torch.contiguous_format)
        copy_763 = torch.ops.aten.copy.default(slice_9641, full_default);  slice_9641 = None
        slice_scatter_2068 = torch.ops.aten.slice_scatter.default(slice_scatter_2035, copy_763, 1, 53, 54);  slice_scatter_2035 = copy_763 = None
        add_723 = torch.ops.aten.add.Tensor(add_707, clone_93);  add_707 = clone_93 = None
        slice_9652 = torch.ops.aten.slice.Tensor(slice_scatter_2038, 1, 53, 54)
        clone_94 = torch.ops.aten.clone.default(slice_9652, memory_format = torch.contiguous_format)
        copy_765 = torch.ops.aten.copy.default(slice_9652, full_default);  slice_9652 = None
        slice_scatter_2071 = torch.ops.aten.slice_scatter.default(slice_scatter_2038, copy_765, 1, 53, 54);  slice_scatter_2038 = copy_765 = None
        slice_9663 = torch.ops.aten.slice.Tensor(slice_scatter_2041, 1, 53, 54)
        clone_95 = torch.ops.aten.clone.default(slice_9663, memory_format = torch.contiguous_format)
        copy_767 = torch.ops.aten.copy.default(slice_9663, full_default);  slice_9663 = None
        slice_scatter_2074 = torch.ops.aten.slice_scatter.default(slice_scatter_2041, copy_767, 1, 53, 54);  slice_scatter_2041 = copy_767 = None
        slice_9674 = torch.ops.aten.slice.Tensor(slice_scatter_2044, 1, 53, 54)
        clone_96 = torch.ops.aten.clone.default(slice_9674, memory_format = torch.contiguous_format)
        copy_769 = torch.ops.aten.copy.default(slice_9674, full_default);  slice_9674 = None
        slice_scatter_2077 = torch.ops.aten.slice_scatter.default(slice_scatter_2044, copy_769, 1, 53, 54);  slice_scatter_2044 = copy_769 = None
        slice_9685 = torch.ops.aten.slice.Tensor(slice_scatter_2047, 1, 53, 54)
        clone_97 = torch.ops.aten.clone.default(slice_9685, memory_format = torch.contiguous_format)
        copy_771 = torch.ops.aten.copy.default(slice_9685, full_default);  slice_9685 = None
        slice_scatter_2080 = torch.ops.aten.slice_scatter.default(slice_scatter_2047, copy_771, 1, 53, 54);  slice_scatter_2047 = copy_771 = None
        slice_9696 = torch.ops.aten.slice.Tensor(slice_scatter_2050, 1, 53, 54)
        clone_98 = torch.ops.aten.clone.default(slice_9696, memory_format = torch.contiguous_format)
        copy_773 = torch.ops.aten.copy.default(slice_9696, full_default);  slice_9696 = None
        slice_scatter_2083 = torch.ops.aten.slice_scatter.default(slice_scatter_2050, copy_773, 1, 53, 54);  slice_scatter_2050 = copy_773 = None
        add_430 = torch.ops.aten.add.Tensor(add_429, clamp_min_265)
        clamp_min_267 = torch.ops.aten.clamp_min.default(add_430, 1e-06)
        div_107 = torch.ops.aten.div.Tensor(add_429, clamp_min_267)
        sub_215 = torch.ops.aten.sub.Tensor(1.0, div_107)
        mul_755 = torch.ops.aten.mul.Tensor(sub_215, add_429)
        ge_50 = torch.ops.aten.ge.Scalar(mul_755, 1e-06);  mul_755 = None
        where_50 = torch.ops.aten.where.self(ge_50, add_723, full_default_9);  ge_50 = add_723 = None
        mul_1126 = torch.ops.aten.mul.Tensor(where_50, sub_215);  sub_215 = None
        mul_1127 = torch.ops.aten.mul.Tensor(where_50, add_429);  where_50 = add_429 = None
        neg_30 = torch.ops.aten.neg.default(mul_1127);  mul_1127 = None
        add_724 = torch.ops.aten.add.Tensor(clone_98, neg_30);  clone_98 = neg_30 = None
        mul_1128 = torch.ops.aten.mul.Tensor(clone_94, exp_107);  clone_94 = exp_107 = None
        add_725 = torch.ops.aten.add.Tensor(add_719, mul_1128);  add_719 = mul_1128 = None
        where_51 = torch.ops.aten.where.self(logical_and_10, add_725, full_default_9);  logical_and_10 = add_725 = None
        mul_1129 = torch.ops.aten.mul.Tensor(where_51, 0.02)
        slice_7136 = torch.ops.aten.slice.Tensor(primals_4, 1, 53, 54)
        mul_752 = torch.ops.aten.mul.Tensor(add_424, slice_7136);  add_424 = None
        mul_1130 = torch.ops.aten.mul.Tensor(mul_1129, mul_752);  mul_752 = None
        sub_212 = torch.ops.aten.sub.Tensor(div_106, 1.0)
        mul_1131 = torch.ops.aten.mul.Tensor(mul_1129, sub_212);  mul_1129 = None
        mul_1132 = torch.ops.aten.mul.Tensor(mul_1131, slice_7136);  mul_1131 = slice_7136 = None
        add_726 = torch.ops.aten.add.Tensor(add_720, mul_1132);  add_720 = mul_1132 = None
        div_189 = torch.ops.aten.div.Tensor(div_107, clamp_min_267);  div_107 = None
        neg_31 = torch.ops.aten.neg.default(add_724)
        mul_1133 = torch.ops.aten.mul.Tensor(neg_31, div_189);  neg_31 = div_189 = None
        div_190 = torch.ops.aten.div.Tensor(add_724, clamp_min_267);  add_724 = clamp_min_267 = None
        add_727 = torch.ops.aten.add.Tensor(mul_1126, div_190);  mul_1126 = div_190 = None
        ge_52 = torch.ops.aten.ge.Scalar(add_430, 1e-06);  add_430 = None
        where_52 = torch.ops.aten.where.self(ge_52, mul_1133, full_default_9);  ge_52 = mul_1133 = None
        add_728 = torch.ops.aten.add.Tensor(add_727, where_52);  add_727 = None
        add_729 = torch.ops.aten.add.Tensor(clone_95, where_52);  clone_95 = where_52 = None
        mul_1134 = torch.ops.aten.mul.Tensor(add_728, 0.25)
        add_730 = torch.ops.aten.add.Tensor(clone_96, mul_1134);  clone_96 = mul_1134 = None
        sub_266 = torch.ops.aten.sub.Tensor(1, sigmoid_53)
        mul_1135 = torch.ops.aten.mul.Tensor(sigmoid_53, sub_266);  sigmoid_53 = sub_266 = None
        mul_1136 = torch.ops.aten.mul.Tensor(add_730, mul_1135);  add_730 = mul_1135 = None
        mul_1137 = torch.ops.aten.mul.Tensor(mul_1136, 2.0)
        add_731 = torch.ops.aten.add.Tensor(add_721, mul_1137);  add_721 = mul_1137 = None
        mul_1138 = torch.ops.aten.mul.Tensor(mul_1136, 4.0);  mul_1136 = None
        add_732 = torch.ops.aten.add.Tensor(add_722, mul_1138);  add_722 = mul_1138 = None
        where_53 = torch.ops.aten.where.self(ge_53, add_731, full_default_9);  ge_53 = add_731 = None
        mul_1139 = torch.ops.aten.mul.Tensor(where_53, 0.05)
        mul_1140 = torch.ops.aten.mul.Tensor(mul_1139, sub_212);  mul_1139 = sub_212 = None
        add_733 = torch.ops.aten.add.Tensor(mul_1130, mul_1140);  mul_1130 = None
        add_734 = torch.ops.aten.add.Tensor(add_733, mul_1140);  add_733 = mul_1140 = None
        mul_1142 = torch.ops.aten.mul.Tensor(where_53, 0.95);  where_53 = None
        add_735 = torch.ops.aten.add.Tensor(clone_97, add_734);  clone_97 = add_734 = None
        mul_1143 = torch.ops.aten.mul.Tensor(add_732, 0.05)
        add_736 = torch.ops.aten.add.Tensor(add_735, mul_1143);  add_735 = mul_1143 = None
        mul_1144 = torch.ops.aten.mul.Tensor(add_732, 0.95);  add_732 = None
        convert_element_type_10 = torch.ops.prims.convert_element_type.default(add_726, torch.bfloat16)
        mul_1145 = torch.ops.aten.mul.Tensor(convert_element_type_10, 0.05);  convert_element_type_10 = None
        mul_1146 = torch.ops.aten.mul.Tensor(add_726, 0.95);  add_726 = None
        div_192 = torch.ops.aten.div.Tensor(div_106, clamp_min_265);  div_106 = None
        neg_32 = torch.ops.aten.neg.default(add_736)
        mul_1147 = torch.ops.aten.mul.Tensor(neg_32, div_192);  neg_32 = div_192 = None
        div_193 = torch.ops.aten.div.Tensor(add_736, clamp_min_265);  add_736 = clamp_min_265 = None
        add_737 = torch.ops.aten.add.Tensor(add_729, mul_1147);  add_729 = mul_1147 = None
        slice_scatter_2086 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1145, 1, 53, 54);  mul_1145 = None
        add_738 = torch.ops.aten.add.Tensor(add_717, slice_scatter_2086);  add_717 = slice_scatter_2086 = None
        slice_scatter_2089 = torch.ops.aten.slice_scatter.default(full_default_17, div_193, 1, 53, 54);  div_193 = None
        add_739 = torch.ops.aten.add.Tensor(add_718, slice_scatter_2089);  add_718 = slice_scatter_2089 = None
        ge_54 = torch.ops.aten.ge.Scalar(exp_105, 1e-06)
        where_54 = torch.ops.aten.where.self(ge_54, add_737, full_default_9);  ge_54 = add_737 = None
        mul_1148 = torch.ops.aten.mul.Tensor(where_54, exp_105);  where_54 = None
        add_740 = torch.ops.aten.add.Tensor(where_51, mul_1148);  where_51 = mul_1148 = None
        slice_9707 = torch.ops.aten.slice.Tensor(slice_scatter_2059, 1, 52, 53)
        clone_99 = torch.ops.aten.clone.default(slice_9707, memory_format = torch.contiguous_format)
        copy_775 = torch.ops.aten.copy.default(slice_9707, full_default);  slice_9707 = None
        slice_scatter_2092 = torch.ops.aten.slice_scatter.default(slice_scatter_2059, copy_775, 1, 52, 53);  slice_scatter_2059 = copy_775 = None
        add_741 = torch.ops.aten.add.Tensor(mul_1146, clone_99);  mul_1146 = clone_99 = None
        slice_9718 = torch.ops.aten.slice.Tensor(slice_scatter_2062, 1, 52, 53)
        clone_100 = torch.ops.aten.clone.default(slice_9718, memory_format = torch.contiguous_format)
        copy_777 = torch.ops.aten.copy.default(slice_9718, full_default);  slice_9718 = None
        slice_scatter_2095 = torch.ops.aten.slice_scatter.default(slice_scatter_2062, copy_777, 1, 52, 53);  slice_scatter_2062 = copy_777 = None
        add_742 = torch.ops.aten.add.Tensor(mul_1142, clone_100);  mul_1142 = clone_100 = None
        slice_9729 = torch.ops.aten.slice.Tensor(slice_scatter_2065, 1, 52, 53)
        clone_101 = torch.ops.aten.clone.default(slice_9729, memory_format = torch.contiguous_format)
        copy_779 = torch.ops.aten.copy.default(slice_9729, full_default);  slice_9729 = None
        slice_scatter_2098 = torch.ops.aten.slice_scatter.default(slice_scatter_2065, copy_779, 1, 52, 53);  slice_scatter_2065 = copy_779 = None
        add_743 = torch.ops.aten.add.Tensor(mul_1144, clone_101);  mul_1144 = clone_101 = None
        slice_9740 = torch.ops.aten.slice.Tensor(slice_scatter_2068, 1, 52, 53)
        clone_102 = torch.ops.aten.clone.default(slice_9740, memory_format = torch.contiguous_format)
        copy_781 = torch.ops.aten.copy.default(slice_9740, full_default);  slice_9740 = None
        slice_scatter_2101 = torch.ops.aten.slice_scatter.default(slice_scatter_2068, copy_781, 1, 52, 53);  slice_scatter_2068 = copy_781 = None
        add_744 = torch.ops.aten.add.Tensor(add_728, clone_102);  add_728 = clone_102 = None
        slice_9751 = torch.ops.aten.slice.Tensor(slice_scatter_2071, 1, 52, 53)
        clone_103 = torch.ops.aten.clone.default(slice_9751, memory_format = torch.contiguous_format)
        copy_783 = torch.ops.aten.copy.default(slice_9751, full_default);  slice_9751 = None
        slice_scatter_2104 = torch.ops.aten.slice_scatter.default(slice_scatter_2071, copy_783, 1, 52, 53);  slice_scatter_2071 = copy_783 = None
        slice_9762 = torch.ops.aten.slice.Tensor(slice_scatter_2074, 1, 52, 53)
        clone_104 = torch.ops.aten.clone.default(slice_9762, memory_format = torch.contiguous_format)
        copy_785 = torch.ops.aten.copy.default(slice_9762, full_default);  slice_9762 = None
        slice_scatter_2107 = torch.ops.aten.slice_scatter.default(slice_scatter_2074, copy_785, 1, 52, 53);  slice_scatter_2074 = copy_785 = None
        slice_9773 = torch.ops.aten.slice.Tensor(slice_scatter_2077, 1, 52, 53)
        clone_105 = torch.ops.aten.clone.default(slice_9773, memory_format = torch.contiguous_format)
        copy_787 = torch.ops.aten.copy.default(slice_9773, full_default);  slice_9773 = None
        slice_scatter_2110 = torch.ops.aten.slice_scatter.default(slice_scatter_2077, copy_787, 1, 52, 53);  slice_scatter_2077 = copy_787 = None
        slice_9784 = torch.ops.aten.slice.Tensor(slice_scatter_2080, 1, 52, 53)
        clone_106 = torch.ops.aten.clone.default(slice_9784, memory_format = torch.contiguous_format)
        copy_789 = torch.ops.aten.copy.default(slice_9784, full_default);  slice_9784 = None
        slice_scatter_2113 = torch.ops.aten.slice_scatter.default(slice_scatter_2080, copy_789, 1, 52, 53);  slice_scatter_2080 = copy_789 = None
        slice_9795 = torch.ops.aten.slice.Tensor(slice_scatter_2083, 1, 52, 53)
        clone_107 = torch.ops.aten.clone.default(slice_9795, memory_format = torch.contiguous_format)
        copy_791 = torch.ops.aten.copy.default(slice_9795, full_default);  slice_9795 = None
        slice_scatter_2116 = torch.ops.aten.slice_scatter.default(slice_scatter_2083, copy_791, 1, 52, 53);  slice_scatter_2083 = copy_791 = None
        add_422 = torch.ops.aten.add.Tensor(add_421, clamp_min_260)
        clamp_min_262 = torch.ops.aten.clamp_min.default(add_422, 1e-06)
        div_105 = torch.ops.aten.div.Tensor(add_421, clamp_min_262)
        sub_211 = torch.ops.aten.sub.Tensor(1.0, div_105)
        mul_741 = torch.ops.aten.mul.Tensor(sub_211, add_421)
        ge_55 = torch.ops.aten.ge.Scalar(mul_741, 1e-06);  mul_741 = None
        where_55 = torch.ops.aten.where.self(ge_55, add_744, full_default_9);  ge_55 = add_744 = None
        mul_1149 = torch.ops.aten.mul.Tensor(where_55, sub_211);  sub_211 = None
        mul_1150 = torch.ops.aten.mul.Tensor(where_55, add_421);  where_55 = add_421 = None
        neg_33 = torch.ops.aten.neg.default(mul_1150);  mul_1150 = None
        add_745 = torch.ops.aten.add.Tensor(clone_107, neg_33);  clone_107 = neg_33 = None
        mul_1151 = torch.ops.aten.mul.Tensor(clone_103, exp_105);  clone_103 = exp_105 = None
        add_746 = torch.ops.aten.add.Tensor(add_740, mul_1151);  add_740 = mul_1151 = None
        where_56 = torch.ops.aten.where.self(logical_and_11, add_746, full_default_9);  logical_and_11 = add_746 = None
        mul_1152 = torch.ops.aten.mul.Tensor(where_56, 0.02)
        slice_7001 = torch.ops.aten.slice.Tensor(primals_4, 1, 52, 53)
        mul_738 = torch.ops.aten.mul.Tensor(add_416, slice_7001);  add_416 = None
        mul_1153 = torch.ops.aten.mul.Tensor(mul_1152, mul_738);  mul_738 = None
        sub_208 = torch.ops.aten.sub.Tensor(div_104, 1.0)
        mul_1154 = torch.ops.aten.mul.Tensor(mul_1152, sub_208);  mul_1152 = None
        mul_1155 = torch.ops.aten.mul.Tensor(mul_1154, slice_7001);  mul_1154 = slice_7001 = None
        add_747 = torch.ops.aten.add.Tensor(add_741, mul_1155);  add_741 = mul_1155 = None
        div_195 = torch.ops.aten.div.Tensor(div_105, clamp_min_262);  div_105 = None
        neg_34 = torch.ops.aten.neg.default(add_745)
        mul_1156 = torch.ops.aten.mul.Tensor(neg_34, div_195);  neg_34 = div_195 = None
        div_196 = torch.ops.aten.div.Tensor(add_745, clamp_min_262);  add_745 = clamp_min_262 = None
        add_748 = torch.ops.aten.add.Tensor(mul_1149, div_196);  mul_1149 = div_196 = None
        ge_57 = torch.ops.aten.ge.Scalar(add_422, 1e-06);  add_422 = None
        where_57 = torch.ops.aten.where.self(ge_57, mul_1156, full_default_9);  ge_57 = mul_1156 = None
        add_749 = torch.ops.aten.add.Tensor(add_748, where_57);  add_748 = None
        add_750 = torch.ops.aten.add.Tensor(clone_104, where_57);  clone_104 = where_57 = None
        mul_1157 = torch.ops.aten.mul.Tensor(add_749, 0.25)
        add_751 = torch.ops.aten.add.Tensor(clone_105, mul_1157);  clone_105 = mul_1157 = None
        sub_267 = torch.ops.aten.sub.Tensor(1, sigmoid_52)
        mul_1158 = torch.ops.aten.mul.Tensor(sigmoid_52, sub_267);  sigmoid_52 = sub_267 = None
        mul_1159 = torch.ops.aten.mul.Tensor(add_751, mul_1158);  add_751 = mul_1158 = None
        mul_1160 = torch.ops.aten.mul.Tensor(mul_1159, 2.0)
        add_752 = torch.ops.aten.add.Tensor(add_742, mul_1160);  add_742 = mul_1160 = None
        mul_1161 = torch.ops.aten.mul.Tensor(mul_1159, 4.0);  mul_1159 = None
        add_753 = torch.ops.aten.add.Tensor(add_743, mul_1161);  add_743 = mul_1161 = None
        where_58 = torch.ops.aten.where.self(ge_58, add_752, full_default_9);  ge_58 = add_752 = None
        mul_1162 = torch.ops.aten.mul.Tensor(where_58, 0.05)
        mul_1163 = torch.ops.aten.mul.Tensor(mul_1162, sub_208);  mul_1162 = sub_208 = None
        add_754 = torch.ops.aten.add.Tensor(mul_1153, mul_1163);  mul_1153 = None
        add_755 = torch.ops.aten.add.Tensor(add_754, mul_1163);  add_754 = mul_1163 = None
        mul_1165 = torch.ops.aten.mul.Tensor(where_58, 0.95);  where_58 = None
        add_756 = torch.ops.aten.add.Tensor(clone_106, add_755);  clone_106 = add_755 = None
        mul_1166 = torch.ops.aten.mul.Tensor(add_753, 0.05)
        add_757 = torch.ops.aten.add.Tensor(add_756, mul_1166);  add_756 = mul_1166 = None
        mul_1167 = torch.ops.aten.mul.Tensor(add_753, 0.95);  add_753 = None
        convert_element_type_11 = torch.ops.prims.convert_element_type.default(add_747, torch.bfloat16)
        mul_1168 = torch.ops.aten.mul.Tensor(convert_element_type_11, 0.05);  convert_element_type_11 = None
        mul_1169 = torch.ops.aten.mul.Tensor(add_747, 0.95);  add_747 = None
        div_198 = torch.ops.aten.div.Tensor(div_104, clamp_min_260);  div_104 = None
        neg_35 = torch.ops.aten.neg.default(add_757)
        mul_1170 = torch.ops.aten.mul.Tensor(neg_35, div_198);  neg_35 = div_198 = None
        div_199 = torch.ops.aten.div.Tensor(add_757, clamp_min_260);  add_757 = clamp_min_260 = None
        add_758 = torch.ops.aten.add.Tensor(add_750, mul_1170);  add_750 = mul_1170 = None
        slice_scatter_2119 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1168, 1, 52, 53);  mul_1168 = None
        add_759 = torch.ops.aten.add.Tensor(add_738, slice_scatter_2119);  add_738 = slice_scatter_2119 = None
        slice_scatter_2122 = torch.ops.aten.slice_scatter.default(full_default_17, div_199, 1, 52, 53);  div_199 = None
        add_760 = torch.ops.aten.add.Tensor(add_739, slice_scatter_2122);  add_739 = slice_scatter_2122 = None
        ge_59 = torch.ops.aten.ge.Scalar(exp_103, 1e-06)
        where_59 = torch.ops.aten.where.self(ge_59, add_758, full_default_9);  ge_59 = add_758 = None
        mul_1171 = torch.ops.aten.mul.Tensor(where_59, exp_103);  where_59 = None
        add_761 = torch.ops.aten.add.Tensor(where_56, mul_1171);  where_56 = mul_1171 = None
        slice_9806 = torch.ops.aten.slice.Tensor(slice_scatter_2092, 1, 51, 52)
        clone_108 = torch.ops.aten.clone.default(slice_9806, memory_format = torch.contiguous_format)
        copy_793 = torch.ops.aten.copy.default(slice_9806, full_default);  slice_9806 = None
        slice_scatter_2125 = torch.ops.aten.slice_scatter.default(slice_scatter_2092, copy_793, 1, 51, 52);  slice_scatter_2092 = copy_793 = None
        add_762 = torch.ops.aten.add.Tensor(mul_1169, clone_108);  mul_1169 = clone_108 = None
        slice_9817 = torch.ops.aten.slice.Tensor(slice_scatter_2095, 1, 51, 52)
        clone_109 = torch.ops.aten.clone.default(slice_9817, memory_format = torch.contiguous_format)
        copy_795 = torch.ops.aten.copy.default(slice_9817, full_default);  slice_9817 = None
        slice_scatter_2128 = torch.ops.aten.slice_scatter.default(slice_scatter_2095, copy_795, 1, 51, 52);  slice_scatter_2095 = copy_795 = None
        add_763 = torch.ops.aten.add.Tensor(mul_1165, clone_109);  mul_1165 = clone_109 = None
        slice_9828 = torch.ops.aten.slice.Tensor(slice_scatter_2098, 1, 51, 52)
        clone_110 = torch.ops.aten.clone.default(slice_9828, memory_format = torch.contiguous_format)
        copy_797 = torch.ops.aten.copy.default(slice_9828, full_default);  slice_9828 = None
        slice_scatter_2131 = torch.ops.aten.slice_scatter.default(slice_scatter_2098, copy_797, 1, 51, 52);  slice_scatter_2098 = copy_797 = None
        add_764 = torch.ops.aten.add.Tensor(mul_1167, clone_110);  mul_1167 = clone_110 = None
        slice_9839 = torch.ops.aten.slice.Tensor(slice_scatter_2101, 1, 51, 52)
        clone_111 = torch.ops.aten.clone.default(slice_9839, memory_format = torch.contiguous_format)
        copy_799 = torch.ops.aten.copy.default(slice_9839, full_default);  slice_9839 = None
        slice_scatter_2134 = torch.ops.aten.slice_scatter.default(slice_scatter_2101, copy_799, 1, 51, 52);  slice_scatter_2101 = copy_799 = None
        add_765 = torch.ops.aten.add.Tensor(add_749, clone_111);  add_749 = clone_111 = None
        slice_9850 = torch.ops.aten.slice.Tensor(slice_scatter_2104, 1, 51, 52)
        clone_112 = torch.ops.aten.clone.default(slice_9850, memory_format = torch.contiguous_format)
        copy_801 = torch.ops.aten.copy.default(slice_9850, full_default);  slice_9850 = None
        slice_scatter_2137 = torch.ops.aten.slice_scatter.default(slice_scatter_2104, copy_801, 1, 51, 52);  slice_scatter_2104 = copy_801 = None
        slice_9861 = torch.ops.aten.slice.Tensor(slice_scatter_2107, 1, 51, 52)
        clone_113 = torch.ops.aten.clone.default(slice_9861, memory_format = torch.contiguous_format)
        copy_803 = torch.ops.aten.copy.default(slice_9861, full_default);  slice_9861 = None
        slice_scatter_2140 = torch.ops.aten.slice_scatter.default(slice_scatter_2107, copy_803, 1, 51, 52);  slice_scatter_2107 = copy_803 = None
        slice_9872 = torch.ops.aten.slice.Tensor(slice_scatter_2110, 1, 51, 52)
        clone_114 = torch.ops.aten.clone.default(slice_9872, memory_format = torch.contiguous_format)
        copy_805 = torch.ops.aten.copy.default(slice_9872, full_default);  slice_9872 = None
        slice_scatter_2143 = torch.ops.aten.slice_scatter.default(slice_scatter_2110, copy_805, 1, 51, 52);  slice_scatter_2110 = copy_805 = None
        slice_9883 = torch.ops.aten.slice.Tensor(slice_scatter_2113, 1, 51, 52)
        clone_115 = torch.ops.aten.clone.default(slice_9883, memory_format = torch.contiguous_format)
        copy_807 = torch.ops.aten.copy.default(slice_9883, full_default);  slice_9883 = None
        slice_scatter_2146 = torch.ops.aten.slice_scatter.default(slice_scatter_2113, copy_807, 1, 51, 52);  slice_scatter_2113 = copy_807 = None
        slice_9894 = torch.ops.aten.slice.Tensor(slice_scatter_2116, 1, 51, 52)
        clone_116 = torch.ops.aten.clone.default(slice_9894, memory_format = torch.contiguous_format)
        copy_809 = torch.ops.aten.copy.default(slice_9894, full_default);  slice_9894 = None
        slice_scatter_2149 = torch.ops.aten.slice_scatter.default(slice_scatter_2116, copy_809, 1, 51, 52);  slice_scatter_2116 = copy_809 = None
        add_414 = torch.ops.aten.add.Tensor(add_413, clamp_min_255)
        clamp_min_257 = torch.ops.aten.clamp_min.default(add_414, 1e-06)
        div_103 = torch.ops.aten.div.Tensor(add_413, clamp_min_257)
        sub_207 = torch.ops.aten.sub.Tensor(1.0, div_103)
        mul_727 = torch.ops.aten.mul.Tensor(sub_207, add_413)
        ge_60 = torch.ops.aten.ge.Scalar(mul_727, 1e-06);  mul_727 = None
        where_60 = torch.ops.aten.where.self(ge_60, add_765, full_default_9);  ge_60 = add_765 = None
        mul_1172 = torch.ops.aten.mul.Tensor(where_60, sub_207);  sub_207 = None
        mul_1173 = torch.ops.aten.mul.Tensor(where_60, add_413);  where_60 = add_413 = None
        neg_36 = torch.ops.aten.neg.default(mul_1173);  mul_1173 = None
        add_766 = torch.ops.aten.add.Tensor(clone_116, neg_36);  clone_116 = neg_36 = None
        mul_1174 = torch.ops.aten.mul.Tensor(clone_112, exp_103);  clone_112 = exp_103 = None
        add_767 = torch.ops.aten.add.Tensor(add_761, mul_1174);  add_761 = mul_1174 = None
        where_61 = torch.ops.aten.where.self(logical_and_12, add_767, full_default_9);  logical_and_12 = add_767 = None
        mul_1175 = torch.ops.aten.mul.Tensor(where_61, 0.02)
        slice_6866 = torch.ops.aten.slice.Tensor(primals_4, 1, 51, 52)
        mul_724 = torch.ops.aten.mul.Tensor(add_408, slice_6866);  add_408 = None
        mul_1176 = torch.ops.aten.mul.Tensor(mul_1175, mul_724);  mul_724 = None
        sub_204 = torch.ops.aten.sub.Tensor(div_102, 1.0)
        mul_1177 = torch.ops.aten.mul.Tensor(mul_1175, sub_204);  mul_1175 = None
        mul_1178 = torch.ops.aten.mul.Tensor(mul_1177, slice_6866);  mul_1177 = slice_6866 = None
        add_768 = torch.ops.aten.add.Tensor(add_762, mul_1178);  add_762 = mul_1178 = None
        div_201 = torch.ops.aten.div.Tensor(div_103, clamp_min_257);  div_103 = None
        neg_37 = torch.ops.aten.neg.default(add_766)
        mul_1179 = torch.ops.aten.mul.Tensor(neg_37, div_201);  neg_37 = div_201 = None
        div_202 = torch.ops.aten.div.Tensor(add_766, clamp_min_257);  add_766 = clamp_min_257 = None
        add_769 = torch.ops.aten.add.Tensor(mul_1172, div_202);  mul_1172 = div_202 = None
        ge_62 = torch.ops.aten.ge.Scalar(add_414, 1e-06);  add_414 = None
        where_62 = torch.ops.aten.where.self(ge_62, mul_1179, full_default_9);  ge_62 = mul_1179 = None
        add_770 = torch.ops.aten.add.Tensor(add_769, where_62);  add_769 = None
        add_771 = torch.ops.aten.add.Tensor(clone_113, where_62);  clone_113 = where_62 = None
        mul_1180 = torch.ops.aten.mul.Tensor(add_770, 0.25)
        add_772 = torch.ops.aten.add.Tensor(clone_114, mul_1180);  clone_114 = mul_1180 = None
        sub_268 = torch.ops.aten.sub.Tensor(1, sigmoid_51)
        mul_1181 = torch.ops.aten.mul.Tensor(sigmoid_51, sub_268);  sigmoid_51 = sub_268 = None
        mul_1182 = torch.ops.aten.mul.Tensor(add_772, mul_1181);  add_772 = mul_1181 = None
        mul_1183 = torch.ops.aten.mul.Tensor(mul_1182, 2.0)
        add_773 = torch.ops.aten.add.Tensor(add_763, mul_1183);  add_763 = mul_1183 = None
        mul_1184 = torch.ops.aten.mul.Tensor(mul_1182, 4.0);  mul_1182 = None
        add_774 = torch.ops.aten.add.Tensor(add_764, mul_1184);  add_764 = mul_1184 = None
        where_63 = torch.ops.aten.where.self(ge_63, add_773, full_default_9);  ge_63 = add_773 = None
        mul_1185 = torch.ops.aten.mul.Tensor(where_63, 0.05)
        mul_1186 = torch.ops.aten.mul.Tensor(mul_1185, sub_204);  mul_1185 = sub_204 = None
        add_775 = torch.ops.aten.add.Tensor(mul_1176, mul_1186);  mul_1176 = None
        add_776 = torch.ops.aten.add.Tensor(add_775, mul_1186);  add_775 = mul_1186 = None
        mul_1188 = torch.ops.aten.mul.Tensor(where_63, 0.95);  where_63 = None
        add_777 = torch.ops.aten.add.Tensor(clone_115, add_776);  clone_115 = add_776 = None
        mul_1189 = torch.ops.aten.mul.Tensor(add_774, 0.05)
        add_778 = torch.ops.aten.add.Tensor(add_777, mul_1189);  add_777 = mul_1189 = None
        mul_1190 = torch.ops.aten.mul.Tensor(add_774, 0.95);  add_774 = None
        convert_element_type_12 = torch.ops.prims.convert_element_type.default(add_768, torch.bfloat16)
        mul_1191 = torch.ops.aten.mul.Tensor(convert_element_type_12, 0.05);  convert_element_type_12 = None
        mul_1192 = torch.ops.aten.mul.Tensor(add_768, 0.95);  add_768 = None
        div_204 = torch.ops.aten.div.Tensor(div_102, clamp_min_255);  div_102 = None
        neg_38 = torch.ops.aten.neg.default(add_778)
        mul_1193 = torch.ops.aten.mul.Tensor(neg_38, div_204);  neg_38 = div_204 = None
        div_205 = torch.ops.aten.div.Tensor(add_778, clamp_min_255);  add_778 = clamp_min_255 = None
        add_779 = torch.ops.aten.add.Tensor(add_771, mul_1193);  add_771 = mul_1193 = None
        slice_scatter_2152 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1191, 1, 51, 52);  mul_1191 = None
        add_780 = torch.ops.aten.add.Tensor(add_759, slice_scatter_2152);  add_759 = slice_scatter_2152 = None
        slice_scatter_2155 = torch.ops.aten.slice_scatter.default(full_default_17, div_205, 1, 51, 52);  div_205 = None
        add_781 = torch.ops.aten.add.Tensor(add_760, slice_scatter_2155);  add_760 = slice_scatter_2155 = None
        ge_64 = torch.ops.aten.ge.Scalar(exp_101, 1e-06)
        where_64 = torch.ops.aten.where.self(ge_64, add_779, full_default_9);  ge_64 = add_779 = None
        mul_1194 = torch.ops.aten.mul.Tensor(where_64, exp_101);  where_64 = None
        add_782 = torch.ops.aten.add.Tensor(where_61, mul_1194);  where_61 = mul_1194 = None
        slice_9905 = torch.ops.aten.slice.Tensor(slice_scatter_2125, 1, 50, 51)
        clone_117 = torch.ops.aten.clone.default(slice_9905, memory_format = torch.contiguous_format)
        copy_811 = torch.ops.aten.copy.default(slice_9905, full_default);  slice_9905 = None
        slice_scatter_2158 = torch.ops.aten.slice_scatter.default(slice_scatter_2125, copy_811, 1, 50, 51);  slice_scatter_2125 = copy_811 = None
        add_783 = torch.ops.aten.add.Tensor(mul_1192, clone_117);  mul_1192 = clone_117 = None
        slice_9916 = torch.ops.aten.slice.Tensor(slice_scatter_2128, 1, 50, 51)
        clone_118 = torch.ops.aten.clone.default(slice_9916, memory_format = torch.contiguous_format)
        copy_813 = torch.ops.aten.copy.default(slice_9916, full_default);  slice_9916 = None
        slice_scatter_2161 = torch.ops.aten.slice_scatter.default(slice_scatter_2128, copy_813, 1, 50, 51);  slice_scatter_2128 = copy_813 = None
        add_784 = torch.ops.aten.add.Tensor(mul_1188, clone_118);  mul_1188 = clone_118 = None
        slice_9927 = torch.ops.aten.slice.Tensor(slice_scatter_2131, 1, 50, 51)
        clone_119 = torch.ops.aten.clone.default(slice_9927, memory_format = torch.contiguous_format)
        copy_815 = torch.ops.aten.copy.default(slice_9927, full_default);  slice_9927 = None
        slice_scatter_2164 = torch.ops.aten.slice_scatter.default(slice_scatter_2131, copy_815, 1, 50, 51);  slice_scatter_2131 = copy_815 = None
        add_785 = torch.ops.aten.add.Tensor(mul_1190, clone_119);  mul_1190 = clone_119 = None
        slice_9938 = torch.ops.aten.slice.Tensor(slice_scatter_2134, 1, 50, 51)
        clone_120 = torch.ops.aten.clone.default(slice_9938, memory_format = torch.contiguous_format)
        copy_817 = torch.ops.aten.copy.default(slice_9938, full_default);  slice_9938 = None
        slice_scatter_2167 = torch.ops.aten.slice_scatter.default(slice_scatter_2134, copy_817, 1, 50, 51);  slice_scatter_2134 = copy_817 = None
        add_786 = torch.ops.aten.add.Tensor(add_770, clone_120);  add_770 = clone_120 = None
        slice_9949 = torch.ops.aten.slice.Tensor(slice_scatter_2137, 1, 50, 51)
        clone_121 = torch.ops.aten.clone.default(slice_9949, memory_format = torch.contiguous_format)
        copy_819 = torch.ops.aten.copy.default(slice_9949, full_default);  slice_9949 = None
        slice_scatter_2170 = torch.ops.aten.slice_scatter.default(slice_scatter_2137, copy_819, 1, 50, 51);  slice_scatter_2137 = copy_819 = None
        slice_9960 = torch.ops.aten.slice.Tensor(slice_scatter_2140, 1, 50, 51)
        clone_122 = torch.ops.aten.clone.default(slice_9960, memory_format = torch.contiguous_format)
        copy_821 = torch.ops.aten.copy.default(slice_9960, full_default);  slice_9960 = None
        slice_scatter_2173 = torch.ops.aten.slice_scatter.default(slice_scatter_2140, copy_821, 1, 50, 51);  slice_scatter_2140 = copy_821 = None
        slice_9971 = torch.ops.aten.slice.Tensor(slice_scatter_2143, 1, 50, 51)
        clone_123 = torch.ops.aten.clone.default(slice_9971, memory_format = torch.contiguous_format)
        copy_823 = torch.ops.aten.copy.default(slice_9971, full_default);  slice_9971 = None
        slice_scatter_2176 = torch.ops.aten.slice_scatter.default(slice_scatter_2143, copy_823, 1, 50, 51);  slice_scatter_2143 = copy_823 = None
        slice_9982 = torch.ops.aten.slice.Tensor(slice_scatter_2146, 1, 50, 51)
        clone_124 = torch.ops.aten.clone.default(slice_9982, memory_format = torch.contiguous_format)
        copy_825 = torch.ops.aten.copy.default(slice_9982, full_default);  slice_9982 = None
        slice_scatter_2179 = torch.ops.aten.slice_scatter.default(slice_scatter_2146, copy_825, 1, 50, 51);  slice_scatter_2146 = copy_825 = None
        slice_9993 = torch.ops.aten.slice.Tensor(slice_scatter_2149, 1, 50, 51)
        clone_125 = torch.ops.aten.clone.default(slice_9993, memory_format = torch.contiguous_format)
        copy_827 = torch.ops.aten.copy.default(slice_9993, full_default);  slice_9993 = None
        slice_scatter_2182 = torch.ops.aten.slice_scatter.default(slice_scatter_2149, copy_827, 1, 50, 51);  slice_scatter_2149 = copy_827 = None
        add_406 = torch.ops.aten.add.Tensor(add_405, clamp_min_250)
        clamp_min_252 = torch.ops.aten.clamp_min.default(add_406, 1e-06)
        div_101 = torch.ops.aten.div.Tensor(add_405, clamp_min_252)
        sub_203 = torch.ops.aten.sub.Tensor(1.0, div_101)
        mul_713 = torch.ops.aten.mul.Tensor(sub_203, add_405)
        ge_65 = torch.ops.aten.ge.Scalar(mul_713, 1e-06);  mul_713 = None
        where_65 = torch.ops.aten.where.self(ge_65, add_786, full_default_9);  ge_65 = add_786 = None
        mul_1195 = torch.ops.aten.mul.Tensor(where_65, sub_203);  sub_203 = None
        mul_1196 = torch.ops.aten.mul.Tensor(where_65, add_405);  where_65 = add_405 = None
        neg_39 = torch.ops.aten.neg.default(mul_1196);  mul_1196 = None
        add_787 = torch.ops.aten.add.Tensor(clone_125, neg_39);  clone_125 = neg_39 = None
        mul_1197 = torch.ops.aten.mul.Tensor(clone_121, exp_101);  clone_121 = exp_101 = None
        add_788 = torch.ops.aten.add.Tensor(add_782, mul_1197);  add_782 = mul_1197 = None
        where_66 = torch.ops.aten.where.self(logical_and_13, add_788, full_default_9);  logical_and_13 = add_788 = None
        mul_1198 = torch.ops.aten.mul.Tensor(where_66, 0.02)
        slice_6731 = torch.ops.aten.slice.Tensor(primals_4, 1, 50, 51)
        mul_710 = torch.ops.aten.mul.Tensor(add_400, slice_6731);  add_400 = None
        mul_1199 = torch.ops.aten.mul.Tensor(mul_1198, mul_710);  mul_710 = None
        sub_200 = torch.ops.aten.sub.Tensor(div_100, 1.0)
        mul_1200 = torch.ops.aten.mul.Tensor(mul_1198, sub_200);  mul_1198 = None
        mul_1201 = torch.ops.aten.mul.Tensor(mul_1200, slice_6731);  mul_1200 = slice_6731 = None
        add_789 = torch.ops.aten.add.Tensor(add_783, mul_1201);  add_783 = mul_1201 = None
        div_207 = torch.ops.aten.div.Tensor(div_101, clamp_min_252);  div_101 = None
        neg_40 = torch.ops.aten.neg.default(add_787)
        mul_1202 = torch.ops.aten.mul.Tensor(neg_40, div_207);  neg_40 = div_207 = None
        div_208 = torch.ops.aten.div.Tensor(add_787, clamp_min_252);  add_787 = clamp_min_252 = None
        add_790 = torch.ops.aten.add.Tensor(mul_1195, div_208);  mul_1195 = div_208 = None
        ge_67 = torch.ops.aten.ge.Scalar(add_406, 1e-06);  add_406 = None
        where_67 = torch.ops.aten.where.self(ge_67, mul_1202, full_default_9);  ge_67 = mul_1202 = None
        add_791 = torch.ops.aten.add.Tensor(add_790, where_67);  add_790 = None
        add_792 = torch.ops.aten.add.Tensor(clone_122, where_67);  clone_122 = where_67 = None
        mul_1203 = torch.ops.aten.mul.Tensor(add_791, 0.25)
        add_793 = torch.ops.aten.add.Tensor(clone_123, mul_1203);  clone_123 = mul_1203 = None
        sub_269 = torch.ops.aten.sub.Tensor(1, sigmoid_50)
        mul_1204 = torch.ops.aten.mul.Tensor(sigmoid_50, sub_269);  sigmoid_50 = sub_269 = None
        mul_1205 = torch.ops.aten.mul.Tensor(add_793, mul_1204);  add_793 = mul_1204 = None
        mul_1206 = torch.ops.aten.mul.Tensor(mul_1205, 2.0)
        add_794 = torch.ops.aten.add.Tensor(add_784, mul_1206);  add_784 = mul_1206 = None
        mul_1207 = torch.ops.aten.mul.Tensor(mul_1205, 4.0);  mul_1205 = None
        add_795 = torch.ops.aten.add.Tensor(add_785, mul_1207);  add_785 = mul_1207 = None
        where_68 = torch.ops.aten.where.self(ge_68, add_794, full_default_9);  ge_68 = add_794 = None
        mul_1208 = torch.ops.aten.mul.Tensor(where_68, 0.05)
        mul_1209 = torch.ops.aten.mul.Tensor(mul_1208, sub_200);  mul_1208 = sub_200 = None
        add_796 = torch.ops.aten.add.Tensor(mul_1199, mul_1209);  mul_1199 = None
        add_797 = torch.ops.aten.add.Tensor(add_796, mul_1209);  add_796 = mul_1209 = None
        mul_1211 = torch.ops.aten.mul.Tensor(where_68, 0.95);  where_68 = None
        add_798 = torch.ops.aten.add.Tensor(clone_124, add_797);  clone_124 = add_797 = None
        mul_1212 = torch.ops.aten.mul.Tensor(add_795, 0.05)
        add_799 = torch.ops.aten.add.Tensor(add_798, mul_1212);  add_798 = mul_1212 = None
        mul_1213 = torch.ops.aten.mul.Tensor(add_795, 0.95);  add_795 = None
        convert_element_type_13 = torch.ops.prims.convert_element_type.default(add_789, torch.bfloat16)
        mul_1214 = torch.ops.aten.mul.Tensor(convert_element_type_13, 0.05);  convert_element_type_13 = None
        mul_1215 = torch.ops.aten.mul.Tensor(add_789, 0.95);  add_789 = None
        div_210 = torch.ops.aten.div.Tensor(div_100, clamp_min_250);  div_100 = None
        neg_41 = torch.ops.aten.neg.default(add_799)
        mul_1216 = torch.ops.aten.mul.Tensor(neg_41, div_210);  neg_41 = div_210 = None
        div_211 = torch.ops.aten.div.Tensor(add_799, clamp_min_250);  add_799 = clamp_min_250 = None
        add_800 = torch.ops.aten.add.Tensor(add_792, mul_1216);  add_792 = mul_1216 = None
        slice_scatter_2185 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1214, 1, 50, 51);  mul_1214 = None
        add_801 = torch.ops.aten.add.Tensor(add_780, slice_scatter_2185);  add_780 = slice_scatter_2185 = None
        slice_scatter_2188 = torch.ops.aten.slice_scatter.default(full_default_17, div_211, 1, 50, 51);  div_211 = None
        add_802 = torch.ops.aten.add.Tensor(add_781, slice_scatter_2188);  add_781 = slice_scatter_2188 = None
        ge_69 = torch.ops.aten.ge.Scalar(exp_99, 1e-06)
        where_69 = torch.ops.aten.where.self(ge_69, add_800, full_default_9);  ge_69 = add_800 = None
        mul_1217 = torch.ops.aten.mul.Tensor(where_69, exp_99);  where_69 = None
        add_803 = torch.ops.aten.add.Tensor(where_66, mul_1217);  where_66 = mul_1217 = None
        slice_10004 = torch.ops.aten.slice.Tensor(slice_scatter_2158, 1, 49, 50)
        clone_126 = torch.ops.aten.clone.default(slice_10004, memory_format = torch.contiguous_format)
        copy_829 = torch.ops.aten.copy.default(slice_10004, full_default);  slice_10004 = None
        slice_scatter_2191 = torch.ops.aten.slice_scatter.default(slice_scatter_2158, copy_829, 1, 49, 50);  slice_scatter_2158 = copy_829 = None
        add_804 = torch.ops.aten.add.Tensor(mul_1215, clone_126);  mul_1215 = clone_126 = None
        slice_10015 = torch.ops.aten.slice.Tensor(slice_scatter_2161, 1, 49, 50)
        clone_127 = torch.ops.aten.clone.default(slice_10015, memory_format = torch.contiguous_format)
        copy_831 = torch.ops.aten.copy.default(slice_10015, full_default);  slice_10015 = None
        slice_scatter_2194 = torch.ops.aten.slice_scatter.default(slice_scatter_2161, copy_831, 1, 49, 50);  slice_scatter_2161 = copy_831 = None
        add_805 = torch.ops.aten.add.Tensor(mul_1211, clone_127);  mul_1211 = clone_127 = None
        slice_10026 = torch.ops.aten.slice.Tensor(slice_scatter_2164, 1, 49, 50)
        clone_128 = torch.ops.aten.clone.default(slice_10026, memory_format = torch.contiguous_format)
        copy_833 = torch.ops.aten.copy.default(slice_10026, full_default);  slice_10026 = None
        slice_scatter_2197 = torch.ops.aten.slice_scatter.default(slice_scatter_2164, copy_833, 1, 49, 50);  slice_scatter_2164 = copy_833 = None
        add_806 = torch.ops.aten.add.Tensor(mul_1213, clone_128);  mul_1213 = clone_128 = None
        slice_10037 = torch.ops.aten.slice.Tensor(slice_scatter_2167, 1, 49, 50)
        clone_129 = torch.ops.aten.clone.default(slice_10037, memory_format = torch.contiguous_format)
        copy_835 = torch.ops.aten.copy.default(slice_10037, full_default);  slice_10037 = None
        slice_scatter_2200 = torch.ops.aten.slice_scatter.default(slice_scatter_2167, copy_835, 1, 49, 50);  slice_scatter_2167 = copy_835 = None
        add_807 = torch.ops.aten.add.Tensor(add_791, clone_129);  add_791 = clone_129 = None
        slice_10048 = torch.ops.aten.slice.Tensor(slice_scatter_2170, 1, 49, 50)
        clone_130 = torch.ops.aten.clone.default(slice_10048, memory_format = torch.contiguous_format)
        copy_837 = torch.ops.aten.copy.default(slice_10048, full_default);  slice_10048 = None
        slice_scatter_2203 = torch.ops.aten.slice_scatter.default(slice_scatter_2170, copy_837, 1, 49, 50);  slice_scatter_2170 = copy_837 = None
        slice_10059 = torch.ops.aten.slice.Tensor(slice_scatter_2173, 1, 49, 50)
        clone_131 = torch.ops.aten.clone.default(slice_10059, memory_format = torch.contiguous_format)
        copy_839 = torch.ops.aten.copy.default(slice_10059, full_default);  slice_10059 = None
        slice_scatter_2206 = torch.ops.aten.slice_scatter.default(slice_scatter_2173, copy_839, 1, 49, 50);  slice_scatter_2173 = copy_839 = None
        slice_10070 = torch.ops.aten.slice.Tensor(slice_scatter_2176, 1, 49, 50)
        clone_132 = torch.ops.aten.clone.default(slice_10070, memory_format = torch.contiguous_format)
        copy_841 = torch.ops.aten.copy.default(slice_10070, full_default);  slice_10070 = None
        slice_scatter_2209 = torch.ops.aten.slice_scatter.default(slice_scatter_2176, copy_841, 1, 49, 50);  slice_scatter_2176 = copy_841 = None
        slice_10081 = torch.ops.aten.slice.Tensor(slice_scatter_2179, 1, 49, 50)
        clone_133 = torch.ops.aten.clone.default(slice_10081, memory_format = torch.contiguous_format)
        copy_843 = torch.ops.aten.copy.default(slice_10081, full_default);  slice_10081 = None
        slice_scatter_2212 = torch.ops.aten.slice_scatter.default(slice_scatter_2179, copy_843, 1, 49, 50);  slice_scatter_2179 = copy_843 = None
        slice_10092 = torch.ops.aten.slice.Tensor(slice_scatter_2182, 1, 49, 50)
        clone_134 = torch.ops.aten.clone.default(slice_10092, memory_format = torch.contiguous_format)
        copy_845 = torch.ops.aten.copy.default(slice_10092, full_default);  slice_10092 = None
        slice_scatter_2215 = torch.ops.aten.slice_scatter.default(slice_scatter_2182, copy_845, 1, 49, 50);  slice_scatter_2182 = copy_845 = None
        add_398 = torch.ops.aten.add.Tensor(add_397, clamp_min_245)
        clamp_min_247 = torch.ops.aten.clamp_min.default(add_398, 1e-06)
        div_99 = torch.ops.aten.div.Tensor(add_397, clamp_min_247)
        sub_199 = torch.ops.aten.sub.Tensor(1.0, div_99)
        mul_699 = torch.ops.aten.mul.Tensor(sub_199, add_397)
        ge_70 = torch.ops.aten.ge.Scalar(mul_699, 1e-06);  mul_699 = None
        where_70 = torch.ops.aten.where.self(ge_70, add_807, full_default_9);  ge_70 = add_807 = None
        mul_1218 = torch.ops.aten.mul.Tensor(where_70, sub_199);  sub_199 = None
        mul_1219 = torch.ops.aten.mul.Tensor(where_70, add_397);  where_70 = add_397 = None
        neg_42 = torch.ops.aten.neg.default(mul_1219);  mul_1219 = None
        add_808 = torch.ops.aten.add.Tensor(clone_134, neg_42);  clone_134 = neg_42 = None
        mul_1220 = torch.ops.aten.mul.Tensor(clone_130, exp_99);  clone_130 = exp_99 = None
        add_809 = torch.ops.aten.add.Tensor(add_803, mul_1220);  add_803 = mul_1220 = None
        where_71 = torch.ops.aten.where.self(logical_and_14, add_809, full_default_9);  logical_and_14 = add_809 = None
        mul_1221 = torch.ops.aten.mul.Tensor(where_71, 0.02)
        slice_6596 = torch.ops.aten.slice.Tensor(primals_4, 1, 49, 50)
        mul_696 = torch.ops.aten.mul.Tensor(add_392, slice_6596);  add_392 = None
        mul_1222 = torch.ops.aten.mul.Tensor(mul_1221, mul_696);  mul_696 = None
        sub_196 = torch.ops.aten.sub.Tensor(div_98, 1.0)
        mul_1223 = torch.ops.aten.mul.Tensor(mul_1221, sub_196);  mul_1221 = None
        mul_1224 = torch.ops.aten.mul.Tensor(mul_1223, slice_6596);  mul_1223 = slice_6596 = None
        add_810 = torch.ops.aten.add.Tensor(add_804, mul_1224);  add_804 = mul_1224 = None
        div_213 = torch.ops.aten.div.Tensor(div_99, clamp_min_247);  div_99 = None
        neg_43 = torch.ops.aten.neg.default(add_808)
        mul_1225 = torch.ops.aten.mul.Tensor(neg_43, div_213);  neg_43 = div_213 = None
        div_214 = torch.ops.aten.div.Tensor(add_808, clamp_min_247);  add_808 = clamp_min_247 = None
        add_811 = torch.ops.aten.add.Tensor(mul_1218, div_214);  mul_1218 = div_214 = None
        ge_72 = torch.ops.aten.ge.Scalar(add_398, 1e-06);  add_398 = None
        where_72 = torch.ops.aten.where.self(ge_72, mul_1225, full_default_9);  ge_72 = mul_1225 = None
        add_812 = torch.ops.aten.add.Tensor(add_811, where_72);  add_811 = None
        add_813 = torch.ops.aten.add.Tensor(clone_131, where_72);  clone_131 = where_72 = None
        mul_1226 = torch.ops.aten.mul.Tensor(add_812, 0.25)
        add_814 = torch.ops.aten.add.Tensor(clone_132, mul_1226);  clone_132 = mul_1226 = None
        sub_270 = torch.ops.aten.sub.Tensor(1, sigmoid_49)
        mul_1227 = torch.ops.aten.mul.Tensor(sigmoid_49, sub_270);  sigmoid_49 = sub_270 = None
        mul_1228 = torch.ops.aten.mul.Tensor(add_814, mul_1227);  add_814 = mul_1227 = None
        mul_1229 = torch.ops.aten.mul.Tensor(mul_1228, 2.0)
        add_815 = torch.ops.aten.add.Tensor(add_805, mul_1229);  add_805 = mul_1229 = None
        mul_1230 = torch.ops.aten.mul.Tensor(mul_1228, 4.0);  mul_1228 = None
        add_816 = torch.ops.aten.add.Tensor(add_806, mul_1230);  add_806 = mul_1230 = None
        where_73 = torch.ops.aten.where.self(ge_73, add_815, full_default_9);  ge_73 = add_815 = None
        mul_1231 = torch.ops.aten.mul.Tensor(where_73, 0.05)
        mul_1232 = torch.ops.aten.mul.Tensor(mul_1231, sub_196);  mul_1231 = sub_196 = None
        add_817 = torch.ops.aten.add.Tensor(mul_1222, mul_1232);  mul_1222 = None
        add_818 = torch.ops.aten.add.Tensor(add_817, mul_1232);  add_817 = mul_1232 = None
        mul_1234 = torch.ops.aten.mul.Tensor(where_73, 0.95);  where_73 = None
        add_819 = torch.ops.aten.add.Tensor(clone_133, add_818);  clone_133 = add_818 = None
        mul_1235 = torch.ops.aten.mul.Tensor(add_816, 0.05)
        add_820 = torch.ops.aten.add.Tensor(add_819, mul_1235);  add_819 = mul_1235 = None
        mul_1236 = torch.ops.aten.mul.Tensor(add_816, 0.95);  add_816 = None
        convert_element_type_14 = torch.ops.prims.convert_element_type.default(add_810, torch.bfloat16)
        mul_1237 = torch.ops.aten.mul.Tensor(convert_element_type_14, 0.05);  convert_element_type_14 = None
        mul_1238 = torch.ops.aten.mul.Tensor(add_810, 0.95);  add_810 = None
        div_216 = torch.ops.aten.div.Tensor(div_98, clamp_min_245);  div_98 = None
        neg_44 = torch.ops.aten.neg.default(add_820)
        mul_1239 = torch.ops.aten.mul.Tensor(neg_44, div_216);  neg_44 = div_216 = None
        div_217 = torch.ops.aten.div.Tensor(add_820, clamp_min_245);  add_820 = clamp_min_245 = None
        add_821 = torch.ops.aten.add.Tensor(add_813, mul_1239);  add_813 = mul_1239 = None
        slice_scatter_2218 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1237, 1, 49, 50);  mul_1237 = None
        add_822 = torch.ops.aten.add.Tensor(add_801, slice_scatter_2218);  add_801 = slice_scatter_2218 = None
        slice_scatter_2221 = torch.ops.aten.slice_scatter.default(full_default_17, div_217, 1, 49, 50);  div_217 = None
        add_823 = torch.ops.aten.add.Tensor(add_802, slice_scatter_2221);  add_802 = slice_scatter_2221 = None
        ge_74 = torch.ops.aten.ge.Scalar(exp_97, 1e-06)
        where_74 = torch.ops.aten.where.self(ge_74, add_821, full_default_9);  ge_74 = add_821 = None
        mul_1240 = torch.ops.aten.mul.Tensor(where_74, exp_97);  where_74 = None
        add_824 = torch.ops.aten.add.Tensor(where_71, mul_1240);  where_71 = mul_1240 = None
        slice_10103 = torch.ops.aten.slice.Tensor(slice_scatter_2191, 1, 48, 49)
        clone_135 = torch.ops.aten.clone.default(slice_10103, memory_format = torch.contiguous_format)
        copy_847 = torch.ops.aten.copy.default(slice_10103, full_default);  slice_10103 = None
        slice_scatter_2224 = torch.ops.aten.slice_scatter.default(slice_scatter_2191, copy_847, 1, 48, 49);  slice_scatter_2191 = copy_847 = None
        add_825 = torch.ops.aten.add.Tensor(mul_1238, clone_135);  mul_1238 = clone_135 = None
        slice_10114 = torch.ops.aten.slice.Tensor(slice_scatter_2194, 1, 48, 49)
        clone_136 = torch.ops.aten.clone.default(slice_10114, memory_format = torch.contiguous_format)
        copy_849 = torch.ops.aten.copy.default(slice_10114, full_default);  slice_10114 = None
        slice_scatter_2227 = torch.ops.aten.slice_scatter.default(slice_scatter_2194, copy_849, 1, 48, 49);  slice_scatter_2194 = copy_849 = None
        add_826 = torch.ops.aten.add.Tensor(mul_1234, clone_136);  mul_1234 = clone_136 = None
        slice_10125 = torch.ops.aten.slice.Tensor(slice_scatter_2197, 1, 48, 49)
        clone_137 = torch.ops.aten.clone.default(slice_10125, memory_format = torch.contiguous_format)
        copy_851 = torch.ops.aten.copy.default(slice_10125, full_default);  slice_10125 = None
        slice_scatter_2230 = torch.ops.aten.slice_scatter.default(slice_scatter_2197, copy_851, 1, 48, 49);  slice_scatter_2197 = copy_851 = None
        add_827 = torch.ops.aten.add.Tensor(mul_1236, clone_137);  mul_1236 = clone_137 = None
        slice_10136 = torch.ops.aten.slice.Tensor(slice_scatter_2200, 1, 48, 49)
        clone_138 = torch.ops.aten.clone.default(slice_10136, memory_format = torch.contiguous_format)
        copy_853 = torch.ops.aten.copy.default(slice_10136, full_default);  slice_10136 = None
        slice_scatter_2233 = torch.ops.aten.slice_scatter.default(slice_scatter_2200, copy_853, 1, 48, 49);  slice_scatter_2200 = copy_853 = None
        add_828 = torch.ops.aten.add.Tensor(add_812, clone_138);  add_812 = clone_138 = None
        slice_10147 = torch.ops.aten.slice.Tensor(slice_scatter_2203, 1, 48, 49)
        clone_139 = torch.ops.aten.clone.default(slice_10147, memory_format = torch.contiguous_format)
        copy_855 = torch.ops.aten.copy.default(slice_10147, full_default);  slice_10147 = None
        slice_scatter_2236 = torch.ops.aten.slice_scatter.default(slice_scatter_2203, copy_855, 1, 48, 49);  slice_scatter_2203 = copy_855 = None
        slice_10158 = torch.ops.aten.slice.Tensor(slice_scatter_2206, 1, 48, 49)
        clone_140 = torch.ops.aten.clone.default(slice_10158, memory_format = torch.contiguous_format)
        copy_857 = torch.ops.aten.copy.default(slice_10158, full_default);  slice_10158 = None
        slice_scatter_2239 = torch.ops.aten.slice_scatter.default(slice_scatter_2206, copy_857, 1, 48, 49);  slice_scatter_2206 = copy_857 = None
        slice_10169 = torch.ops.aten.slice.Tensor(slice_scatter_2209, 1, 48, 49)
        clone_141 = torch.ops.aten.clone.default(slice_10169, memory_format = torch.contiguous_format)
        copy_859 = torch.ops.aten.copy.default(slice_10169, full_default);  slice_10169 = None
        slice_scatter_2242 = torch.ops.aten.slice_scatter.default(slice_scatter_2209, copy_859, 1, 48, 49);  slice_scatter_2209 = copy_859 = None
        slice_10180 = torch.ops.aten.slice.Tensor(slice_scatter_2212, 1, 48, 49)
        clone_142 = torch.ops.aten.clone.default(slice_10180, memory_format = torch.contiguous_format)
        copy_861 = torch.ops.aten.copy.default(slice_10180, full_default);  slice_10180 = None
        slice_scatter_2245 = torch.ops.aten.slice_scatter.default(slice_scatter_2212, copy_861, 1, 48, 49);  slice_scatter_2212 = copy_861 = None
        slice_10191 = torch.ops.aten.slice.Tensor(slice_scatter_2215, 1, 48, 49)
        clone_143 = torch.ops.aten.clone.default(slice_10191, memory_format = torch.contiguous_format)
        copy_863 = torch.ops.aten.copy.default(slice_10191, full_default);  slice_10191 = None
        slice_scatter_2248 = torch.ops.aten.slice_scatter.default(slice_scatter_2215, copy_863, 1, 48, 49);  slice_scatter_2215 = copy_863 = None
        add_390 = torch.ops.aten.add.Tensor(add_389, clamp_min_240)
        clamp_min_242 = torch.ops.aten.clamp_min.default(add_390, 1e-06)
        div_97 = torch.ops.aten.div.Tensor(add_389, clamp_min_242)
        sub_195 = torch.ops.aten.sub.Tensor(1.0, div_97)
        mul_685 = torch.ops.aten.mul.Tensor(sub_195, add_389)
        ge_75 = torch.ops.aten.ge.Scalar(mul_685, 1e-06);  mul_685 = None
        where_75 = torch.ops.aten.where.self(ge_75, add_828, full_default_9);  ge_75 = add_828 = None
        mul_1241 = torch.ops.aten.mul.Tensor(where_75, sub_195);  sub_195 = None
        mul_1242 = torch.ops.aten.mul.Tensor(where_75, add_389);  where_75 = add_389 = None
        neg_45 = torch.ops.aten.neg.default(mul_1242);  mul_1242 = None
        add_829 = torch.ops.aten.add.Tensor(clone_143, neg_45);  clone_143 = neg_45 = None
        mul_1243 = torch.ops.aten.mul.Tensor(clone_139, exp_97);  clone_139 = exp_97 = None
        add_830 = torch.ops.aten.add.Tensor(add_824, mul_1243);  add_824 = mul_1243 = None
        where_76 = torch.ops.aten.where.self(logical_and_15, add_830, full_default_9);  logical_and_15 = add_830 = None
        mul_1244 = torch.ops.aten.mul.Tensor(where_76, 0.02)
        slice_6461 = torch.ops.aten.slice.Tensor(primals_4, 1, 48, 49)
        mul_682 = torch.ops.aten.mul.Tensor(add_384, slice_6461);  add_384 = None
        mul_1245 = torch.ops.aten.mul.Tensor(mul_1244, mul_682);  mul_682 = None
        sub_192 = torch.ops.aten.sub.Tensor(div_96, 1.0)
        mul_1246 = torch.ops.aten.mul.Tensor(mul_1244, sub_192);  mul_1244 = None
        mul_1247 = torch.ops.aten.mul.Tensor(mul_1246, slice_6461);  mul_1246 = slice_6461 = None
        add_831 = torch.ops.aten.add.Tensor(add_825, mul_1247);  add_825 = mul_1247 = None
        div_219 = torch.ops.aten.div.Tensor(div_97, clamp_min_242);  div_97 = None
        neg_46 = torch.ops.aten.neg.default(add_829)
        mul_1248 = torch.ops.aten.mul.Tensor(neg_46, div_219);  neg_46 = div_219 = None
        div_220 = torch.ops.aten.div.Tensor(add_829, clamp_min_242);  add_829 = clamp_min_242 = None
        add_832 = torch.ops.aten.add.Tensor(mul_1241, div_220);  mul_1241 = div_220 = None
        ge_77 = torch.ops.aten.ge.Scalar(add_390, 1e-06);  add_390 = None
        where_77 = torch.ops.aten.where.self(ge_77, mul_1248, full_default_9);  ge_77 = mul_1248 = None
        add_833 = torch.ops.aten.add.Tensor(add_832, where_77);  add_832 = None
        add_834 = torch.ops.aten.add.Tensor(clone_140, where_77);  clone_140 = where_77 = None
        mul_1249 = torch.ops.aten.mul.Tensor(add_833, 0.25)
        add_835 = torch.ops.aten.add.Tensor(clone_141, mul_1249);  clone_141 = mul_1249 = None
        sub_271 = torch.ops.aten.sub.Tensor(1, sigmoid_48)
        mul_1250 = torch.ops.aten.mul.Tensor(sigmoid_48, sub_271);  sigmoid_48 = sub_271 = None
        mul_1251 = torch.ops.aten.mul.Tensor(add_835, mul_1250);  add_835 = mul_1250 = None
        mul_1252 = torch.ops.aten.mul.Tensor(mul_1251, 2.0)
        add_836 = torch.ops.aten.add.Tensor(add_826, mul_1252);  add_826 = mul_1252 = None
        mul_1253 = torch.ops.aten.mul.Tensor(mul_1251, 4.0);  mul_1251 = None
        add_837 = torch.ops.aten.add.Tensor(add_827, mul_1253);  add_827 = mul_1253 = None
        where_78 = torch.ops.aten.where.self(ge_78, add_836, full_default_9);  ge_78 = add_836 = None
        mul_1254 = torch.ops.aten.mul.Tensor(where_78, 0.05)
        mul_1255 = torch.ops.aten.mul.Tensor(mul_1254, sub_192);  mul_1254 = sub_192 = None
        add_838 = torch.ops.aten.add.Tensor(mul_1245, mul_1255);  mul_1245 = None
        add_839 = torch.ops.aten.add.Tensor(add_838, mul_1255);  add_838 = mul_1255 = None
        mul_1257 = torch.ops.aten.mul.Tensor(where_78, 0.95);  where_78 = None
        add_840 = torch.ops.aten.add.Tensor(clone_142, add_839);  clone_142 = add_839 = None
        mul_1258 = torch.ops.aten.mul.Tensor(add_837, 0.05)
        add_841 = torch.ops.aten.add.Tensor(add_840, mul_1258);  add_840 = mul_1258 = None
        mul_1259 = torch.ops.aten.mul.Tensor(add_837, 0.95);  add_837 = None
        convert_element_type_15 = torch.ops.prims.convert_element_type.default(add_831, torch.bfloat16)
        mul_1260 = torch.ops.aten.mul.Tensor(convert_element_type_15, 0.05);  convert_element_type_15 = None
        mul_1261 = torch.ops.aten.mul.Tensor(add_831, 0.95);  add_831 = None
        div_222 = torch.ops.aten.div.Tensor(div_96, clamp_min_240);  div_96 = None
        neg_47 = torch.ops.aten.neg.default(add_841)
        mul_1262 = torch.ops.aten.mul.Tensor(neg_47, div_222);  neg_47 = div_222 = None
        div_223 = torch.ops.aten.div.Tensor(add_841, clamp_min_240);  add_841 = clamp_min_240 = None
        add_842 = torch.ops.aten.add.Tensor(add_834, mul_1262);  add_834 = mul_1262 = None
        slice_scatter_2251 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1260, 1, 48, 49);  mul_1260 = None
        add_843 = torch.ops.aten.add.Tensor(add_822, slice_scatter_2251);  add_822 = slice_scatter_2251 = None
        slice_scatter_2254 = torch.ops.aten.slice_scatter.default(full_default_17, div_223, 1, 48, 49);  div_223 = None
        add_844 = torch.ops.aten.add.Tensor(add_823, slice_scatter_2254);  add_823 = slice_scatter_2254 = None
        ge_79 = torch.ops.aten.ge.Scalar(exp_95, 1e-06)
        where_79 = torch.ops.aten.where.self(ge_79, add_842, full_default_9);  ge_79 = add_842 = None
        mul_1263 = torch.ops.aten.mul.Tensor(where_79, exp_95);  where_79 = None
        add_845 = torch.ops.aten.add.Tensor(where_76, mul_1263);  where_76 = mul_1263 = None
        slice_10202 = torch.ops.aten.slice.Tensor(slice_scatter_2224, 1, 47, 48)
        clone_144 = torch.ops.aten.clone.default(slice_10202, memory_format = torch.contiguous_format)
        copy_865 = torch.ops.aten.copy.default(slice_10202, full_default);  slice_10202 = None
        slice_scatter_2257 = torch.ops.aten.slice_scatter.default(slice_scatter_2224, copy_865, 1, 47, 48);  slice_scatter_2224 = copy_865 = None
        add_846 = torch.ops.aten.add.Tensor(mul_1261, clone_144);  mul_1261 = clone_144 = None
        slice_10213 = torch.ops.aten.slice.Tensor(slice_scatter_2227, 1, 47, 48)
        clone_145 = torch.ops.aten.clone.default(slice_10213, memory_format = torch.contiguous_format)
        copy_867 = torch.ops.aten.copy.default(slice_10213, full_default);  slice_10213 = None
        slice_scatter_2260 = torch.ops.aten.slice_scatter.default(slice_scatter_2227, copy_867, 1, 47, 48);  slice_scatter_2227 = copy_867 = None
        add_847 = torch.ops.aten.add.Tensor(mul_1257, clone_145);  mul_1257 = clone_145 = None
        slice_10224 = torch.ops.aten.slice.Tensor(slice_scatter_2230, 1, 47, 48)
        clone_146 = torch.ops.aten.clone.default(slice_10224, memory_format = torch.contiguous_format)
        copy_869 = torch.ops.aten.copy.default(slice_10224, full_default);  slice_10224 = None
        slice_scatter_2263 = torch.ops.aten.slice_scatter.default(slice_scatter_2230, copy_869, 1, 47, 48);  slice_scatter_2230 = copy_869 = None
        add_848 = torch.ops.aten.add.Tensor(mul_1259, clone_146);  mul_1259 = clone_146 = None
        slice_10235 = torch.ops.aten.slice.Tensor(slice_scatter_2233, 1, 47, 48)
        clone_147 = torch.ops.aten.clone.default(slice_10235, memory_format = torch.contiguous_format)
        copy_871 = torch.ops.aten.copy.default(slice_10235, full_default);  slice_10235 = None
        slice_scatter_2266 = torch.ops.aten.slice_scatter.default(slice_scatter_2233, copy_871, 1, 47, 48);  slice_scatter_2233 = copy_871 = None
        add_849 = torch.ops.aten.add.Tensor(add_833, clone_147);  add_833 = clone_147 = None
        slice_10246 = torch.ops.aten.slice.Tensor(slice_scatter_2236, 1, 47, 48)
        clone_148 = torch.ops.aten.clone.default(slice_10246, memory_format = torch.contiguous_format)
        copy_873 = torch.ops.aten.copy.default(slice_10246, full_default);  slice_10246 = None
        slice_scatter_2269 = torch.ops.aten.slice_scatter.default(slice_scatter_2236, copy_873, 1, 47, 48);  slice_scatter_2236 = copy_873 = None
        slice_10257 = torch.ops.aten.slice.Tensor(slice_scatter_2239, 1, 47, 48)
        clone_149 = torch.ops.aten.clone.default(slice_10257, memory_format = torch.contiguous_format)
        copy_875 = torch.ops.aten.copy.default(slice_10257, full_default);  slice_10257 = None
        slice_scatter_2272 = torch.ops.aten.slice_scatter.default(slice_scatter_2239, copy_875, 1, 47, 48);  slice_scatter_2239 = copy_875 = None
        slice_10268 = torch.ops.aten.slice.Tensor(slice_scatter_2242, 1, 47, 48)
        clone_150 = torch.ops.aten.clone.default(slice_10268, memory_format = torch.contiguous_format)
        copy_877 = torch.ops.aten.copy.default(slice_10268, full_default);  slice_10268 = None
        slice_scatter_2275 = torch.ops.aten.slice_scatter.default(slice_scatter_2242, copy_877, 1, 47, 48);  slice_scatter_2242 = copy_877 = None
        slice_10279 = torch.ops.aten.slice.Tensor(slice_scatter_2245, 1, 47, 48)
        clone_151 = torch.ops.aten.clone.default(slice_10279, memory_format = torch.contiguous_format)
        copy_879 = torch.ops.aten.copy.default(slice_10279, full_default);  slice_10279 = None
        slice_scatter_2278 = torch.ops.aten.slice_scatter.default(slice_scatter_2245, copy_879, 1, 47, 48);  slice_scatter_2245 = copy_879 = None
        slice_10290 = torch.ops.aten.slice.Tensor(slice_scatter_2248, 1, 47, 48)
        clone_152 = torch.ops.aten.clone.default(slice_10290, memory_format = torch.contiguous_format)
        copy_881 = torch.ops.aten.copy.default(slice_10290, full_default);  slice_10290 = None
        slice_scatter_2281 = torch.ops.aten.slice_scatter.default(slice_scatter_2248, copy_881, 1, 47, 48);  slice_scatter_2248 = copy_881 = None
        add_382 = torch.ops.aten.add.Tensor(add_381, clamp_min_235)
        clamp_min_237 = torch.ops.aten.clamp_min.default(add_382, 1e-06)
        div_95 = torch.ops.aten.div.Tensor(add_381, clamp_min_237)
        sub_191 = torch.ops.aten.sub.Tensor(1.0, div_95)
        mul_671 = torch.ops.aten.mul.Tensor(sub_191, add_381)
        ge_80 = torch.ops.aten.ge.Scalar(mul_671, 1e-06);  mul_671 = None
        where_80 = torch.ops.aten.where.self(ge_80, add_849, full_default_9);  ge_80 = add_849 = None
        mul_1264 = torch.ops.aten.mul.Tensor(where_80, sub_191);  sub_191 = None
        mul_1265 = torch.ops.aten.mul.Tensor(where_80, add_381);  where_80 = add_381 = None
        neg_48 = torch.ops.aten.neg.default(mul_1265);  mul_1265 = None
        add_850 = torch.ops.aten.add.Tensor(clone_152, neg_48);  clone_152 = neg_48 = None
        mul_1266 = torch.ops.aten.mul.Tensor(clone_148, exp_95);  clone_148 = exp_95 = None
        add_851 = torch.ops.aten.add.Tensor(add_845, mul_1266);  add_845 = mul_1266 = None
        where_81 = torch.ops.aten.where.self(logical_and_16, add_851, full_default_9);  logical_and_16 = add_851 = None
        mul_1267 = torch.ops.aten.mul.Tensor(where_81, 0.02)
        slice_6326 = torch.ops.aten.slice.Tensor(primals_4, 1, 47, 48)
        mul_668 = torch.ops.aten.mul.Tensor(add_376, slice_6326);  add_376 = None
        mul_1268 = torch.ops.aten.mul.Tensor(mul_1267, mul_668);  mul_668 = None
        sub_188 = torch.ops.aten.sub.Tensor(div_94, 1.0)
        mul_1269 = torch.ops.aten.mul.Tensor(mul_1267, sub_188);  mul_1267 = None
        mul_1270 = torch.ops.aten.mul.Tensor(mul_1269, slice_6326);  mul_1269 = slice_6326 = None
        add_852 = torch.ops.aten.add.Tensor(add_846, mul_1270);  add_846 = mul_1270 = None
        div_225 = torch.ops.aten.div.Tensor(div_95, clamp_min_237);  div_95 = None
        neg_49 = torch.ops.aten.neg.default(add_850)
        mul_1271 = torch.ops.aten.mul.Tensor(neg_49, div_225);  neg_49 = div_225 = None
        div_226 = torch.ops.aten.div.Tensor(add_850, clamp_min_237);  add_850 = clamp_min_237 = None
        add_853 = torch.ops.aten.add.Tensor(mul_1264, div_226);  mul_1264 = div_226 = None
        ge_82 = torch.ops.aten.ge.Scalar(add_382, 1e-06);  add_382 = None
        where_82 = torch.ops.aten.where.self(ge_82, mul_1271, full_default_9);  ge_82 = mul_1271 = None
        add_854 = torch.ops.aten.add.Tensor(add_853, where_82);  add_853 = None
        add_855 = torch.ops.aten.add.Tensor(clone_149, where_82);  clone_149 = where_82 = None
        mul_1272 = torch.ops.aten.mul.Tensor(add_854, 0.25)
        add_856 = torch.ops.aten.add.Tensor(clone_150, mul_1272);  clone_150 = mul_1272 = None
        sub_272 = torch.ops.aten.sub.Tensor(1, sigmoid_47)
        mul_1273 = torch.ops.aten.mul.Tensor(sigmoid_47, sub_272);  sigmoid_47 = sub_272 = None
        mul_1274 = torch.ops.aten.mul.Tensor(add_856, mul_1273);  add_856 = mul_1273 = None
        mul_1275 = torch.ops.aten.mul.Tensor(mul_1274, 2.0)
        add_857 = torch.ops.aten.add.Tensor(add_847, mul_1275);  add_847 = mul_1275 = None
        mul_1276 = torch.ops.aten.mul.Tensor(mul_1274, 4.0);  mul_1274 = None
        add_858 = torch.ops.aten.add.Tensor(add_848, mul_1276);  add_848 = mul_1276 = None
        where_83 = torch.ops.aten.where.self(ge_83, add_857, full_default_9);  ge_83 = add_857 = None
        mul_1277 = torch.ops.aten.mul.Tensor(where_83, 0.05)
        mul_1278 = torch.ops.aten.mul.Tensor(mul_1277, sub_188);  mul_1277 = sub_188 = None
        add_859 = torch.ops.aten.add.Tensor(mul_1268, mul_1278);  mul_1268 = None
        add_860 = torch.ops.aten.add.Tensor(add_859, mul_1278);  add_859 = mul_1278 = None
        mul_1280 = torch.ops.aten.mul.Tensor(where_83, 0.95);  where_83 = None
        add_861 = torch.ops.aten.add.Tensor(clone_151, add_860);  clone_151 = add_860 = None
        mul_1281 = torch.ops.aten.mul.Tensor(add_858, 0.05)
        add_862 = torch.ops.aten.add.Tensor(add_861, mul_1281);  add_861 = mul_1281 = None
        mul_1282 = torch.ops.aten.mul.Tensor(add_858, 0.95);  add_858 = None
        convert_element_type_16 = torch.ops.prims.convert_element_type.default(add_852, torch.bfloat16)
        mul_1283 = torch.ops.aten.mul.Tensor(convert_element_type_16, 0.05);  convert_element_type_16 = None
        mul_1284 = torch.ops.aten.mul.Tensor(add_852, 0.95);  add_852 = None
        div_228 = torch.ops.aten.div.Tensor(div_94, clamp_min_235);  div_94 = None
        neg_50 = torch.ops.aten.neg.default(add_862)
        mul_1285 = torch.ops.aten.mul.Tensor(neg_50, div_228);  neg_50 = div_228 = None
        div_229 = torch.ops.aten.div.Tensor(add_862, clamp_min_235);  add_862 = clamp_min_235 = None
        add_863 = torch.ops.aten.add.Tensor(add_855, mul_1285);  add_855 = mul_1285 = None
        slice_scatter_2284 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1283, 1, 47, 48);  mul_1283 = None
        add_864 = torch.ops.aten.add.Tensor(add_843, slice_scatter_2284);  add_843 = slice_scatter_2284 = None
        slice_scatter_2287 = torch.ops.aten.slice_scatter.default(full_default_17, div_229, 1, 47, 48);  div_229 = None
        add_865 = torch.ops.aten.add.Tensor(add_844, slice_scatter_2287);  add_844 = slice_scatter_2287 = None
        ge_84 = torch.ops.aten.ge.Scalar(exp_93, 1e-06)
        where_84 = torch.ops.aten.where.self(ge_84, add_863, full_default_9);  ge_84 = add_863 = None
        mul_1286 = torch.ops.aten.mul.Tensor(where_84, exp_93);  where_84 = None
        add_866 = torch.ops.aten.add.Tensor(where_81, mul_1286);  where_81 = mul_1286 = None
        slice_10301 = torch.ops.aten.slice.Tensor(slice_scatter_2257, 1, 46, 47)
        clone_153 = torch.ops.aten.clone.default(slice_10301, memory_format = torch.contiguous_format)
        copy_883 = torch.ops.aten.copy.default(slice_10301, full_default);  slice_10301 = None
        slice_scatter_2290 = torch.ops.aten.slice_scatter.default(slice_scatter_2257, copy_883, 1, 46, 47);  slice_scatter_2257 = copy_883 = None
        add_867 = torch.ops.aten.add.Tensor(mul_1284, clone_153);  mul_1284 = clone_153 = None
        slice_10312 = torch.ops.aten.slice.Tensor(slice_scatter_2260, 1, 46, 47)
        clone_154 = torch.ops.aten.clone.default(slice_10312, memory_format = torch.contiguous_format)
        copy_885 = torch.ops.aten.copy.default(slice_10312, full_default);  slice_10312 = None
        slice_scatter_2293 = torch.ops.aten.slice_scatter.default(slice_scatter_2260, copy_885, 1, 46, 47);  slice_scatter_2260 = copy_885 = None
        add_868 = torch.ops.aten.add.Tensor(mul_1280, clone_154);  mul_1280 = clone_154 = None
        slice_10323 = torch.ops.aten.slice.Tensor(slice_scatter_2263, 1, 46, 47)
        clone_155 = torch.ops.aten.clone.default(slice_10323, memory_format = torch.contiguous_format)
        copy_887 = torch.ops.aten.copy.default(slice_10323, full_default);  slice_10323 = None
        slice_scatter_2296 = torch.ops.aten.slice_scatter.default(slice_scatter_2263, copy_887, 1, 46, 47);  slice_scatter_2263 = copy_887 = None
        add_869 = torch.ops.aten.add.Tensor(mul_1282, clone_155);  mul_1282 = clone_155 = None
        slice_10334 = torch.ops.aten.slice.Tensor(slice_scatter_2266, 1, 46, 47)
        clone_156 = torch.ops.aten.clone.default(slice_10334, memory_format = torch.contiguous_format)
        copy_889 = torch.ops.aten.copy.default(slice_10334, full_default);  slice_10334 = None
        slice_scatter_2299 = torch.ops.aten.slice_scatter.default(slice_scatter_2266, copy_889, 1, 46, 47);  slice_scatter_2266 = copy_889 = None
        add_870 = torch.ops.aten.add.Tensor(add_854, clone_156);  add_854 = clone_156 = None
        slice_10345 = torch.ops.aten.slice.Tensor(slice_scatter_2269, 1, 46, 47)
        clone_157 = torch.ops.aten.clone.default(slice_10345, memory_format = torch.contiguous_format)
        copy_891 = torch.ops.aten.copy.default(slice_10345, full_default);  slice_10345 = None
        slice_scatter_2302 = torch.ops.aten.slice_scatter.default(slice_scatter_2269, copy_891, 1, 46, 47);  slice_scatter_2269 = copy_891 = None
        slice_10356 = torch.ops.aten.slice.Tensor(slice_scatter_2272, 1, 46, 47)
        clone_158 = torch.ops.aten.clone.default(slice_10356, memory_format = torch.contiguous_format)
        copy_893 = torch.ops.aten.copy.default(slice_10356, full_default);  slice_10356 = None
        slice_scatter_2305 = torch.ops.aten.slice_scatter.default(slice_scatter_2272, copy_893, 1, 46, 47);  slice_scatter_2272 = copy_893 = None
        slice_10367 = torch.ops.aten.slice.Tensor(slice_scatter_2275, 1, 46, 47)
        clone_159 = torch.ops.aten.clone.default(slice_10367, memory_format = torch.contiguous_format)
        copy_895 = torch.ops.aten.copy.default(slice_10367, full_default);  slice_10367 = None
        slice_scatter_2308 = torch.ops.aten.slice_scatter.default(slice_scatter_2275, copy_895, 1, 46, 47);  slice_scatter_2275 = copy_895 = None
        slice_10378 = torch.ops.aten.slice.Tensor(slice_scatter_2278, 1, 46, 47)
        clone_160 = torch.ops.aten.clone.default(slice_10378, memory_format = torch.contiguous_format)
        copy_897 = torch.ops.aten.copy.default(slice_10378, full_default);  slice_10378 = None
        slice_scatter_2311 = torch.ops.aten.slice_scatter.default(slice_scatter_2278, copy_897, 1, 46, 47);  slice_scatter_2278 = copy_897 = None
        slice_10389 = torch.ops.aten.slice.Tensor(slice_scatter_2281, 1, 46, 47)
        clone_161 = torch.ops.aten.clone.default(slice_10389, memory_format = torch.contiguous_format)
        copy_899 = torch.ops.aten.copy.default(slice_10389, full_default);  slice_10389 = None
        slice_scatter_2314 = torch.ops.aten.slice_scatter.default(slice_scatter_2281, copy_899, 1, 46, 47);  slice_scatter_2281 = copy_899 = None
        add_374 = torch.ops.aten.add.Tensor(add_373, clamp_min_230)
        clamp_min_232 = torch.ops.aten.clamp_min.default(add_374, 1e-06)
        div_93 = torch.ops.aten.div.Tensor(add_373, clamp_min_232)
        sub_187 = torch.ops.aten.sub.Tensor(1.0, div_93)
        mul_657 = torch.ops.aten.mul.Tensor(sub_187, add_373)
        ge_85 = torch.ops.aten.ge.Scalar(mul_657, 1e-06);  mul_657 = None
        where_85 = torch.ops.aten.where.self(ge_85, add_870, full_default_9);  ge_85 = add_870 = None
        mul_1287 = torch.ops.aten.mul.Tensor(where_85, sub_187);  sub_187 = None
        mul_1288 = torch.ops.aten.mul.Tensor(where_85, add_373);  where_85 = add_373 = None
        neg_51 = torch.ops.aten.neg.default(mul_1288);  mul_1288 = None
        add_871 = torch.ops.aten.add.Tensor(clone_161, neg_51);  clone_161 = neg_51 = None
        mul_1289 = torch.ops.aten.mul.Tensor(clone_157, exp_93);  clone_157 = exp_93 = None
        add_872 = torch.ops.aten.add.Tensor(add_866, mul_1289);  add_866 = mul_1289 = None
        where_86 = torch.ops.aten.where.self(logical_and_17, add_872, full_default_9);  logical_and_17 = add_872 = None
        mul_1290 = torch.ops.aten.mul.Tensor(where_86, 0.02)
        slice_6191 = torch.ops.aten.slice.Tensor(primals_4, 1, 46, 47)
        mul_654 = torch.ops.aten.mul.Tensor(add_368, slice_6191);  add_368 = None
        mul_1291 = torch.ops.aten.mul.Tensor(mul_1290, mul_654);  mul_654 = None
        sub_184 = torch.ops.aten.sub.Tensor(div_92, 1.0)
        mul_1292 = torch.ops.aten.mul.Tensor(mul_1290, sub_184);  mul_1290 = None
        mul_1293 = torch.ops.aten.mul.Tensor(mul_1292, slice_6191);  mul_1292 = slice_6191 = None
        add_873 = torch.ops.aten.add.Tensor(add_867, mul_1293);  add_867 = mul_1293 = None
        div_231 = torch.ops.aten.div.Tensor(div_93, clamp_min_232);  div_93 = None
        neg_52 = torch.ops.aten.neg.default(add_871)
        mul_1294 = torch.ops.aten.mul.Tensor(neg_52, div_231);  neg_52 = div_231 = None
        div_232 = torch.ops.aten.div.Tensor(add_871, clamp_min_232);  add_871 = clamp_min_232 = None
        add_874 = torch.ops.aten.add.Tensor(mul_1287, div_232);  mul_1287 = div_232 = None
        ge_87 = torch.ops.aten.ge.Scalar(add_374, 1e-06);  add_374 = None
        where_87 = torch.ops.aten.where.self(ge_87, mul_1294, full_default_9);  ge_87 = mul_1294 = None
        add_875 = torch.ops.aten.add.Tensor(add_874, where_87);  add_874 = None
        add_876 = torch.ops.aten.add.Tensor(clone_158, where_87);  clone_158 = where_87 = None
        mul_1295 = torch.ops.aten.mul.Tensor(add_875, 0.25)
        add_877 = torch.ops.aten.add.Tensor(clone_159, mul_1295);  clone_159 = mul_1295 = None
        sub_273 = torch.ops.aten.sub.Tensor(1, sigmoid_46)
        mul_1296 = torch.ops.aten.mul.Tensor(sigmoid_46, sub_273);  sigmoid_46 = sub_273 = None
        mul_1297 = torch.ops.aten.mul.Tensor(add_877, mul_1296);  add_877 = mul_1296 = None
        mul_1298 = torch.ops.aten.mul.Tensor(mul_1297, 2.0)
        add_878 = torch.ops.aten.add.Tensor(add_868, mul_1298);  add_868 = mul_1298 = None
        mul_1299 = torch.ops.aten.mul.Tensor(mul_1297, 4.0);  mul_1297 = None
        add_879 = torch.ops.aten.add.Tensor(add_869, mul_1299);  add_869 = mul_1299 = None
        where_88 = torch.ops.aten.where.self(ge_88, add_878, full_default_9);  ge_88 = add_878 = None
        mul_1300 = torch.ops.aten.mul.Tensor(where_88, 0.05)
        mul_1301 = torch.ops.aten.mul.Tensor(mul_1300, sub_184);  mul_1300 = sub_184 = None
        add_880 = torch.ops.aten.add.Tensor(mul_1291, mul_1301);  mul_1291 = None
        add_881 = torch.ops.aten.add.Tensor(add_880, mul_1301);  add_880 = mul_1301 = None
        mul_1303 = torch.ops.aten.mul.Tensor(where_88, 0.95);  where_88 = None
        add_882 = torch.ops.aten.add.Tensor(clone_160, add_881);  clone_160 = add_881 = None
        mul_1304 = torch.ops.aten.mul.Tensor(add_879, 0.05)
        add_883 = torch.ops.aten.add.Tensor(add_882, mul_1304);  add_882 = mul_1304 = None
        mul_1305 = torch.ops.aten.mul.Tensor(add_879, 0.95);  add_879 = None
        convert_element_type_17 = torch.ops.prims.convert_element_type.default(add_873, torch.bfloat16)
        mul_1306 = torch.ops.aten.mul.Tensor(convert_element_type_17, 0.05);  convert_element_type_17 = None
        mul_1307 = torch.ops.aten.mul.Tensor(add_873, 0.95);  add_873 = None
        div_234 = torch.ops.aten.div.Tensor(div_92, clamp_min_230);  div_92 = None
        neg_53 = torch.ops.aten.neg.default(add_883)
        mul_1308 = torch.ops.aten.mul.Tensor(neg_53, div_234);  neg_53 = div_234 = None
        div_235 = torch.ops.aten.div.Tensor(add_883, clamp_min_230);  add_883 = clamp_min_230 = None
        add_884 = torch.ops.aten.add.Tensor(add_876, mul_1308);  add_876 = mul_1308 = None
        slice_scatter_2317 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1306, 1, 46, 47);  mul_1306 = None
        add_885 = torch.ops.aten.add.Tensor(add_864, slice_scatter_2317);  add_864 = slice_scatter_2317 = None
        slice_scatter_2320 = torch.ops.aten.slice_scatter.default(full_default_17, div_235, 1, 46, 47);  div_235 = None
        add_886 = torch.ops.aten.add.Tensor(add_865, slice_scatter_2320);  add_865 = slice_scatter_2320 = None
        ge_89 = torch.ops.aten.ge.Scalar(exp_91, 1e-06)
        where_89 = torch.ops.aten.where.self(ge_89, add_884, full_default_9);  ge_89 = add_884 = None
        mul_1309 = torch.ops.aten.mul.Tensor(where_89, exp_91);  where_89 = None
        add_887 = torch.ops.aten.add.Tensor(where_86, mul_1309);  where_86 = mul_1309 = None
        slice_10400 = torch.ops.aten.slice.Tensor(slice_scatter_2290, 1, 45, 46)
        clone_162 = torch.ops.aten.clone.default(slice_10400, memory_format = torch.contiguous_format)
        copy_901 = torch.ops.aten.copy.default(slice_10400, full_default);  slice_10400 = None
        slice_scatter_2323 = torch.ops.aten.slice_scatter.default(slice_scatter_2290, copy_901, 1, 45, 46);  slice_scatter_2290 = copy_901 = None
        add_888 = torch.ops.aten.add.Tensor(mul_1307, clone_162);  mul_1307 = clone_162 = None
        slice_10411 = torch.ops.aten.slice.Tensor(slice_scatter_2293, 1, 45, 46)
        clone_163 = torch.ops.aten.clone.default(slice_10411, memory_format = torch.contiguous_format)
        copy_903 = torch.ops.aten.copy.default(slice_10411, full_default);  slice_10411 = None
        slice_scatter_2326 = torch.ops.aten.slice_scatter.default(slice_scatter_2293, copy_903, 1, 45, 46);  slice_scatter_2293 = copy_903 = None
        add_889 = torch.ops.aten.add.Tensor(mul_1303, clone_163);  mul_1303 = clone_163 = None
        slice_10422 = torch.ops.aten.slice.Tensor(slice_scatter_2296, 1, 45, 46)
        clone_164 = torch.ops.aten.clone.default(slice_10422, memory_format = torch.contiguous_format)
        copy_905 = torch.ops.aten.copy.default(slice_10422, full_default);  slice_10422 = None
        slice_scatter_2329 = torch.ops.aten.slice_scatter.default(slice_scatter_2296, copy_905, 1, 45, 46);  slice_scatter_2296 = copy_905 = None
        add_890 = torch.ops.aten.add.Tensor(mul_1305, clone_164);  mul_1305 = clone_164 = None
        slice_10433 = torch.ops.aten.slice.Tensor(slice_scatter_2299, 1, 45, 46)
        clone_165 = torch.ops.aten.clone.default(slice_10433, memory_format = torch.contiguous_format)
        copy_907 = torch.ops.aten.copy.default(slice_10433, full_default);  slice_10433 = None
        slice_scatter_2332 = torch.ops.aten.slice_scatter.default(slice_scatter_2299, copy_907, 1, 45, 46);  slice_scatter_2299 = copy_907 = None
        add_891 = torch.ops.aten.add.Tensor(add_875, clone_165);  add_875 = clone_165 = None
        slice_10444 = torch.ops.aten.slice.Tensor(slice_scatter_2302, 1, 45, 46)
        clone_166 = torch.ops.aten.clone.default(slice_10444, memory_format = torch.contiguous_format)
        copy_909 = torch.ops.aten.copy.default(slice_10444, full_default);  slice_10444 = None
        slice_scatter_2335 = torch.ops.aten.slice_scatter.default(slice_scatter_2302, copy_909, 1, 45, 46);  slice_scatter_2302 = copy_909 = None
        slice_10455 = torch.ops.aten.slice.Tensor(slice_scatter_2305, 1, 45, 46)
        clone_167 = torch.ops.aten.clone.default(slice_10455, memory_format = torch.contiguous_format)
        copy_911 = torch.ops.aten.copy.default(slice_10455, full_default);  slice_10455 = None
        slice_scatter_2338 = torch.ops.aten.slice_scatter.default(slice_scatter_2305, copy_911, 1, 45, 46);  slice_scatter_2305 = copy_911 = None
        slice_10466 = torch.ops.aten.slice.Tensor(slice_scatter_2308, 1, 45, 46)
        clone_168 = torch.ops.aten.clone.default(slice_10466, memory_format = torch.contiguous_format)
        copy_913 = torch.ops.aten.copy.default(slice_10466, full_default);  slice_10466 = None
        slice_scatter_2341 = torch.ops.aten.slice_scatter.default(slice_scatter_2308, copy_913, 1, 45, 46);  slice_scatter_2308 = copy_913 = None
        slice_10477 = torch.ops.aten.slice.Tensor(slice_scatter_2311, 1, 45, 46)
        clone_169 = torch.ops.aten.clone.default(slice_10477, memory_format = torch.contiguous_format)
        copy_915 = torch.ops.aten.copy.default(slice_10477, full_default);  slice_10477 = None
        slice_scatter_2344 = torch.ops.aten.slice_scatter.default(slice_scatter_2311, copy_915, 1, 45, 46);  slice_scatter_2311 = copy_915 = None
        slice_10488 = torch.ops.aten.slice.Tensor(slice_scatter_2314, 1, 45, 46)
        clone_170 = torch.ops.aten.clone.default(slice_10488, memory_format = torch.contiguous_format)
        copy_917 = torch.ops.aten.copy.default(slice_10488, full_default);  slice_10488 = None
        slice_scatter_2347 = torch.ops.aten.slice_scatter.default(slice_scatter_2314, copy_917, 1, 45, 46);  slice_scatter_2314 = copy_917 = None
        add_366 = torch.ops.aten.add.Tensor(add_365, clamp_min_225)
        clamp_min_227 = torch.ops.aten.clamp_min.default(add_366, 1e-06)
        div_91 = torch.ops.aten.div.Tensor(add_365, clamp_min_227)
        sub_183 = torch.ops.aten.sub.Tensor(1.0, div_91)
        mul_643 = torch.ops.aten.mul.Tensor(sub_183, add_365)
        ge_90 = torch.ops.aten.ge.Scalar(mul_643, 1e-06);  mul_643 = None
        where_90 = torch.ops.aten.where.self(ge_90, add_891, full_default_9);  ge_90 = add_891 = None
        mul_1310 = torch.ops.aten.mul.Tensor(where_90, sub_183);  sub_183 = None
        mul_1311 = torch.ops.aten.mul.Tensor(where_90, add_365);  where_90 = add_365 = None
        neg_54 = torch.ops.aten.neg.default(mul_1311);  mul_1311 = None
        add_892 = torch.ops.aten.add.Tensor(clone_170, neg_54);  clone_170 = neg_54 = None
        mul_1312 = torch.ops.aten.mul.Tensor(clone_166, exp_91);  clone_166 = exp_91 = None
        add_893 = torch.ops.aten.add.Tensor(add_887, mul_1312);  add_887 = mul_1312 = None
        where_91 = torch.ops.aten.where.self(logical_and_18, add_893, full_default_9);  logical_and_18 = add_893 = None
        mul_1313 = torch.ops.aten.mul.Tensor(where_91, 0.02)
        slice_6056 = torch.ops.aten.slice.Tensor(primals_4, 1, 45, 46)
        mul_640 = torch.ops.aten.mul.Tensor(add_360, slice_6056);  add_360 = None
        mul_1314 = torch.ops.aten.mul.Tensor(mul_1313, mul_640);  mul_640 = None
        sub_180 = torch.ops.aten.sub.Tensor(div_90, 1.0)
        mul_1315 = torch.ops.aten.mul.Tensor(mul_1313, sub_180);  mul_1313 = None
        mul_1316 = torch.ops.aten.mul.Tensor(mul_1315, slice_6056);  mul_1315 = slice_6056 = None
        add_894 = torch.ops.aten.add.Tensor(add_888, mul_1316);  add_888 = mul_1316 = None
        div_237 = torch.ops.aten.div.Tensor(div_91, clamp_min_227);  div_91 = None
        neg_55 = torch.ops.aten.neg.default(add_892)
        mul_1317 = torch.ops.aten.mul.Tensor(neg_55, div_237);  neg_55 = div_237 = None
        div_238 = torch.ops.aten.div.Tensor(add_892, clamp_min_227);  add_892 = clamp_min_227 = None
        add_895 = torch.ops.aten.add.Tensor(mul_1310, div_238);  mul_1310 = div_238 = None
        ge_92 = torch.ops.aten.ge.Scalar(add_366, 1e-06);  add_366 = None
        where_92 = torch.ops.aten.where.self(ge_92, mul_1317, full_default_9);  ge_92 = mul_1317 = None
        add_896 = torch.ops.aten.add.Tensor(add_895, where_92);  add_895 = None
        add_897 = torch.ops.aten.add.Tensor(clone_167, where_92);  clone_167 = where_92 = None
        mul_1318 = torch.ops.aten.mul.Tensor(add_896, 0.25)
        add_898 = torch.ops.aten.add.Tensor(clone_168, mul_1318);  clone_168 = mul_1318 = None
        sub_274 = torch.ops.aten.sub.Tensor(1, sigmoid_45)
        mul_1319 = torch.ops.aten.mul.Tensor(sigmoid_45, sub_274);  sigmoid_45 = sub_274 = None
        mul_1320 = torch.ops.aten.mul.Tensor(add_898, mul_1319);  add_898 = mul_1319 = None
        mul_1321 = torch.ops.aten.mul.Tensor(mul_1320, 2.0)
        add_899 = torch.ops.aten.add.Tensor(add_889, mul_1321);  add_889 = mul_1321 = None
        mul_1322 = torch.ops.aten.mul.Tensor(mul_1320, 4.0);  mul_1320 = None
        add_900 = torch.ops.aten.add.Tensor(add_890, mul_1322);  add_890 = mul_1322 = None
        where_93 = torch.ops.aten.where.self(ge_93, add_899, full_default_9);  ge_93 = add_899 = None
        mul_1323 = torch.ops.aten.mul.Tensor(where_93, 0.05)
        mul_1324 = torch.ops.aten.mul.Tensor(mul_1323, sub_180);  mul_1323 = sub_180 = None
        add_901 = torch.ops.aten.add.Tensor(mul_1314, mul_1324);  mul_1314 = None
        add_902 = torch.ops.aten.add.Tensor(add_901, mul_1324);  add_901 = mul_1324 = None
        mul_1326 = torch.ops.aten.mul.Tensor(where_93, 0.95);  where_93 = None
        add_903 = torch.ops.aten.add.Tensor(clone_169, add_902);  clone_169 = add_902 = None
        mul_1327 = torch.ops.aten.mul.Tensor(add_900, 0.05)
        add_904 = torch.ops.aten.add.Tensor(add_903, mul_1327);  add_903 = mul_1327 = None
        mul_1328 = torch.ops.aten.mul.Tensor(add_900, 0.95);  add_900 = None
        convert_element_type_18 = torch.ops.prims.convert_element_type.default(add_894, torch.bfloat16)
        mul_1329 = torch.ops.aten.mul.Tensor(convert_element_type_18, 0.05);  convert_element_type_18 = None
        mul_1330 = torch.ops.aten.mul.Tensor(add_894, 0.95);  add_894 = None
        div_240 = torch.ops.aten.div.Tensor(div_90, clamp_min_225);  div_90 = None
        neg_56 = torch.ops.aten.neg.default(add_904)
        mul_1331 = torch.ops.aten.mul.Tensor(neg_56, div_240);  neg_56 = div_240 = None
        div_241 = torch.ops.aten.div.Tensor(add_904, clamp_min_225);  add_904 = clamp_min_225 = None
        add_905 = torch.ops.aten.add.Tensor(add_897, mul_1331);  add_897 = mul_1331 = None
        slice_scatter_2350 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1329, 1, 45, 46);  mul_1329 = None
        add_906 = torch.ops.aten.add.Tensor(add_885, slice_scatter_2350);  add_885 = slice_scatter_2350 = None
        slice_scatter_2353 = torch.ops.aten.slice_scatter.default(full_default_17, div_241, 1, 45, 46);  div_241 = None
        add_907 = torch.ops.aten.add.Tensor(add_886, slice_scatter_2353);  add_886 = slice_scatter_2353 = None
        ge_94 = torch.ops.aten.ge.Scalar(exp_89, 1e-06)
        where_94 = torch.ops.aten.where.self(ge_94, add_905, full_default_9);  ge_94 = add_905 = None
        mul_1332 = torch.ops.aten.mul.Tensor(where_94, exp_89);  where_94 = None
        add_908 = torch.ops.aten.add.Tensor(where_91, mul_1332);  where_91 = mul_1332 = None
        slice_10499 = torch.ops.aten.slice.Tensor(slice_scatter_2323, 1, 44, 45)
        clone_171 = torch.ops.aten.clone.default(slice_10499, memory_format = torch.contiguous_format)
        copy_919 = torch.ops.aten.copy.default(slice_10499, full_default);  slice_10499 = None
        slice_scatter_2356 = torch.ops.aten.slice_scatter.default(slice_scatter_2323, copy_919, 1, 44, 45);  slice_scatter_2323 = copy_919 = None
        add_909 = torch.ops.aten.add.Tensor(mul_1330, clone_171);  mul_1330 = clone_171 = None
        slice_10510 = torch.ops.aten.slice.Tensor(slice_scatter_2326, 1, 44, 45)
        clone_172 = torch.ops.aten.clone.default(slice_10510, memory_format = torch.contiguous_format)
        copy_921 = torch.ops.aten.copy.default(slice_10510, full_default);  slice_10510 = None
        slice_scatter_2359 = torch.ops.aten.slice_scatter.default(slice_scatter_2326, copy_921, 1, 44, 45);  slice_scatter_2326 = copy_921 = None
        add_910 = torch.ops.aten.add.Tensor(mul_1326, clone_172);  mul_1326 = clone_172 = None
        slice_10521 = torch.ops.aten.slice.Tensor(slice_scatter_2329, 1, 44, 45)
        clone_173 = torch.ops.aten.clone.default(slice_10521, memory_format = torch.contiguous_format)
        copy_923 = torch.ops.aten.copy.default(slice_10521, full_default);  slice_10521 = None
        slice_scatter_2362 = torch.ops.aten.slice_scatter.default(slice_scatter_2329, copy_923, 1, 44, 45);  slice_scatter_2329 = copy_923 = None
        add_911 = torch.ops.aten.add.Tensor(mul_1328, clone_173);  mul_1328 = clone_173 = None
        slice_10532 = torch.ops.aten.slice.Tensor(slice_scatter_2332, 1, 44, 45)
        clone_174 = torch.ops.aten.clone.default(slice_10532, memory_format = torch.contiguous_format)
        copy_925 = torch.ops.aten.copy.default(slice_10532, full_default);  slice_10532 = None
        slice_scatter_2365 = torch.ops.aten.slice_scatter.default(slice_scatter_2332, copy_925, 1, 44, 45);  slice_scatter_2332 = copy_925 = None
        add_912 = torch.ops.aten.add.Tensor(add_896, clone_174);  add_896 = clone_174 = None
        slice_10543 = torch.ops.aten.slice.Tensor(slice_scatter_2335, 1, 44, 45)
        clone_175 = torch.ops.aten.clone.default(slice_10543, memory_format = torch.contiguous_format)
        copy_927 = torch.ops.aten.copy.default(slice_10543, full_default);  slice_10543 = None
        slice_scatter_2368 = torch.ops.aten.slice_scatter.default(slice_scatter_2335, copy_927, 1, 44, 45);  slice_scatter_2335 = copy_927 = None
        slice_10554 = torch.ops.aten.slice.Tensor(slice_scatter_2338, 1, 44, 45)
        clone_176 = torch.ops.aten.clone.default(slice_10554, memory_format = torch.contiguous_format)
        copy_929 = torch.ops.aten.copy.default(slice_10554, full_default);  slice_10554 = None
        slice_scatter_2371 = torch.ops.aten.slice_scatter.default(slice_scatter_2338, copy_929, 1, 44, 45);  slice_scatter_2338 = copy_929 = None
        slice_10565 = torch.ops.aten.slice.Tensor(slice_scatter_2341, 1, 44, 45)
        clone_177 = torch.ops.aten.clone.default(slice_10565, memory_format = torch.contiguous_format)
        copy_931 = torch.ops.aten.copy.default(slice_10565, full_default);  slice_10565 = None
        slice_scatter_2374 = torch.ops.aten.slice_scatter.default(slice_scatter_2341, copy_931, 1, 44, 45);  slice_scatter_2341 = copy_931 = None
        slice_10576 = torch.ops.aten.slice.Tensor(slice_scatter_2344, 1, 44, 45)
        clone_178 = torch.ops.aten.clone.default(slice_10576, memory_format = torch.contiguous_format)
        copy_933 = torch.ops.aten.copy.default(slice_10576, full_default);  slice_10576 = None
        slice_scatter_2377 = torch.ops.aten.slice_scatter.default(slice_scatter_2344, copy_933, 1, 44, 45);  slice_scatter_2344 = copy_933 = None
        slice_10587 = torch.ops.aten.slice.Tensor(slice_scatter_2347, 1, 44, 45)
        clone_179 = torch.ops.aten.clone.default(slice_10587, memory_format = torch.contiguous_format)
        copy_935 = torch.ops.aten.copy.default(slice_10587, full_default);  slice_10587 = None
        slice_scatter_2380 = torch.ops.aten.slice_scatter.default(slice_scatter_2347, copy_935, 1, 44, 45);  slice_scatter_2347 = copy_935 = None
        add_358 = torch.ops.aten.add.Tensor(add_357, clamp_min_220)
        clamp_min_222 = torch.ops.aten.clamp_min.default(add_358, 1e-06)
        div_89 = torch.ops.aten.div.Tensor(add_357, clamp_min_222)
        sub_179 = torch.ops.aten.sub.Tensor(1.0, div_89)
        mul_629 = torch.ops.aten.mul.Tensor(sub_179, add_357)
        ge_95 = torch.ops.aten.ge.Scalar(mul_629, 1e-06);  mul_629 = None
        where_95 = torch.ops.aten.where.self(ge_95, add_912, full_default_9);  ge_95 = add_912 = None
        mul_1333 = torch.ops.aten.mul.Tensor(where_95, sub_179);  sub_179 = None
        mul_1334 = torch.ops.aten.mul.Tensor(where_95, add_357);  where_95 = add_357 = None
        neg_57 = torch.ops.aten.neg.default(mul_1334);  mul_1334 = None
        add_913 = torch.ops.aten.add.Tensor(clone_179, neg_57);  clone_179 = neg_57 = None
        mul_1335 = torch.ops.aten.mul.Tensor(clone_175, exp_89);  clone_175 = exp_89 = None
        add_914 = torch.ops.aten.add.Tensor(add_908, mul_1335);  add_908 = mul_1335 = None
        where_96 = torch.ops.aten.where.self(logical_and_19, add_914, full_default_9);  logical_and_19 = add_914 = None
        mul_1336 = torch.ops.aten.mul.Tensor(where_96, 0.02)
        slice_5921 = torch.ops.aten.slice.Tensor(primals_4, 1, 44, 45)
        mul_626 = torch.ops.aten.mul.Tensor(add_352, slice_5921);  add_352 = None
        mul_1337 = torch.ops.aten.mul.Tensor(mul_1336, mul_626);  mul_626 = None
        sub_176 = torch.ops.aten.sub.Tensor(div_88, 1.0)
        mul_1338 = torch.ops.aten.mul.Tensor(mul_1336, sub_176);  mul_1336 = None
        mul_1339 = torch.ops.aten.mul.Tensor(mul_1338, slice_5921);  mul_1338 = slice_5921 = None
        add_915 = torch.ops.aten.add.Tensor(add_909, mul_1339);  add_909 = mul_1339 = None
        div_243 = torch.ops.aten.div.Tensor(div_89, clamp_min_222);  div_89 = None
        neg_58 = torch.ops.aten.neg.default(add_913)
        mul_1340 = torch.ops.aten.mul.Tensor(neg_58, div_243);  neg_58 = div_243 = None
        div_244 = torch.ops.aten.div.Tensor(add_913, clamp_min_222);  add_913 = clamp_min_222 = None
        add_916 = torch.ops.aten.add.Tensor(mul_1333, div_244);  mul_1333 = div_244 = None
        ge_97 = torch.ops.aten.ge.Scalar(add_358, 1e-06);  add_358 = None
        where_97 = torch.ops.aten.where.self(ge_97, mul_1340, full_default_9);  ge_97 = mul_1340 = None
        add_917 = torch.ops.aten.add.Tensor(add_916, where_97);  add_916 = None
        add_918 = torch.ops.aten.add.Tensor(clone_176, where_97);  clone_176 = where_97 = None
        mul_1341 = torch.ops.aten.mul.Tensor(add_917, 0.25)
        add_919 = torch.ops.aten.add.Tensor(clone_177, mul_1341);  clone_177 = mul_1341 = None
        sub_275 = torch.ops.aten.sub.Tensor(1, sigmoid_44)
        mul_1342 = torch.ops.aten.mul.Tensor(sigmoid_44, sub_275);  sigmoid_44 = sub_275 = None
        mul_1343 = torch.ops.aten.mul.Tensor(add_919, mul_1342);  add_919 = mul_1342 = None
        mul_1344 = torch.ops.aten.mul.Tensor(mul_1343, 2.0)
        add_920 = torch.ops.aten.add.Tensor(add_910, mul_1344);  add_910 = mul_1344 = None
        mul_1345 = torch.ops.aten.mul.Tensor(mul_1343, 4.0);  mul_1343 = None
        add_921 = torch.ops.aten.add.Tensor(add_911, mul_1345);  add_911 = mul_1345 = None
        where_98 = torch.ops.aten.where.self(ge_98, add_920, full_default_9);  ge_98 = add_920 = None
        mul_1346 = torch.ops.aten.mul.Tensor(where_98, 0.05)
        mul_1347 = torch.ops.aten.mul.Tensor(mul_1346, sub_176);  mul_1346 = sub_176 = None
        add_922 = torch.ops.aten.add.Tensor(mul_1337, mul_1347);  mul_1337 = None
        add_923 = torch.ops.aten.add.Tensor(add_922, mul_1347);  add_922 = mul_1347 = None
        mul_1349 = torch.ops.aten.mul.Tensor(where_98, 0.95);  where_98 = None
        add_924 = torch.ops.aten.add.Tensor(clone_178, add_923);  clone_178 = add_923 = None
        mul_1350 = torch.ops.aten.mul.Tensor(add_921, 0.05)
        add_925 = torch.ops.aten.add.Tensor(add_924, mul_1350);  add_924 = mul_1350 = None
        mul_1351 = torch.ops.aten.mul.Tensor(add_921, 0.95);  add_921 = None
        convert_element_type_19 = torch.ops.prims.convert_element_type.default(add_915, torch.bfloat16)
        mul_1352 = torch.ops.aten.mul.Tensor(convert_element_type_19, 0.05);  convert_element_type_19 = None
        mul_1353 = torch.ops.aten.mul.Tensor(add_915, 0.95);  add_915 = None
        div_246 = torch.ops.aten.div.Tensor(div_88, clamp_min_220);  div_88 = None
        neg_59 = torch.ops.aten.neg.default(add_925)
        mul_1354 = torch.ops.aten.mul.Tensor(neg_59, div_246);  neg_59 = div_246 = None
        div_247 = torch.ops.aten.div.Tensor(add_925, clamp_min_220);  add_925 = clamp_min_220 = None
        add_926 = torch.ops.aten.add.Tensor(add_918, mul_1354);  add_918 = mul_1354 = None
        slice_scatter_2383 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1352, 1, 44, 45);  mul_1352 = None
        add_927 = torch.ops.aten.add.Tensor(add_906, slice_scatter_2383);  add_906 = slice_scatter_2383 = None
        slice_scatter_2386 = torch.ops.aten.slice_scatter.default(full_default_17, div_247, 1, 44, 45);  div_247 = None
        add_928 = torch.ops.aten.add.Tensor(add_907, slice_scatter_2386);  add_907 = slice_scatter_2386 = None
        ge_99 = torch.ops.aten.ge.Scalar(exp_87, 1e-06)
        where_99 = torch.ops.aten.where.self(ge_99, add_926, full_default_9);  ge_99 = add_926 = None
        mul_1355 = torch.ops.aten.mul.Tensor(where_99, exp_87);  where_99 = None
        add_929 = torch.ops.aten.add.Tensor(where_96, mul_1355);  where_96 = mul_1355 = None
        slice_10598 = torch.ops.aten.slice.Tensor(slice_scatter_2356, 1, 43, 44)
        clone_180 = torch.ops.aten.clone.default(slice_10598, memory_format = torch.contiguous_format)
        copy_937 = torch.ops.aten.copy.default(slice_10598, full_default);  slice_10598 = None
        slice_scatter_2389 = torch.ops.aten.slice_scatter.default(slice_scatter_2356, copy_937, 1, 43, 44);  slice_scatter_2356 = copy_937 = None
        add_930 = torch.ops.aten.add.Tensor(mul_1353, clone_180);  mul_1353 = clone_180 = None
        slice_10609 = torch.ops.aten.slice.Tensor(slice_scatter_2359, 1, 43, 44)
        clone_181 = torch.ops.aten.clone.default(slice_10609, memory_format = torch.contiguous_format)
        copy_939 = torch.ops.aten.copy.default(slice_10609, full_default);  slice_10609 = None
        slice_scatter_2392 = torch.ops.aten.slice_scatter.default(slice_scatter_2359, copy_939, 1, 43, 44);  slice_scatter_2359 = copy_939 = None
        add_931 = torch.ops.aten.add.Tensor(mul_1349, clone_181);  mul_1349 = clone_181 = None
        slice_10620 = torch.ops.aten.slice.Tensor(slice_scatter_2362, 1, 43, 44)
        clone_182 = torch.ops.aten.clone.default(slice_10620, memory_format = torch.contiguous_format)
        copy_941 = torch.ops.aten.copy.default(slice_10620, full_default);  slice_10620 = None
        slice_scatter_2395 = torch.ops.aten.slice_scatter.default(slice_scatter_2362, copy_941, 1, 43, 44);  slice_scatter_2362 = copy_941 = None
        add_932 = torch.ops.aten.add.Tensor(mul_1351, clone_182);  mul_1351 = clone_182 = None
        slice_10631 = torch.ops.aten.slice.Tensor(slice_scatter_2365, 1, 43, 44)
        clone_183 = torch.ops.aten.clone.default(slice_10631, memory_format = torch.contiguous_format)
        copy_943 = torch.ops.aten.copy.default(slice_10631, full_default);  slice_10631 = None
        slice_scatter_2398 = torch.ops.aten.slice_scatter.default(slice_scatter_2365, copy_943, 1, 43, 44);  slice_scatter_2365 = copy_943 = None
        add_933 = torch.ops.aten.add.Tensor(add_917, clone_183);  add_917 = clone_183 = None
        slice_10642 = torch.ops.aten.slice.Tensor(slice_scatter_2368, 1, 43, 44)
        clone_184 = torch.ops.aten.clone.default(slice_10642, memory_format = torch.contiguous_format)
        copy_945 = torch.ops.aten.copy.default(slice_10642, full_default);  slice_10642 = None
        slice_scatter_2401 = torch.ops.aten.slice_scatter.default(slice_scatter_2368, copy_945, 1, 43, 44);  slice_scatter_2368 = copy_945 = None
        slice_10653 = torch.ops.aten.slice.Tensor(slice_scatter_2371, 1, 43, 44)
        clone_185 = torch.ops.aten.clone.default(slice_10653, memory_format = torch.contiguous_format)
        copy_947 = torch.ops.aten.copy.default(slice_10653, full_default);  slice_10653 = None
        slice_scatter_2404 = torch.ops.aten.slice_scatter.default(slice_scatter_2371, copy_947, 1, 43, 44);  slice_scatter_2371 = copy_947 = None
        slice_10664 = torch.ops.aten.slice.Tensor(slice_scatter_2374, 1, 43, 44)
        clone_186 = torch.ops.aten.clone.default(slice_10664, memory_format = torch.contiguous_format)
        copy_949 = torch.ops.aten.copy.default(slice_10664, full_default);  slice_10664 = None
        slice_scatter_2407 = torch.ops.aten.slice_scatter.default(slice_scatter_2374, copy_949, 1, 43, 44);  slice_scatter_2374 = copy_949 = None
        slice_10675 = torch.ops.aten.slice.Tensor(slice_scatter_2377, 1, 43, 44)
        clone_187 = torch.ops.aten.clone.default(slice_10675, memory_format = torch.contiguous_format)
        copy_951 = torch.ops.aten.copy.default(slice_10675, full_default);  slice_10675 = None
        slice_scatter_2410 = torch.ops.aten.slice_scatter.default(slice_scatter_2377, copy_951, 1, 43, 44);  slice_scatter_2377 = copy_951 = None
        slice_10686 = torch.ops.aten.slice.Tensor(slice_scatter_2380, 1, 43, 44)
        clone_188 = torch.ops.aten.clone.default(slice_10686, memory_format = torch.contiguous_format)
        copy_953 = torch.ops.aten.copy.default(slice_10686, full_default);  slice_10686 = None
        slice_scatter_2413 = torch.ops.aten.slice_scatter.default(slice_scatter_2380, copy_953, 1, 43, 44);  slice_scatter_2380 = copy_953 = None
        add_350 = torch.ops.aten.add.Tensor(add_349, clamp_min_215)
        clamp_min_217 = torch.ops.aten.clamp_min.default(add_350, 1e-06)
        div_87 = torch.ops.aten.div.Tensor(add_349, clamp_min_217)
        sub_175 = torch.ops.aten.sub.Tensor(1.0, div_87)
        mul_615 = torch.ops.aten.mul.Tensor(sub_175, add_349)
        ge_100 = torch.ops.aten.ge.Scalar(mul_615, 1e-06);  mul_615 = None
        where_100 = torch.ops.aten.where.self(ge_100, add_933, full_default_9);  ge_100 = add_933 = None
        mul_1356 = torch.ops.aten.mul.Tensor(where_100, sub_175);  sub_175 = None
        mul_1357 = torch.ops.aten.mul.Tensor(where_100, add_349);  where_100 = add_349 = None
        neg_60 = torch.ops.aten.neg.default(mul_1357);  mul_1357 = None
        add_934 = torch.ops.aten.add.Tensor(clone_188, neg_60);  clone_188 = neg_60 = None
        mul_1358 = torch.ops.aten.mul.Tensor(clone_184, exp_87);  clone_184 = exp_87 = None
        add_935 = torch.ops.aten.add.Tensor(add_929, mul_1358);  add_929 = mul_1358 = None
        where_101 = torch.ops.aten.where.self(logical_and_20, add_935, full_default_9);  logical_and_20 = add_935 = None
        mul_1359 = torch.ops.aten.mul.Tensor(where_101, 0.02)
        slice_5786 = torch.ops.aten.slice.Tensor(primals_4, 1, 43, 44)
        mul_612 = torch.ops.aten.mul.Tensor(add_344, slice_5786);  add_344 = None
        mul_1360 = torch.ops.aten.mul.Tensor(mul_1359, mul_612);  mul_612 = None
        sub_172 = torch.ops.aten.sub.Tensor(div_86, 1.0)
        mul_1361 = torch.ops.aten.mul.Tensor(mul_1359, sub_172);  mul_1359 = None
        mul_1362 = torch.ops.aten.mul.Tensor(mul_1361, slice_5786);  mul_1361 = slice_5786 = None
        add_936 = torch.ops.aten.add.Tensor(add_930, mul_1362);  add_930 = mul_1362 = None
        div_249 = torch.ops.aten.div.Tensor(div_87, clamp_min_217);  div_87 = None
        neg_61 = torch.ops.aten.neg.default(add_934)
        mul_1363 = torch.ops.aten.mul.Tensor(neg_61, div_249);  neg_61 = div_249 = None
        div_250 = torch.ops.aten.div.Tensor(add_934, clamp_min_217);  add_934 = clamp_min_217 = None
        add_937 = torch.ops.aten.add.Tensor(mul_1356, div_250);  mul_1356 = div_250 = None
        ge_102 = torch.ops.aten.ge.Scalar(add_350, 1e-06);  add_350 = None
        where_102 = torch.ops.aten.where.self(ge_102, mul_1363, full_default_9);  ge_102 = mul_1363 = None
        add_938 = torch.ops.aten.add.Tensor(add_937, where_102);  add_937 = None
        add_939 = torch.ops.aten.add.Tensor(clone_185, where_102);  clone_185 = where_102 = None
        mul_1364 = torch.ops.aten.mul.Tensor(add_938, 0.25)
        add_940 = torch.ops.aten.add.Tensor(clone_186, mul_1364);  clone_186 = mul_1364 = None
        sub_276 = torch.ops.aten.sub.Tensor(1, sigmoid_43)
        mul_1365 = torch.ops.aten.mul.Tensor(sigmoid_43, sub_276);  sigmoid_43 = sub_276 = None
        mul_1366 = torch.ops.aten.mul.Tensor(add_940, mul_1365);  add_940 = mul_1365 = None
        mul_1367 = torch.ops.aten.mul.Tensor(mul_1366, 2.0)
        add_941 = torch.ops.aten.add.Tensor(add_931, mul_1367);  add_931 = mul_1367 = None
        mul_1368 = torch.ops.aten.mul.Tensor(mul_1366, 4.0);  mul_1366 = None
        add_942 = torch.ops.aten.add.Tensor(add_932, mul_1368);  add_932 = mul_1368 = None
        where_103 = torch.ops.aten.where.self(ge_103, add_941, full_default_9);  ge_103 = add_941 = None
        mul_1369 = torch.ops.aten.mul.Tensor(where_103, 0.05)
        mul_1370 = torch.ops.aten.mul.Tensor(mul_1369, sub_172);  mul_1369 = sub_172 = None
        add_943 = torch.ops.aten.add.Tensor(mul_1360, mul_1370);  mul_1360 = None
        add_944 = torch.ops.aten.add.Tensor(add_943, mul_1370);  add_943 = mul_1370 = None
        mul_1372 = torch.ops.aten.mul.Tensor(where_103, 0.95);  where_103 = None
        add_945 = torch.ops.aten.add.Tensor(clone_187, add_944);  clone_187 = add_944 = None
        mul_1373 = torch.ops.aten.mul.Tensor(add_942, 0.05)
        add_946 = torch.ops.aten.add.Tensor(add_945, mul_1373);  add_945 = mul_1373 = None
        mul_1374 = torch.ops.aten.mul.Tensor(add_942, 0.95);  add_942 = None
        convert_element_type_20 = torch.ops.prims.convert_element_type.default(add_936, torch.bfloat16)
        mul_1375 = torch.ops.aten.mul.Tensor(convert_element_type_20, 0.05);  convert_element_type_20 = None
        mul_1376 = torch.ops.aten.mul.Tensor(add_936, 0.95);  add_936 = None
        div_252 = torch.ops.aten.div.Tensor(div_86, clamp_min_215);  div_86 = None
        neg_62 = torch.ops.aten.neg.default(add_946)
        mul_1377 = torch.ops.aten.mul.Tensor(neg_62, div_252);  neg_62 = div_252 = None
        div_253 = torch.ops.aten.div.Tensor(add_946, clamp_min_215);  add_946 = clamp_min_215 = None
        add_947 = torch.ops.aten.add.Tensor(add_939, mul_1377);  add_939 = mul_1377 = None
        slice_scatter_2416 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1375, 1, 43, 44);  mul_1375 = None
        add_948 = torch.ops.aten.add.Tensor(add_927, slice_scatter_2416);  add_927 = slice_scatter_2416 = None
        slice_scatter_2419 = torch.ops.aten.slice_scatter.default(full_default_17, div_253, 1, 43, 44);  div_253 = None
        add_949 = torch.ops.aten.add.Tensor(add_928, slice_scatter_2419);  add_928 = slice_scatter_2419 = None
        ge_104 = torch.ops.aten.ge.Scalar(exp_85, 1e-06)
        where_104 = torch.ops.aten.where.self(ge_104, add_947, full_default_9);  ge_104 = add_947 = None
        mul_1378 = torch.ops.aten.mul.Tensor(where_104, exp_85);  where_104 = None
        add_950 = torch.ops.aten.add.Tensor(where_101, mul_1378);  where_101 = mul_1378 = None
        slice_10697 = torch.ops.aten.slice.Tensor(slice_scatter_2389, 1, 42, 43)
        clone_189 = torch.ops.aten.clone.default(slice_10697, memory_format = torch.contiguous_format)
        copy_955 = torch.ops.aten.copy.default(slice_10697, full_default);  slice_10697 = None
        slice_scatter_2422 = torch.ops.aten.slice_scatter.default(slice_scatter_2389, copy_955, 1, 42, 43);  slice_scatter_2389 = copy_955 = None
        add_951 = torch.ops.aten.add.Tensor(mul_1376, clone_189);  mul_1376 = clone_189 = None
        slice_10708 = torch.ops.aten.slice.Tensor(slice_scatter_2392, 1, 42, 43)
        clone_190 = torch.ops.aten.clone.default(slice_10708, memory_format = torch.contiguous_format)
        copy_957 = torch.ops.aten.copy.default(slice_10708, full_default);  slice_10708 = None
        slice_scatter_2425 = torch.ops.aten.slice_scatter.default(slice_scatter_2392, copy_957, 1, 42, 43);  slice_scatter_2392 = copy_957 = None
        add_952 = torch.ops.aten.add.Tensor(mul_1372, clone_190);  mul_1372 = clone_190 = None
        slice_10719 = torch.ops.aten.slice.Tensor(slice_scatter_2395, 1, 42, 43)
        clone_191 = torch.ops.aten.clone.default(slice_10719, memory_format = torch.contiguous_format)
        copy_959 = torch.ops.aten.copy.default(slice_10719, full_default);  slice_10719 = None
        slice_scatter_2428 = torch.ops.aten.slice_scatter.default(slice_scatter_2395, copy_959, 1, 42, 43);  slice_scatter_2395 = copy_959 = None
        add_953 = torch.ops.aten.add.Tensor(mul_1374, clone_191);  mul_1374 = clone_191 = None
        slice_10730 = torch.ops.aten.slice.Tensor(slice_scatter_2398, 1, 42, 43)
        clone_192 = torch.ops.aten.clone.default(slice_10730, memory_format = torch.contiguous_format)
        copy_961 = torch.ops.aten.copy.default(slice_10730, full_default);  slice_10730 = None
        slice_scatter_2431 = torch.ops.aten.slice_scatter.default(slice_scatter_2398, copy_961, 1, 42, 43);  slice_scatter_2398 = copy_961 = None
        add_954 = torch.ops.aten.add.Tensor(add_938, clone_192);  add_938 = clone_192 = None
        slice_10741 = torch.ops.aten.slice.Tensor(slice_scatter_2401, 1, 42, 43)
        clone_193 = torch.ops.aten.clone.default(slice_10741, memory_format = torch.contiguous_format)
        copy_963 = torch.ops.aten.copy.default(slice_10741, full_default);  slice_10741 = None
        slice_scatter_2434 = torch.ops.aten.slice_scatter.default(slice_scatter_2401, copy_963, 1, 42, 43);  slice_scatter_2401 = copy_963 = None
        slice_10752 = torch.ops.aten.slice.Tensor(slice_scatter_2404, 1, 42, 43)
        clone_194 = torch.ops.aten.clone.default(slice_10752, memory_format = torch.contiguous_format)
        copy_965 = torch.ops.aten.copy.default(slice_10752, full_default);  slice_10752 = None
        slice_scatter_2437 = torch.ops.aten.slice_scatter.default(slice_scatter_2404, copy_965, 1, 42, 43);  slice_scatter_2404 = copy_965 = None
        slice_10763 = torch.ops.aten.slice.Tensor(slice_scatter_2407, 1, 42, 43)
        clone_195 = torch.ops.aten.clone.default(slice_10763, memory_format = torch.contiguous_format)
        copy_967 = torch.ops.aten.copy.default(slice_10763, full_default);  slice_10763 = None
        slice_scatter_2440 = torch.ops.aten.slice_scatter.default(slice_scatter_2407, copy_967, 1, 42, 43);  slice_scatter_2407 = copy_967 = None
        slice_10774 = torch.ops.aten.slice.Tensor(slice_scatter_2410, 1, 42, 43)
        clone_196 = torch.ops.aten.clone.default(slice_10774, memory_format = torch.contiguous_format)
        copy_969 = torch.ops.aten.copy.default(slice_10774, full_default);  slice_10774 = None
        slice_scatter_2443 = torch.ops.aten.slice_scatter.default(slice_scatter_2410, copy_969, 1, 42, 43);  slice_scatter_2410 = copy_969 = None
        slice_10785 = torch.ops.aten.slice.Tensor(slice_scatter_2413, 1, 42, 43)
        clone_197 = torch.ops.aten.clone.default(slice_10785, memory_format = torch.contiguous_format)
        copy_971 = torch.ops.aten.copy.default(slice_10785, full_default);  slice_10785 = None
        slice_scatter_2446 = torch.ops.aten.slice_scatter.default(slice_scatter_2413, copy_971, 1, 42, 43);  slice_scatter_2413 = copy_971 = None
        add_342 = torch.ops.aten.add.Tensor(add_341, clamp_min_210)
        clamp_min_212 = torch.ops.aten.clamp_min.default(add_342, 1e-06)
        div_85 = torch.ops.aten.div.Tensor(add_341, clamp_min_212)
        sub_171 = torch.ops.aten.sub.Tensor(1.0, div_85)
        mul_601 = torch.ops.aten.mul.Tensor(sub_171, add_341)
        ge_105 = torch.ops.aten.ge.Scalar(mul_601, 1e-06);  mul_601 = None
        where_105 = torch.ops.aten.where.self(ge_105, add_954, full_default_9);  ge_105 = add_954 = None
        mul_1379 = torch.ops.aten.mul.Tensor(where_105, sub_171);  sub_171 = None
        mul_1380 = torch.ops.aten.mul.Tensor(where_105, add_341);  where_105 = add_341 = None
        neg_63 = torch.ops.aten.neg.default(mul_1380);  mul_1380 = None
        add_955 = torch.ops.aten.add.Tensor(clone_197, neg_63);  clone_197 = neg_63 = None
        mul_1381 = torch.ops.aten.mul.Tensor(clone_193, exp_85);  clone_193 = exp_85 = None
        add_956 = torch.ops.aten.add.Tensor(add_950, mul_1381);  add_950 = mul_1381 = None
        where_106 = torch.ops.aten.where.self(logical_and_21, add_956, full_default_9);  logical_and_21 = add_956 = None
        mul_1382 = torch.ops.aten.mul.Tensor(where_106, 0.02)
        slice_5651 = torch.ops.aten.slice.Tensor(primals_4, 1, 42, 43)
        mul_598 = torch.ops.aten.mul.Tensor(add_336, slice_5651);  add_336 = None
        mul_1383 = torch.ops.aten.mul.Tensor(mul_1382, mul_598);  mul_598 = None
        sub_168 = torch.ops.aten.sub.Tensor(div_84, 1.0)
        mul_1384 = torch.ops.aten.mul.Tensor(mul_1382, sub_168);  mul_1382 = None
        mul_1385 = torch.ops.aten.mul.Tensor(mul_1384, slice_5651);  mul_1384 = slice_5651 = None
        add_957 = torch.ops.aten.add.Tensor(add_951, mul_1385);  add_951 = mul_1385 = None
        div_255 = torch.ops.aten.div.Tensor(div_85, clamp_min_212);  div_85 = None
        neg_64 = torch.ops.aten.neg.default(add_955)
        mul_1386 = torch.ops.aten.mul.Tensor(neg_64, div_255);  neg_64 = div_255 = None
        div_256 = torch.ops.aten.div.Tensor(add_955, clamp_min_212);  add_955 = clamp_min_212 = None
        add_958 = torch.ops.aten.add.Tensor(mul_1379, div_256);  mul_1379 = div_256 = None
        ge_107 = torch.ops.aten.ge.Scalar(add_342, 1e-06);  add_342 = None
        where_107 = torch.ops.aten.where.self(ge_107, mul_1386, full_default_9);  ge_107 = mul_1386 = None
        add_959 = torch.ops.aten.add.Tensor(add_958, where_107);  add_958 = None
        add_960 = torch.ops.aten.add.Tensor(clone_194, where_107);  clone_194 = where_107 = None
        mul_1387 = torch.ops.aten.mul.Tensor(add_959, 0.25)
        add_961 = torch.ops.aten.add.Tensor(clone_195, mul_1387);  clone_195 = mul_1387 = None
        sub_277 = torch.ops.aten.sub.Tensor(1, sigmoid_42)
        mul_1388 = torch.ops.aten.mul.Tensor(sigmoid_42, sub_277);  sigmoid_42 = sub_277 = None
        mul_1389 = torch.ops.aten.mul.Tensor(add_961, mul_1388);  add_961 = mul_1388 = None
        mul_1390 = torch.ops.aten.mul.Tensor(mul_1389, 2.0)
        add_962 = torch.ops.aten.add.Tensor(add_952, mul_1390);  add_952 = mul_1390 = None
        mul_1391 = torch.ops.aten.mul.Tensor(mul_1389, 4.0);  mul_1389 = None
        add_963 = torch.ops.aten.add.Tensor(add_953, mul_1391);  add_953 = mul_1391 = None
        where_108 = torch.ops.aten.where.self(ge_108, add_962, full_default_9);  ge_108 = add_962 = None
        mul_1392 = torch.ops.aten.mul.Tensor(where_108, 0.05)
        mul_1393 = torch.ops.aten.mul.Tensor(mul_1392, sub_168);  mul_1392 = sub_168 = None
        add_964 = torch.ops.aten.add.Tensor(mul_1383, mul_1393);  mul_1383 = None
        add_965 = torch.ops.aten.add.Tensor(add_964, mul_1393);  add_964 = mul_1393 = None
        mul_1395 = torch.ops.aten.mul.Tensor(where_108, 0.95);  where_108 = None
        add_966 = torch.ops.aten.add.Tensor(clone_196, add_965);  clone_196 = add_965 = None
        mul_1396 = torch.ops.aten.mul.Tensor(add_963, 0.05)
        add_967 = torch.ops.aten.add.Tensor(add_966, mul_1396);  add_966 = mul_1396 = None
        mul_1397 = torch.ops.aten.mul.Tensor(add_963, 0.95);  add_963 = None
        convert_element_type_21 = torch.ops.prims.convert_element_type.default(add_957, torch.bfloat16)
        mul_1398 = torch.ops.aten.mul.Tensor(convert_element_type_21, 0.05);  convert_element_type_21 = None
        mul_1399 = torch.ops.aten.mul.Tensor(add_957, 0.95);  add_957 = None
        div_258 = torch.ops.aten.div.Tensor(div_84, clamp_min_210);  div_84 = None
        neg_65 = torch.ops.aten.neg.default(add_967)
        mul_1400 = torch.ops.aten.mul.Tensor(neg_65, div_258);  neg_65 = div_258 = None
        div_259 = torch.ops.aten.div.Tensor(add_967, clamp_min_210);  add_967 = clamp_min_210 = None
        add_968 = torch.ops.aten.add.Tensor(add_960, mul_1400);  add_960 = mul_1400 = None
        slice_scatter_2449 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1398, 1, 42, 43);  mul_1398 = None
        add_969 = torch.ops.aten.add.Tensor(add_948, slice_scatter_2449);  add_948 = slice_scatter_2449 = None
        slice_scatter_2452 = torch.ops.aten.slice_scatter.default(full_default_17, div_259, 1, 42, 43);  div_259 = None
        add_970 = torch.ops.aten.add.Tensor(add_949, slice_scatter_2452);  add_949 = slice_scatter_2452 = None
        ge_109 = torch.ops.aten.ge.Scalar(exp_83, 1e-06)
        where_109 = torch.ops.aten.where.self(ge_109, add_968, full_default_9);  ge_109 = add_968 = None
        mul_1401 = torch.ops.aten.mul.Tensor(where_109, exp_83);  where_109 = None
        add_971 = torch.ops.aten.add.Tensor(where_106, mul_1401);  where_106 = mul_1401 = None
        slice_10796 = torch.ops.aten.slice.Tensor(slice_scatter_2422, 1, 41, 42)
        clone_198 = torch.ops.aten.clone.default(slice_10796, memory_format = torch.contiguous_format)
        copy_973 = torch.ops.aten.copy.default(slice_10796, full_default);  slice_10796 = None
        slice_scatter_2455 = torch.ops.aten.slice_scatter.default(slice_scatter_2422, copy_973, 1, 41, 42);  slice_scatter_2422 = copy_973 = None
        add_972 = torch.ops.aten.add.Tensor(mul_1399, clone_198);  mul_1399 = clone_198 = None
        slice_10807 = torch.ops.aten.slice.Tensor(slice_scatter_2425, 1, 41, 42)
        clone_199 = torch.ops.aten.clone.default(slice_10807, memory_format = torch.contiguous_format)
        copy_975 = torch.ops.aten.copy.default(slice_10807, full_default);  slice_10807 = None
        slice_scatter_2458 = torch.ops.aten.slice_scatter.default(slice_scatter_2425, copy_975, 1, 41, 42);  slice_scatter_2425 = copy_975 = None
        add_973 = torch.ops.aten.add.Tensor(mul_1395, clone_199);  mul_1395 = clone_199 = None
        slice_10818 = torch.ops.aten.slice.Tensor(slice_scatter_2428, 1, 41, 42)
        clone_200 = torch.ops.aten.clone.default(slice_10818, memory_format = torch.contiguous_format)
        copy_977 = torch.ops.aten.copy.default(slice_10818, full_default);  slice_10818 = None
        slice_scatter_2461 = torch.ops.aten.slice_scatter.default(slice_scatter_2428, copy_977, 1, 41, 42);  slice_scatter_2428 = copy_977 = None
        add_974 = torch.ops.aten.add.Tensor(mul_1397, clone_200);  mul_1397 = clone_200 = None
        slice_10829 = torch.ops.aten.slice.Tensor(slice_scatter_2431, 1, 41, 42)
        clone_201 = torch.ops.aten.clone.default(slice_10829, memory_format = torch.contiguous_format)
        copy_979 = torch.ops.aten.copy.default(slice_10829, full_default);  slice_10829 = None
        slice_scatter_2464 = torch.ops.aten.slice_scatter.default(slice_scatter_2431, copy_979, 1, 41, 42);  slice_scatter_2431 = copy_979 = None
        add_975 = torch.ops.aten.add.Tensor(add_959, clone_201);  add_959 = clone_201 = None
        slice_10840 = torch.ops.aten.slice.Tensor(slice_scatter_2434, 1, 41, 42)
        clone_202 = torch.ops.aten.clone.default(slice_10840, memory_format = torch.contiguous_format)
        copy_981 = torch.ops.aten.copy.default(slice_10840, full_default);  slice_10840 = None
        slice_scatter_2467 = torch.ops.aten.slice_scatter.default(slice_scatter_2434, copy_981, 1, 41, 42);  slice_scatter_2434 = copy_981 = None
        slice_10851 = torch.ops.aten.slice.Tensor(slice_scatter_2437, 1, 41, 42)
        clone_203 = torch.ops.aten.clone.default(slice_10851, memory_format = torch.contiguous_format)
        copy_983 = torch.ops.aten.copy.default(slice_10851, full_default);  slice_10851 = None
        slice_scatter_2470 = torch.ops.aten.slice_scatter.default(slice_scatter_2437, copy_983, 1, 41, 42);  slice_scatter_2437 = copy_983 = None
        slice_10862 = torch.ops.aten.slice.Tensor(slice_scatter_2440, 1, 41, 42)
        clone_204 = torch.ops.aten.clone.default(slice_10862, memory_format = torch.contiguous_format)
        copy_985 = torch.ops.aten.copy.default(slice_10862, full_default);  slice_10862 = None
        slice_scatter_2473 = torch.ops.aten.slice_scatter.default(slice_scatter_2440, copy_985, 1, 41, 42);  slice_scatter_2440 = copy_985 = None
        slice_10873 = torch.ops.aten.slice.Tensor(slice_scatter_2443, 1, 41, 42)
        clone_205 = torch.ops.aten.clone.default(slice_10873, memory_format = torch.contiguous_format)
        copy_987 = torch.ops.aten.copy.default(slice_10873, full_default);  slice_10873 = None
        slice_scatter_2476 = torch.ops.aten.slice_scatter.default(slice_scatter_2443, copy_987, 1, 41, 42);  slice_scatter_2443 = copy_987 = None
        slice_10884 = torch.ops.aten.slice.Tensor(slice_scatter_2446, 1, 41, 42)
        clone_206 = torch.ops.aten.clone.default(slice_10884, memory_format = torch.contiguous_format)
        copy_989 = torch.ops.aten.copy.default(slice_10884, full_default);  slice_10884 = None
        slice_scatter_2479 = torch.ops.aten.slice_scatter.default(slice_scatter_2446, copy_989, 1, 41, 42);  slice_scatter_2446 = copy_989 = None
        add_334 = torch.ops.aten.add.Tensor(add_333, clamp_min_205)
        clamp_min_207 = torch.ops.aten.clamp_min.default(add_334, 1e-06)
        div_83 = torch.ops.aten.div.Tensor(add_333, clamp_min_207)
        sub_167 = torch.ops.aten.sub.Tensor(1.0, div_83)
        mul_587 = torch.ops.aten.mul.Tensor(sub_167, add_333)
        ge_110 = torch.ops.aten.ge.Scalar(mul_587, 1e-06);  mul_587 = None
        where_110 = torch.ops.aten.where.self(ge_110, add_975, full_default_9);  ge_110 = add_975 = None
        mul_1402 = torch.ops.aten.mul.Tensor(where_110, sub_167);  sub_167 = None
        mul_1403 = torch.ops.aten.mul.Tensor(where_110, add_333);  where_110 = add_333 = None
        neg_66 = torch.ops.aten.neg.default(mul_1403);  mul_1403 = None
        add_976 = torch.ops.aten.add.Tensor(clone_206, neg_66);  clone_206 = neg_66 = None
        mul_1404 = torch.ops.aten.mul.Tensor(clone_202, exp_83);  clone_202 = exp_83 = None
        add_977 = torch.ops.aten.add.Tensor(add_971, mul_1404);  add_971 = mul_1404 = None
        where_111 = torch.ops.aten.where.self(logical_and_22, add_977, full_default_9);  logical_and_22 = add_977 = None
        mul_1405 = torch.ops.aten.mul.Tensor(where_111, 0.02)
        slice_5516 = torch.ops.aten.slice.Tensor(primals_4, 1, 41, 42)
        mul_584 = torch.ops.aten.mul.Tensor(add_328, slice_5516);  add_328 = None
        mul_1406 = torch.ops.aten.mul.Tensor(mul_1405, mul_584);  mul_584 = None
        sub_164 = torch.ops.aten.sub.Tensor(div_82, 1.0)
        mul_1407 = torch.ops.aten.mul.Tensor(mul_1405, sub_164);  mul_1405 = None
        mul_1408 = torch.ops.aten.mul.Tensor(mul_1407, slice_5516);  mul_1407 = slice_5516 = None
        add_978 = torch.ops.aten.add.Tensor(add_972, mul_1408);  add_972 = mul_1408 = None
        div_261 = torch.ops.aten.div.Tensor(div_83, clamp_min_207);  div_83 = None
        neg_67 = torch.ops.aten.neg.default(add_976)
        mul_1409 = torch.ops.aten.mul.Tensor(neg_67, div_261);  neg_67 = div_261 = None
        div_262 = torch.ops.aten.div.Tensor(add_976, clamp_min_207);  add_976 = clamp_min_207 = None
        add_979 = torch.ops.aten.add.Tensor(mul_1402, div_262);  mul_1402 = div_262 = None
        ge_112 = torch.ops.aten.ge.Scalar(add_334, 1e-06);  add_334 = None
        where_112 = torch.ops.aten.where.self(ge_112, mul_1409, full_default_9);  ge_112 = mul_1409 = None
        add_980 = torch.ops.aten.add.Tensor(add_979, where_112);  add_979 = None
        add_981 = torch.ops.aten.add.Tensor(clone_203, where_112);  clone_203 = where_112 = None
        mul_1410 = torch.ops.aten.mul.Tensor(add_980, 0.25)
        add_982 = torch.ops.aten.add.Tensor(clone_204, mul_1410);  clone_204 = mul_1410 = None
        sub_278 = torch.ops.aten.sub.Tensor(1, sigmoid_41)
        mul_1411 = torch.ops.aten.mul.Tensor(sigmoid_41, sub_278);  sigmoid_41 = sub_278 = None
        mul_1412 = torch.ops.aten.mul.Tensor(add_982, mul_1411);  add_982 = mul_1411 = None
        mul_1413 = torch.ops.aten.mul.Tensor(mul_1412, 2.0)
        add_983 = torch.ops.aten.add.Tensor(add_973, mul_1413);  add_973 = mul_1413 = None
        mul_1414 = torch.ops.aten.mul.Tensor(mul_1412, 4.0);  mul_1412 = None
        add_984 = torch.ops.aten.add.Tensor(add_974, mul_1414);  add_974 = mul_1414 = None
        where_113 = torch.ops.aten.where.self(ge_113, add_983, full_default_9);  ge_113 = add_983 = None
        mul_1415 = torch.ops.aten.mul.Tensor(where_113, 0.05)
        mul_1416 = torch.ops.aten.mul.Tensor(mul_1415, sub_164);  mul_1415 = sub_164 = None
        add_985 = torch.ops.aten.add.Tensor(mul_1406, mul_1416);  mul_1406 = None
        add_986 = torch.ops.aten.add.Tensor(add_985, mul_1416);  add_985 = mul_1416 = None
        mul_1418 = torch.ops.aten.mul.Tensor(where_113, 0.95);  where_113 = None
        add_987 = torch.ops.aten.add.Tensor(clone_205, add_986);  clone_205 = add_986 = None
        mul_1419 = torch.ops.aten.mul.Tensor(add_984, 0.05)
        add_988 = torch.ops.aten.add.Tensor(add_987, mul_1419);  add_987 = mul_1419 = None
        mul_1420 = torch.ops.aten.mul.Tensor(add_984, 0.95);  add_984 = None
        convert_element_type_22 = torch.ops.prims.convert_element_type.default(add_978, torch.bfloat16)
        mul_1421 = torch.ops.aten.mul.Tensor(convert_element_type_22, 0.05);  convert_element_type_22 = None
        mul_1422 = torch.ops.aten.mul.Tensor(add_978, 0.95);  add_978 = None
        div_264 = torch.ops.aten.div.Tensor(div_82, clamp_min_205);  div_82 = None
        neg_68 = torch.ops.aten.neg.default(add_988)
        mul_1423 = torch.ops.aten.mul.Tensor(neg_68, div_264);  neg_68 = div_264 = None
        div_265 = torch.ops.aten.div.Tensor(add_988, clamp_min_205);  add_988 = clamp_min_205 = None
        add_989 = torch.ops.aten.add.Tensor(add_981, mul_1423);  add_981 = mul_1423 = None
        slice_scatter_2482 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1421, 1, 41, 42);  mul_1421 = None
        add_990 = torch.ops.aten.add.Tensor(add_969, slice_scatter_2482);  add_969 = slice_scatter_2482 = None
        slice_scatter_2485 = torch.ops.aten.slice_scatter.default(full_default_17, div_265, 1, 41, 42);  div_265 = None
        add_991 = torch.ops.aten.add.Tensor(add_970, slice_scatter_2485);  add_970 = slice_scatter_2485 = None
        ge_114 = torch.ops.aten.ge.Scalar(exp_81, 1e-06)
        where_114 = torch.ops.aten.where.self(ge_114, add_989, full_default_9);  ge_114 = add_989 = None
        mul_1424 = torch.ops.aten.mul.Tensor(where_114, exp_81);  where_114 = None
        add_992 = torch.ops.aten.add.Tensor(where_111, mul_1424);  where_111 = mul_1424 = None
        slice_10895 = torch.ops.aten.slice.Tensor(slice_scatter_2455, 1, 40, 41)
        clone_207 = torch.ops.aten.clone.default(slice_10895, memory_format = torch.contiguous_format)
        copy_991 = torch.ops.aten.copy.default(slice_10895, full_default);  slice_10895 = None
        slice_scatter_2488 = torch.ops.aten.slice_scatter.default(slice_scatter_2455, copy_991, 1, 40, 41);  slice_scatter_2455 = copy_991 = None
        add_993 = torch.ops.aten.add.Tensor(mul_1422, clone_207);  mul_1422 = clone_207 = None
        slice_10906 = torch.ops.aten.slice.Tensor(slice_scatter_2458, 1, 40, 41)
        clone_208 = torch.ops.aten.clone.default(slice_10906, memory_format = torch.contiguous_format)
        copy_993 = torch.ops.aten.copy.default(slice_10906, full_default);  slice_10906 = None
        slice_scatter_2491 = torch.ops.aten.slice_scatter.default(slice_scatter_2458, copy_993, 1, 40, 41);  slice_scatter_2458 = copy_993 = None
        add_994 = torch.ops.aten.add.Tensor(mul_1418, clone_208);  mul_1418 = clone_208 = None
        slice_10917 = torch.ops.aten.slice.Tensor(slice_scatter_2461, 1, 40, 41)
        clone_209 = torch.ops.aten.clone.default(slice_10917, memory_format = torch.contiguous_format)
        copy_995 = torch.ops.aten.copy.default(slice_10917, full_default);  slice_10917 = None
        slice_scatter_2494 = torch.ops.aten.slice_scatter.default(slice_scatter_2461, copy_995, 1, 40, 41);  slice_scatter_2461 = copy_995 = None
        add_995 = torch.ops.aten.add.Tensor(mul_1420, clone_209);  mul_1420 = clone_209 = None
        slice_10928 = torch.ops.aten.slice.Tensor(slice_scatter_2464, 1, 40, 41)
        clone_210 = torch.ops.aten.clone.default(slice_10928, memory_format = torch.contiguous_format)
        copy_997 = torch.ops.aten.copy.default(slice_10928, full_default);  slice_10928 = None
        slice_scatter_2497 = torch.ops.aten.slice_scatter.default(slice_scatter_2464, copy_997, 1, 40, 41);  slice_scatter_2464 = copy_997 = None
        add_996 = torch.ops.aten.add.Tensor(add_980, clone_210);  add_980 = clone_210 = None
        slice_10939 = torch.ops.aten.slice.Tensor(slice_scatter_2467, 1, 40, 41)
        clone_211 = torch.ops.aten.clone.default(slice_10939, memory_format = torch.contiguous_format)
        copy_999 = torch.ops.aten.copy.default(slice_10939, full_default);  slice_10939 = None
        slice_scatter_2500 = torch.ops.aten.slice_scatter.default(slice_scatter_2467, copy_999, 1, 40, 41);  slice_scatter_2467 = copy_999 = None
        slice_10950 = torch.ops.aten.slice.Tensor(slice_scatter_2470, 1, 40, 41)
        clone_212 = torch.ops.aten.clone.default(slice_10950, memory_format = torch.contiguous_format)
        copy_1001 = torch.ops.aten.copy.default(slice_10950, full_default);  slice_10950 = None
        slice_scatter_2503 = torch.ops.aten.slice_scatter.default(slice_scatter_2470, copy_1001, 1, 40, 41);  slice_scatter_2470 = copy_1001 = None
        slice_10961 = torch.ops.aten.slice.Tensor(slice_scatter_2473, 1, 40, 41)
        clone_213 = torch.ops.aten.clone.default(slice_10961, memory_format = torch.contiguous_format)
        copy_1003 = torch.ops.aten.copy.default(slice_10961, full_default);  slice_10961 = None
        slice_scatter_2506 = torch.ops.aten.slice_scatter.default(slice_scatter_2473, copy_1003, 1, 40, 41);  slice_scatter_2473 = copy_1003 = None
        slice_10972 = torch.ops.aten.slice.Tensor(slice_scatter_2476, 1, 40, 41)
        clone_214 = torch.ops.aten.clone.default(slice_10972, memory_format = torch.contiguous_format)
        copy_1005 = torch.ops.aten.copy.default(slice_10972, full_default);  slice_10972 = None
        slice_scatter_2509 = torch.ops.aten.slice_scatter.default(slice_scatter_2476, copy_1005, 1, 40, 41);  slice_scatter_2476 = copy_1005 = None
        slice_10983 = torch.ops.aten.slice.Tensor(slice_scatter_2479, 1, 40, 41)
        clone_215 = torch.ops.aten.clone.default(slice_10983, memory_format = torch.contiguous_format)
        copy_1007 = torch.ops.aten.copy.default(slice_10983, full_default);  slice_10983 = None
        slice_scatter_2512 = torch.ops.aten.slice_scatter.default(slice_scatter_2479, copy_1007, 1, 40, 41);  slice_scatter_2479 = copy_1007 = None
        add_326 = torch.ops.aten.add.Tensor(add_325, clamp_min_200)
        clamp_min_202 = torch.ops.aten.clamp_min.default(add_326, 1e-06)
        div_81 = torch.ops.aten.div.Tensor(add_325, clamp_min_202)
        sub_163 = torch.ops.aten.sub.Tensor(1.0, div_81)
        mul_573 = torch.ops.aten.mul.Tensor(sub_163, add_325)
        ge_115 = torch.ops.aten.ge.Scalar(mul_573, 1e-06);  mul_573 = None
        where_115 = torch.ops.aten.where.self(ge_115, add_996, full_default_9);  ge_115 = add_996 = None
        mul_1425 = torch.ops.aten.mul.Tensor(where_115, sub_163);  sub_163 = None
        mul_1426 = torch.ops.aten.mul.Tensor(where_115, add_325);  where_115 = add_325 = None
        neg_69 = torch.ops.aten.neg.default(mul_1426);  mul_1426 = None
        add_997 = torch.ops.aten.add.Tensor(clone_215, neg_69);  clone_215 = neg_69 = None
        mul_1427 = torch.ops.aten.mul.Tensor(clone_211, exp_81);  clone_211 = exp_81 = None
        add_998 = torch.ops.aten.add.Tensor(add_992, mul_1427);  add_992 = mul_1427 = None
        where_116 = torch.ops.aten.where.self(logical_and_23, add_998, full_default_9);  logical_and_23 = add_998 = None
        mul_1428 = torch.ops.aten.mul.Tensor(where_116, 0.02)
        slice_5381 = torch.ops.aten.slice.Tensor(primals_4, 1, 40, 41)
        mul_570 = torch.ops.aten.mul.Tensor(add_320, slice_5381);  add_320 = None
        mul_1429 = torch.ops.aten.mul.Tensor(mul_1428, mul_570);  mul_570 = None
        sub_160 = torch.ops.aten.sub.Tensor(div_80, 1.0)
        mul_1430 = torch.ops.aten.mul.Tensor(mul_1428, sub_160);  mul_1428 = None
        mul_1431 = torch.ops.aten.mul.Tensor(mul_1430, slice_5381);  mul_1430 = slice_5381 = None
        add_999 = torch.ops.aten.add.Tensor(add_993, mul_1431);  add_993 = mul_1431 = None
        div_267 = torch.ops.aten.div.Tensor(div_81, clamp_min_202);  div_81 = None
        neg_70 = torch.ops.aten.neg.default(add_997)
        mul_1432 = torch.ops.aten.mul.Tensor(neg_70, div_267);  neg_70 = div_267 = None
        div_268 = torch.ops.aten.div.Tensor(add_997, clamp_min_202);  add_997 = clamp_min_202 = None
        add_1000 = torch.ops.aten.add.Tensor(mul_1425, div_268);  mul_1425 = div_268 = None
        ge_117 = torch.ops.aten.ge.Scalar(add_326, 1e-06);  add_326 = None
        where_117 = torch.ops.aten.where.self(ge_117, mul_1432, full_default_9);  ge_117 = mul_1432 = None
        add_1001 = torch.ops.aten.add.Tensor(add_1000, where_117);  add_1000 = None
        add_1002 = torch.ops.aten.add.Tensor(clone_212, where_117);  clone_212 = where_117 = None
        mul_1433 = torch.ops.aten.mul.Tensor(add_1001, 0.25)
        add_1003 = torch.ops.aten.add.Tensor(clone_213, mul_1433);  clone_213 = mul_1433 = None
        sub_279 = torch.ops.aten.sub.Tensor(1, sigmoid_40)
        mul_1434 = torch.ops.aten.mul.Tensor(sigmoid_40, sub_279);  sigmoid_40 = sub_279 = None
        mul_1435 = torch.ops.aten.mul.Tensor(add_1003, mul_1434);  add_1003 = mul_1434 = None
        mul_1436 = torch.ops.aten.mul.Tensor(mul_1435, 2.0)
        add_1004 = torch.ops.aten.add.Tensor(add_994, mul_1436);  add_994 = mul_1436 = None
        mul_1437 = torch.ops.aten.mul.Tensor(mul_1435, 4.0);  mul_1435 = None
        add_1005 = torch.ops.aten.add.Tensor(add_995, mul_1437);  add_995 = mul_1437 = None
        where_118 = torch.ops.aten.where.self(ge_118, add_1004, full_default_9);  ge_118 = add_1004 = None
        mul_1438 = torch.ops.aten.mul.Tensor(where_118, 0.05)
        mul_1439 = torch.ops.aten.mul.Tensor(mul_1438, sub_160);  mul_1438 = sub_160 = None
        add_1006 = torch.ops.aten.add.Tensor(mul_1429, mul_1439);  mul_1429 = None
        add_1007 = torch.ops.aten.add.Tensor(add_1006, mul_1439);  add_1006 = mul_1439 = None
        mul_1441 = torch.ops.aten.mul.Tensor(where_118, 0.95);  where_118 = None
        add_1008 = torch.ops.aten.add.Tensor(clone_214, add_1007);  clone_214 = add_1007 = None
        mul_1442 = torch.ops.aten.mul.Tensor(add_1005, 0.05)
        add_1009 = torch.ops.aten.add.Tensor(add_1008, mul_1442);  add_1008 = mul_1442 = None
        mul_1443 = torch.ops.aten.mul.Tensor(add_1005, 0.95);  add_1005 = None
        convert_element_type_23 = torch.ops.prims.convert_element_type.default(add_999, torch.bfloat16)
        mul_1444 = torch.ops.aten.mul.Tensor(convert_element_type_23, 0.05);  convert_element_type_23 = None
        mul_1445 = torch.ops.aten.mul.Tensor(add_999, 0.95);  add_999 = None
        div_270 = torch.ops.aten.div.Tensor(div_80, clamp_min_200);  div_80 = None
        neg_71 = torch.ops.aten.neg.default(add_1009)
        mul_1446 = torch.ops.aten.mul.Tensor(neg_71, div_270);  neg_71 = div_270 = None
        div_271 = torch.ops.aten.div.Tensor(add_1009, clamp_min_200);  add_1009 = clamp_min_200 = None
        add_1010 = torch.ops.aten.add.Tensor(add_1002, mul_1446);  add_1002 = mul_1446 = None
        slice_scatter_2515 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1444, 1, 40, 41);  mul_1444 = None
        add_1011 = torch.ops.aten.add.Tensor(add_990, slice_scatter_2515);  add_990 = slice_scatter_2515 = None
        slice_scatter_2518 = torch.ops.aten.slice_scatter.default(full_default_17, div_271, 1, 40, 41);  div_271 = None
        add_1012 = torch.ops.aten.add.Tensor(add_991, slice_scatter_2518);  add_991 = slice_scatter_2518 = None
        ge_119 = torch.ops.aten.ge.Scalar(exp_79, 1e-06)
        where_119 = torch.ops.aten.where.self(ge_119, add_1010, full_default_9);  ge_119 = add_1010 = None
        mul_1447 = torch.ops.aten.mul.Tensor(where_119, exp_79);  where_119 = None
        add_1013 = torch.ops.aten.add.Tensor(where_116, mul_1447);  where_116 = mul_1447 = None
        slice_10994 = torch.ops.aten.slice.Tensor(slice_scatter_2488, 1, 39, 40)
        clone_216 = torch.ops.aten.clone.default(slice_10994, memory_format = torch.contiguous_format)
        copy_1009 = torch.ops.aten.copy.default(slice_10994, full_default);  slice_10994 = None
        slice_scatter_2521 = torch.ops.aten.slice_scatter.default(slice_scatter_2488, copy_1009, 1, 39, 40);  slice_scatter_2488 = copy_1009 = None
        add_1014 = torch.ops.aten.add.Tensor(mul_1445, clone_216);  mul_1445 = clone_216 = None
        slice_11005 = torch.ops.aten.slice.Tensor(slice_scatter_2491, 1, 39, 40)
        clone_217 = torch.ops.aten.clone.default(slice_11005, memory_format = torch.contiguous_format)
        copy_1011 = torch.ops.aten.copy.default(slice_11005, full_default);  slice_11005 = None
        slice_scatter_2524 = torch.ops.aten.slice_scatter.default(slice_scatter_2491, copy_1011, 1, 39, 40);  slice_scatter_2491 = copy_1011 = None
        add_1015 = torch.ops.aten.add.Tensor(mul_1441, clone_217);  mul_1441 = clone_217 = None
        slice_11016 = torch.ops.aten.slice.Tensor(slice_scatter_2494, 1, 39, 40)
        clone_218 = torch.ops.aten.clone.default(slice_11016, memory_format = torch.contiguous_format)
        copy_1013 = torch.ops.aten.copy.default(slice_11016, full_default);  slice_11016 = None
        slice_scatter_2527 = torch.ops.aten.slice_scatter.default(slice_scatter_2494, copy_1013, 1, 39, 40);  slice_scatter_2494 = copy_1013 = None
        add_1016 = torch.ops.aten.add.Tensor(mul_1443, clone_218);  mul_1443 = clone_218 = None
        slice_11027 = torch.ops.aten.slice.Tensor(slice_scatter_2497, 1, 39, 40)
        clone_219 = torch.ops.aten.clone.default(slice_11027, memory_format = torch.contiguous_format)
        copy_1015 = torch.ops.aten.copy.default(slice_11027, full_default);  slice_11027 = None
        slice_scatter_2530 = torch.ops.aten.slice_scatter.default(slice_scatter_2497, copy_1015, 1, 39, 40);  slice_scatter_2497 = copy_1015 = None
        add_1017 = torch.ops.aten.add.Tensor(add_1001, clone_219);  add_1001 = clone_219 = None
        slice_11038 = torch.ops.aten.slice.Tensor(slice_scatter_2500, 1, 39, 40)
        clone_220 = torch.ops.aten.clone.default(slice_11038, memory_format = torch.contiguous_format)
        copy_1017 = torch.ops.aten.copy.default(slice_11038, full_default);  slice_11038 = None
        slice_scatter_2533 = torch.ops.aten.slice_scatter.default(slice_scatter_2500, copy_1017, 1, 39, 40);  slice_scatter_2500 = copy_1017 = None
        slice_11049 = torch.ops.aten.slice.Tensor(slice_scatter_2503, 1, 39, 40)
        clone_221 = torch.ops.aten.clone.default(slice_11049, memory_format = torch.contiguous_format)
        copy_1019 = torch.ops.aten.copy.default(slice_11049, full_default);  slice_11049 = None
        slice_scatter_2536 = torch.ops.aten.slice_scatter.default(slice_scatter_2503, copy_1019, 1, 39, 40);  slice_scatter_2503 = copy_1019 = None
        slice_11060 = torch.ops.aten.slice.Tensor(slice_scatter_2506, 1, 39, 40)
        clone_222 = torch.ops.aten.clone.default(slice_11060, memory_format = torch.contiguous_format)
        copy_1021 = torch.ops.aten.copy.default(slice_11060, full_default);  slice_11060 = None
        slice_scatter_2539 = torch.ops.aten.slice_scatter.default(slice_scatter_2506, copy_1021, 1, 39, 40);  slice_scatter_2506 = copy_1021 = None
        slice_11071 = torch.ops.aten.slice.Tensor(slice_scatter_2509, 1, 39, 40)
        clone_223 = torch.ops.aten.clone.default(slice_11071, memory_format = torch.contiguous_format)
        copy_1023 = torch.ops.aten.copy.default(slice_11071, full_default);  slice_11071 = None
        slice_scatter_2542 = torch.ops.aten.slice_scatter.default(slice_scatter_2509, copy_1023, 1, 39, 40);  slice_scatter_2509 = copy_1023 = None
        slice_11082 = torch.ops.aten.slice.Tensor(slice_scatter_2512, 1, 39, 40)
        clone_224 = torch.ops.aten.clone.default(slice_11082, memory_format = torch.contiguous_format)
        copy_1025 = torch.ops.aten.copy.default(slice_11082, full_default);  slice_11082 = None
        slice_scatter_2545 = torch.ops.aten.slice_scatter.default(slice_scatter_2512, copy_1025, 1, 39, 40);  slice_scatter_2512 = copy_1025 = None
        add_318 = torch.ops.aten.add.Tensor(add_317, clamp_min_195)
        clamp_min_197 = torch.ops.aten.clamp_min.default(add_318, 1e-06)
        div_79 = torch.ops.aten.div.Tensor(add_317, clamp_min_197)
        sub_159 = torch.ops.aten.sub.Tensor(1.0, div_79)
        mul_559 = torch.ops.aten.mul.Tensor(sub_159, add_317)
        ge_120 = torch.ops.aten.ge.Scalar(mul_559, 1e-06);  mul_559 = None
        where_120 = torch.ops.aten.where.self(ge_120, add_1017, full_default_9);  ge_120 = add_1017 = None
        mul_1448 = torch.ops.aten.mul.Tensor(where_120, sub_159);  sub_159 = None
        mul_1449 = torch.ops.aten.mul.Tensor(where_120, add_317);  where_120 = add_317 = None
        neg_72 = torch.ops.aten.neg.default(mul_1449);  mul_1449 = None
        add_1018 = torch.ops.aten.add.Tensor(clone_224, neg_72);  clone_224 = neg_72 = None
        mul_1450 = torch.ops.aten.mul.Tensor(clone_220, exp_79);  clone_220 = exp_79 = None
        add_1019 = torch.ops.aten.add.Tensor(add_1013, mul_1450);  add_1013 = mul_1450 = None
        where_121 = torch.ops.aten.where.self(logical_and_24, add_1019, full_default_9);  logical_and_24 = add_1019 = None
        mul_1451 = torch.ops.aten.mul.Tensor(where_121, 0.02)
        slice_5246 = torch.ops.aten.slice.Tensor(primals_4, 1, 39, 40)
        mul_556 = torch.ops.aten.mul.Tensor(add_312, slice_5246);  add_312 = None
        mul_1452 = torch.ops.aten.mul.Tensor(mul_1451, mul_556);  mul_556 = None
        sub_156 = torch.ops.aten.sub.Tensor(div_78, 1.0)
        mul_1453 = torch.ops.aten.mul.Tensor(mul_1451, sub_156);  mul_1451 = None
        mul_1454 = torch.ops.aten.mul.Tensor(mul_1453, slice_5246);  mul_1453 = slice_5246 = None
        add_1020 = torch.ops.aten.add.Tensor(add_1014, mul_1454);  add_1014 = mul_1454 = None
        div_273 = torch.ops.aten.div.Tensor(div_79, clamp_min_197);  div_79 = None
        neg_73 = torch.ops.aten.neg.default(add_1018)
        mul_1455 = torch.ops.aten.mul.Tensor(neg_73, div_273);  neg_73 = div_273 = None
        div_274 = torch.ops.aten.div.Tensor(add_1018, clamp_min_197);  add_1018 = clamp_min_197 = None
        add_1021 = torch.ops.aten.add.Tensor(mul_1448, div_274);  mul_1448 = div_274 = None
        ge_122 = torch.ops.aten.ge.Scalar(add_318, 1e-06);  add_318 = None
        where_122 = torch.ops.aten.where.self(ge_122, mul_1455, full_default_9);  ge_122 = mul_1455 = None
        add_1022 = torch.ops.aten.add.Tensor(add_1021, where_122);  add_1021 = None
        add_1023 = torch.ops.aten.add.Tensor(clone_221, where_122);  clone_221 = where_122 = None
        mul_1456 = torch.ops.aten.mul.Tensor(add_1022, 0.25)
        add_1024 = torch.ops.aten.add.Tensor(clone_222, mul_1456);  clone_222 = mul_1456 = None
        sub_280 = torch.ops.aten.sub.Tensor(1, sigmoid_39)
        mul_1457 = torch.ops.aten.mul.Tensor(sigmoid_39, sub_280);  sigmoid_39 = sub_280 = None
        mul_1458 = torch.ops.aten.mul.Tensor(add_1024, mul_1457);  add_1024 = mul_1457 = None
        mul_1459 = torch.ops.aten.mul.Tensor(mul_1458, 2.0)
        add_1025 = torch.ops.aten.add.Tensor(add_1015, mul_1459);  add_1015 = mul_1459 = None
        mul_1460 = torch.ops.aten.mul.Tensor(mul_1458, 4.0);  mul_1458 = None
        add_1026 = torch.ops.aten.add.Tensor(add_1016, mul_1460);  add_1016 = mul_1460 = None
        where_123 = torch.ops.aten.where.self(ge_123, add_1025, full_default_9);  ge_123 = add_1025 = None
        mul_1461 = torch.ops.aten.mul.Tensor(where_123, 0.05)
        mul_1462 = torch.ops.aten.mul.Tensor(mul_1461, sub_156);  mul_1461 = sub_156 = None
        add_1027 = torch.ops.aten.add.Tensor(mul_1452, mul_1462);  mul_1452 = None
        add_1028 = torch.ops.aten.add.Tensor(add_1027, mul_1462);  add_1027 = mul_1462 = None
        mul_1464 = torch.ops.aten.mul.Tensor(where_123, 0.95);  where_123 = None
        add_1029 = torch.ops.aten.add.Tensor(clone_223, add_1028);  clone_223 = add_1028 = None
        mul_1465 = torch.ops.aten.mul.Tensor(add_1026, 0.05)
        add_1030 = torch.ops.aten.add.Tensor(add_1029, mul_1465);  add_1029 = mul_1465 = None
        mul_1466 = torch.ops.aten.mul.Tensor(add_1026, 0.95);  add_1026 = None
        convert_element_type_24 = torch.ops.prims.convert_element_type.default(add_1020, torch.bfloat16)
        mul_1467 = torch.ops.aten.mul.Tensor(convert_element_type_24, 0.05);  convert_element_type_24 = None
        mul_1468 = torch.ops.aten.mul.Tensor(add_1020, 0.95);  add_1020 = None
        div_276 = torch.ops.aten.div.Tensor(div_78, clamp_min_195);  div_78 = None
        neg_74 = torch.ops.aten.neg.default(add_1030)
        mul_1469 = torch.ops.aten.mul.Tensor(neg_74, div_276);  neg_74 = div_276 = None
        div_277 = torch.ops.aten.div.Tensor(add_1030, clamp_min_195);  add_1030 = clamp_min_195 = None
        add_1031 = torch.ops.aten.add.Tensor(add_1023, mul_1469);  add_1023 = mul_1469 = None
        slice_scatter_2548 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1467, 1, 39, 40);  mul_1467 = None
        add_1032 = torch.ops.aten.add.Tensor(add_1011, slice_scatter_2548);  add_1011 = slice_scatter_2548 = None
        slice_scatter_2551 = torch.ops.aten.slice_scatter.default(full_default_17, div_277, 1, 39, 40);  div_277 = None
        add_1033 = torch.ops.aten.add.Tensor(add_1012, slice_scatter_2551);  add_1012 = slice_scatter_2551 = None
        ge_124 = torch.ops.aten.ge.Scalar(exp_77, 1e-06)
        where_124 = torch.ops.aten.where.self(ge_124, add_1031, full_default_9);  ge_124 = add_1031 = None
        mul_1470 = torch.ops.aten.mul.Tensor(where_124, exp_77);  where_124 = None
        add_1034 = torch.ops.aten.add.Tensor(where_121, mul_1470);  where_121 = mul_1470 = None
        slice_11093 = torch.ops.aten.slice.Tensor(slice_scatter_2521, 1, 38, 39)
        clone_225 = torch.ops.aten.clone.default(slice_11093, memory_format = torch.contiguous_format)
        copy_1027 = torch.ops.aten.copy.default(slice_11093, full_default);  slice_11093 = None
        slice_scatter_2554 = torch.ops.aten.slice_scatter.default(slice_scatter_2521, copy_1027, 1, 38, 39);  slice_scatter_2521 = copy_1027 = None
        add_1035 = torch.ops.aten.add.Tensor(mul_1468, clone_225);  mul_1468 = clone_225 = None
        slice_11104 = torch.ops.aten.slice.Tensor(slice_scatter_2524, 1, 38, 39)
        clone_226 = torch.ops.aten.clone.default(slice_11104, memory_format = torch.contiguous_format)
        copy_1029 = torch.ops.aten.copy.default(slice_11104, full_default);  slice_11104 = None
        slice_scatter_2557 = torch.ops.aten.slice_scatter.default(slice_scatter_2524, copy_1029, 1, 38, 39);  slice_scatter_2524 = copy_1029 = None
        add_1036 = torch.ops.aten.add.Tensor(mul_1464, clone_226);  mul_1464 = clone_226 = None
        slice_11115 = torch.ops.aten.slice.Tensor(slice_scatter_2527, 1, 38, 39)
        clone_227 = torch.ops.aten.clone.default(slice_11115, memory_format = torch.contiguous_format)
        copy_1031 = torch.ops.aten.copy.default(slice_11115, full_default);  slice_11115 = None
        slice_scatter_2560 = torch.ops.aten.slice_scatter.default(slice_scatter_2527, copy_1031, 1, 38, 39);  slice_scatter_2527 = copy_1031 = None
        add_1037 = torch.ops.aten.add.Tensor(mul_1466, clone_227);  mul_1466 = clone_227 = None
        slice_11126 = torch.ops.aten.slice.Tensor(slice_scatter_2530, 1, 38, 39)
        clone_228 = torch.ops.aten.clone.default(slice_11126, memory_format = torch.contiguous_format)
        copy_1033 = torch.ops.aten.copy.default(slice_11126, full_default);  slice_11126 = None
        slice_scatter_2563 = torch.ops.aten.slice_scatter.default(slice_scatter_2530, copy_1033, 1, 38, 39);  slice_scatter_2530 = copy_1033 = None
        add_1038 = torch.ops.aten.add.Tensor(add_1022, clone_228);  add_1022 = clone_228 = None
        slice_11137 = torch.ops.aten.slice.Tensor(slice_scatter_2533, 1, 38, 39)
        clone_229 = torch.ops.aten.clone.default(slice_11137, memory_format = torch.contiguous_format)
        copy_1035 = torch.ops.aten.copy.default(slice_11137, full_default);  slice_11137 = None
        slice_scatter_2566 = torch.ops.aten.slice_scatter.default(slice_scatter_2533, copy_1035, 1, 38, 39);  slice_scatter_2533 = copy_1035 = None
        slice_11148 = torch.ops.aten.slice.Tensor(slice_scatter_2536, 1, 38, 39)
        clone_230 = torch.ops.aten.clone.default(slice_11148, memory_format = torch.contiguous_format)
        copy_1037 = torch.ops.aten.copy.default(slice_11148, full_default);  slice_11148 = None
        slice_scatter_2569 = torch.ops.aten.slice_scatter.default(slice_scatter_2536, copy_1037, 1, 38, 39);  slice_scatter_2536 = copy_1037 = None
        slice_11159 = torch.ops.aten.slice.Tensor(slice_scatter_2539, 1, 38, 39)
        clone_231 = torch.ops.aten.clone.default(slice_11159, memory_format = torch.contiguous_format)
        copy_1039 = torch.ops.aten.copy.default(slice_11159, full_default);  slice_11159 = None
        slice_scatter_2572 = torch.ops.aten.slice_scatter.default(slice_scatter_2539, copy_1039, 1, 38, 39);  slice_scatter_2539 = copy_1039 = None
        slice_11170 = torch.ops.aten.slice.Tensor(slice_scatter_2542, 1, 38, 39)
        clone_232 = torch.ops.aten.clone.default(slice_11170, memory_format = torch.contiguous_format)
        copy_1041 = torch.ops.aten.copy.default(slice_11170, full_default);  slice_11170 = None
        slice_scatter_2575 = torch.ops.aten.slice_scatter.default(slice_scatter_2542, copy_1041, 1, 38, 39);  slice_scatter_2542 = copy_1041 = None
        slice_11181 = torch.ops.aten.slice.Tensor(slice_scatter_2545, 1, 38, 39)
        clone_233 = torch.ops.aten.clone.default(slice_11181, memory_format = torch.contiguous_format)
        copy_1043 = torch.ops.aten.copy.default(slice_11181, full_default);  slice_11181 = None
        slice_scatter_2578 = torch.ops.aten.slice_scatter.default(slice_scatter_2545, copy_1043, 1, 38, 39);  slice_scatter_2545 = copy_1043 = None
        add_310 = torch.ops.aten.add.Tensor(add_309, clamp_min_190)
        clamp_min_192 = torch.ops.aten.clamp_min.default(add_310, 1e-06)
        div_77 = torch.ops.aten.div.Tensor(add_309, clamp_min_192)
        sub_155 = torch.ops.aten.sub.Tensor(1.0, div_77)
        mul_545 = torch.ops.aten.mul.Tensor(sub_155, add_309)
        ge_125 = torch.ops.aten.ge.Scalar(mul_545, 1e-06);  mul_545 = None
        where_125 = torch.ops.aten.where.self(ge_125, add_1038, full_default_9);  ge_125 = add_1038 = None
        mul_1471 = torch.ops.aten.mul.Tensor(where_125, sub_155);  sub_155 = None
        mul_1472 = torch.ops.aten.mul.Tensor(where_125, add_309);  where_125 = add_309 = None
        neg_75 = torch.ops.aten.neg.default(mul_1472);  mul_1472 = None
        add_1039 = torch.ops.aten.add.Tensor(clone_233, neg_75);  clone_233 = neg_75 = None
        mul_1473 = torch.ops.aten.mul.Tensor(clone_229, exp_77);  clone_229 = exp_77 = None
        add_1040 = torch.ops.aten.add.Tensor(add_1034, mul_1473);  add_1034 = mul_1473 = None
        where_126 = torch.ops.aten.where.self(logical_and_25, add_1040, full_default_9);  logical_and_25 = add_1040 = None
        mul_1474 = torch.ops.aten.mul.Tensor(where_126, 0.02)
        slice_5111 = torch.ops.aten.slice.Tensor(primals_4, 1, 38, 39)
        mul_542 = torch.ops.aten.mul.Tensor(add_304, slice_5111);  add_304 = None
        mul_1475 = torch.ops.aten.mul.Tensor(mul_1474, mul_542);  mul_542 = None
        sub_152 = torch.ops.aten.sub.Tensor(div_76, 1.0)
        mul_1476 = torch.ops.aten.mul.Tensor(mul_1474, sub_152);  mul_1474 = None
        mul_1477 = torch.ops.aten.mul.Tensor(mul_1476, slice_5111);  mul_1476 = slice_5111 = None
        add_1041 = torch.ops.aten.add.Tensor(add_1035, mul_1477);  add_1035 = mul_1477 = None
        div_279 = torch.ops.aten.div.Tensor(div_77, clamp_min_192);  div_77 = None
        neg_76 = torch.ops.aten.neg.default(add_1039)
        mul_1478 = torch.ops.aten.mul.Tensor(neg_76, div_279);  neg_76 = div_279 = None
        div_280 = torch.ops.aten.div.Tensor(add_1039, clamp_min_192);  add_1039 = clamp_min_192 = None
        add_1042 = torch.ops.aten.add.Tensor(mul_1471, div_280);  mul_1471 = div_280 = None
        ge_127 = torch.ops.aten.ge.Scalar(add_310, 1e-06);  add_310 = None
        where_127 = torch.ops.aten.where.self(ge_127, mul_1478, full_default_9);  ge_127 = mul_1478 = None
        add_1043 = torch.ops.aten.add.Tensor(add_1042, where_127);  add_1042 = None
        add_1044 = torch.ops.aten.add.Tensor(clone_230, where_127);  clone_230 = where_127 = None
        mul_1479 = torch.ops.aten.mul.Tensor(add_1043, 0.25)
        add_1045 = torch.ops.aten.add.Tensor(clone_231, mul_1479);  clone_231 = mul_1479 = None
        sub_281 = torch.ops.aten.sub.Tensor(1, sigmoid_38)
        mul_1480 = torch.ops.aten.mul.Tensor(sigmoid_38, sub_281);  sigmoid_38 = sub_281 = None
        mul_1481 = torch.ops.aten.mul.Tensor(add_1045, mul_1480);  add_1045 = mul_1480 = None
        mul_1482 = torch.ops.aten.mul.Tensor(mul_1481, 2.0)
        add_1046 = torch.ops.aten.add.Tensor(add_1036, mul_1482);  add_1036 = mul_1482 = None
        mul_1483 = torch.ops.aten.mul.Tensor(mul_1481, 4.0);  mul_1481 = None
        add_1047 = torch.ops.aten.add.Tensor(add_1037, mul_1483);  add_1037 = mul_1483 = None
        where_128 = torch.ops.aten.where.self(ge_128, add_1046, full_default_9);  ge_128 = add_1046 = None
        mul_1484 = torch.ops.aten.mul.Tensor(where_128, 0.05)
        mul_1485 = torch.ops.aten.mul.Tensor(mul_1484, sub_152);  mul_1484 = sub_152 = None
        add_1048 = torch.ops.aten.add.Tensor(mul_1475, mul_1485);  mul_1475 = None
        add_1049 = torch.ops.aten.add.Tensor(add_1048, mul_1485);  add_1048 = mul_1485 = None
        mul_1487 = torch.ops.aten.mul.Tensor(where_128, 0.95);  where_128 = None
        add_1050 = torch.ops.aten.add.Tensor(clone_232, add_1049);  clone_232 = add_1049 = None
        mul_1488 = torch.ops.aten.mul.Tensor(add_1047, 0.05)
        add_1051 = torch.ops.aten.add.Tensor(add_1050, mul_1488);  add_1050 = mul_1488 = None
        mul_1489 = torch.ops.aten.mul.Tensor(add_1047, 0.95);  add_1047 = None
        convert_element_type_25 = torch.ops.prims.convert_element_type.default(add_1041, torch.bfloat16)
        mul_1490 = torch.ops.aten.mul.Tensor(convert_element_type_25, 0.05);  convert_element_type_25 = None
        mul_1491 = torch.ops.aten.mul.Tensor(add_1041, 0.95);  add_1041 = None
        div_282 = torch.ops.aten.div.Tensor(div_76, clamp_min_190);  div_76 = None
        neg_77 = torch.ops.aten.neg.default(add_1051)
        mul_1492 = torch.ops.aten.mul.Tensor(neg_77, div_282);  neg_77 = div_282 = None
        div_283 = torch.ops.aten.div.Tensor(add_1051, clamp_min_190);  add_1051 = clamp_min_190 = None
        add_1052 = torch.ops.aten.add.Tensor(add_1044, mul_1492);  add_1044 = mul_1492 = None
        slice_scatter_2581 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1490, 1, 38, 39);  mul_1490 = None
        add_1053 = torch.ops.aten.add.Tensor(add_1032, slice_scatter_2581);  add_1032 = slice_scatter_2581 = None
        slice_scatter_2584 = torch.ops.aten.slice_scatter.default(full_default_17, div_283, 1, 38, 39);  div_283 = None
        add_1054 = torch.ops.aten.add.Tensor(add_1033, slice_scatter_2584);  add_1033 = slice_scatter_2584 = None
        ge_129 = torch.ops.aten.ge.Scalar(exp_75, 1e-06)
        where_129 = torch.ops.aten.where.self(ge_129, add_1052, full_default_9);  ge_129 = add_1052 = None
        mul_1493 = torch.ops.aten.mul.Tensor(where_129, exp_75);  where_129 = None
        add_1055 = torch.ops.aten.add.Tensor(where_126, mul_1493);  where_126 = mul_1493 = None
        slice_11192 = torch.ops.aten.slice.Tensor(slice_scatter_2554, 1, 37, 38)
        clone_234 = torch.ops.aten.clone.default(slice_11192, memory_format = torch.contiguous_format)
        copy_1045 = torch.ops.aten.copy.default(slice_11192, full_default);  slice_11192 = None
        slice_scatter_2587 = torch.ops.aten.slice_scatter.default(slice_scatter_2554, copy_1045, 1, 37, 38);  slice_scatter_2554 = copy_1045 = None
        add_1056 = torch.ops.aten.add.Tensor(mul_1491, clone_234);  mul_1491 = clone_234 = None
        slice_11203 = torch.ops.aten.slice.Tensor(slice_scatter_2557, 1, 37, 38)
        clone_235 = torch.ops.aten.clone.default(slice_11203, memory_format = torch.contiguous_format)
        copy_1047 = torch.ops.aten.copy.default(slice_11203, full_default);  slice_11203 = None
        slice_scatter_2590 = torch.ops.aten.slice_scatter.default(slice_scatter_2557, copy_1047, 1, 37, 38);  slice_scatter_2557 = copy_1047 = None
        add_1057 = torch.ops.aten.add.Tensor(mul_1487, clone_235);  mul_1487 = clone_235 = None
        slice_11214 = torch.ops.aten.slice.Tensor(slice_scatter_2560, 1, 37, 38)
        clone_236 = torch.ops.aten.clone.default(slice_11214, memory_format = torch.contiguous_format)
        copy_1049 = torch.ops.aten.copy.default(slice_11214, full_default);  slice_11214 = None
        slice_scatter_2593 = torch.ops.aten.slice_scatter.default(slice_scatter_2560, copy_1049, 1, 37, 38);  slice_scatter_2560 = copy_1049 = None
        add_1058 = torch.ops.aten.add.Tensor(mul_1489, clone_236);  mul_1489 = clone_236 = None
        slice_11225 = torch.ops.aten.slice.Tensor(slice_scatter_2563, 1, 37, 38)
        clone_237 = torch.ops.aten.clone.default(slice_11225, memory_format = torch.contiguous_format)
        copy_1051 = torch.ops.aten.copy.default(slice_11225, full_default);  slice_11225 = None
        slice_scatter_2596 = torch.ops.aten.slice_scatter.default(slice_scatter_2563, copy_1051, 1, 37, 38);  slice_scatter_2563 = copy_1051 = None
        add_1059 = torch.ops.aten.add.Tensor(add_1043, clone_237);  add_1043 = clone_237 = None
        slice_11236 = torch.ops.aten.slice.Tensor(slice_scatter_2566, 1, 37, 38)
        clone_238 = torch.ops.aten.clone.default(slice_11236, memory_format = torch.contiguous_format)
        copy_1053 = torch.ops.aten.copy.default(slice_11236, full_default);  slice_11236 = None
        slice_scatter_2599 = torch.ops.aten.slice_scatter.default(slice_scatter_2566, copy_1053, 1, 37, 38);  slice_scatter_2566 = copy_1053 = None
        slice_11247 = torch.ops.aten.slice.Tensor(slice_scatter_2569, 1, 37, 38)
        clone_239 = torch.ops.aten.clone.default(slice_11247, memory_format = torch.contiguous_format)
        copy_1055 = torch.ops.aten.copy.default(slice_11247, full_default);  slice_11247 = None
        slice_scatter_2602 = torch.ops.aten.slice_scatter.default(slice_scatter_2569, copy_1055, 1, 37, 38);  slice_scatter_2569 = copy_1055 = None
        slice_11258 = torch.ops.aten.slice.Tensor(slice_scatter_2572, 1, 37, 38)
        clone_240 = torch.ops.aten.clone.default(slice_11258, memory_format = torch.contiguous_format)
        copy_1057 = torch.ops.aten.copy.default(slice_11258, full_default);  slice_11258 = None
        slice_scatter_2605 = torch.ops.aten.slice_scatter.default(slice_scatter_2572, copy_1057, 1, 37, 38);  slice_scatter_2572 = copy_1057 = None
        slice_11269 = torch.ops.aten.slice.Tensor(slice_scatter_2575, 1, 37, 38)
        clone_241 = torch.ops.aten.clone.default(slice_11269, memory_format = torch.contiguous_format)
        copy_1059 = torch.ops.aten.copy.default(slice_11269, full_default);  slice_11269 = None
        slice_scatter_2608 = torch.ops.aten.slice_scatter.default(slice_scatter_2575, copy_1059, 1, 37, 38);  slice_scatter_2575 = copy_1059 = None
        slice_11280 = torch.ops.aten.slice.Tensor(slice_scatter_2578, 1, 37, 38)
        clone_242 = torch.ops.aten.clone.default(slice_11280, memory_format = torch.contiguous_format)
        copy_1061 = torch.ops.aten.copy.default(slice_11280, full_default);  slice_11280 = None
        slice_scatter_2611 = torch.ops.aten.slice_scatter.default(slice_scatter_2578, copy_1061, 1, 37, 38);  slice_scatter_2578 = copy_1061 = None
        add_302 = torch.ops.aten.add.Tensor(add_301, clamp_min_185)
        clamp_min_187 = torch.ops.aten.clamp_min.default(add_302, 1e-06)
        div_75 = torch.ops.aten.div.Tensor(add_301, clamp_min_187)
        sub_151 = torch.ops.aten.sub.Tensor(1.0, div_75)
        mul_531 = torch.ops.aten.mul.Tensor(sub_151, add_301)
        ge_130 = torch.ops.aten.ge.Scalar(mul_531, 1e-06);  mul_531 = None
        where_130 = torch.ops.aten.where.self(ge_130, add_1059, full_default_9);  ge_130 = add_1059 = None
        mul_1494 = torch.ops.aten.mul.Tensor(where_130, sub_151);  sub_151 = None
        mul_1495 = torch.ops.aten.mul.Tensor(where_130, add_301);  where_130 = add_301 = None
        neg_78 = torch.ops.aten.neg.default(mul_1495);  mul_1495 = None
        add_1060 = torch.ops.aten.add.Tensor(clone_242, neg_78);  clone_242 = neg_78 = None
        mul_1496 = torch.ops.aten.mul.Tensor(clone_238, exp_75);  clone_238 = exp_75 = None
        add_1061 = torch.ops.aten.add.Tensor(add_1055, mul_1496);  add_1055 = mul_1496 = None
        where_131 = torch.ops.aten.where.self(logical_and_26, add_1061, full_default_9);  logical_and_26 = add_1061 = None
        mul_1497 = torch.ops.aten.mul.Tensor(where_131, 0.02)
        slice_4976 = torch.ops.aten.slice.Tensor(primals_4, 1, 37, 38)
        mul_528 = torch.ops.aten.mul.Tensor(add_296, slice_4976);  add_296 = None
        mul_1498 = torch.ops.aten.mul.Tensor(mul_1497, mul_528);  mul_528 = None
        sub_148 = torch.ops.aten.sub.Tensor(div_74, 1.0)
        mul_1499 = torch.ops.aten.mul.Tensor(mul_1497, sub_148);  mul_1497 = None
        mul_1500 = torch.ops.aten.mul.Tensor(mul_1499, slice_4976);  mul_1499 = slice_4976 = None
        add_1062 = torch.ops.aten.add.Tensor(add_1056, mul_1500);  add_1056 = mul_1500 = None
        div_285 = torch.ops.aten.div.Tensor(div_75, clamp_min_187);  div_75 = None
        neg_79 = torch.ops.aten.neg.default(add_1060)
        mul_1501 = torch.ops.aten.mul.Tensor(neg_79, div_285);  neg_79 = div_285 = None
        div_286 = torch.ops.aten.div.Tensor(add_1060, clamp_min_187);  add_1060 = clamp_min_187 = None
        add_1063 = torch.ops.aten.add.Tensor(mul_1494, div_286);  mul_1494 = div_286 = None
        ge_132 = torch.ops.aten.ge.Scalar(add_302, 1e-06);  add_302 = None
        where_132 = torch.ops.aten.where.self(ge_132, mul_1501, full_default_9);  ge_132 = mul_1501 = None
        add_1064 = torch.ops.aten.add.Tensor(add_1063, where_132);  add_1063 = None
        add_1065 = torch.ops.aten.add.Tensor(clone_239, where_132);  clone_239 = where_132 = None
        mul_1502 = torch.ops.aten.mul.Tensor(add_1064, 0.25)
        add_1066 = torch.ops.aten.add.Tensor(clone_240, mul_1502);  clone_240 = mul_1502 = None
        sub_282 = torch.ops.aten.sub.Tensor(1, sigmoid_37)
        mul_1503 = torch.ops.aten.mul.Tensor(sigmoid_37, sub_282);  sigmoid_37 = sub_282 = None
        mul_1504 = torch.ops.aten.mul.Tensor(add_1066, mul_1503);  add_1066 = mul_1503 = None
        mul_1505 = torch.ops.aten.mul.Tensor(mul_1504, 2.0)
        add_1067 = torch.ops.aten.add.Tensor(add_1057, mul_1505);  add_1057 = mul_1505 = None
        mul_1506 = torch.ops.aten.mul.Tensor(mul_1504, 4.0);  mul_1504 = None
        add_1068 = torch.ops.aten.add.Tensor(add_1058, mul_1506);  add_1058 = mul_1506 = None
        where_133 = torch.ops.aten.where.self(ge_133, add_1067, full_default_9);  ge_133 = add_1067 = None
        mul_1507 = torch.ops.aten.mul.Tensor(where_133, 0.05)
        mul_1508 = torch.ops.aten.mul.Tensor(mul_1507, sub_148);  mul_1507 = sub_148 = None
        add_1069 = torch.ops.aten.add.Tensor(mul_1498, mul_1508);  mul_1498 = None
        add_1070 = torch.ops.aten.add.Tensor(add_1069, mul_1508);  add_1069 = mul_1508 = None
        mul_1510 = torch.ops.aten.mul.Tensor(where_133, 0.95);  where_133 = None
        add_1071 = torch.ops.aten.add.Tensor(clone_241, add_1070);  clone_241 = add_1070 = None
        mul_1511 = torch.ops.aten.mul.Tensor(add_1068, 0.05)
        add_1072 = torch.ops.aten.add.Tensor(add_1071, mul_1511);  add_1071 = mul_1511 = None
        mul_1512 = torch.ops.aten.mul.Tensor(add_1068, 0.95);  add_1068 = None
        convert_element_type_26 = torch.ops.prims.convert_element_type.default(add_1062, torch.bfloat16)
        mul_1513 = torch.ops.aten.mul.Tensor(convert_element_type_26, 0.05);  convert_element_type_26 = None
        mul_1514 = torch.ops.aten.mul.Tensor(add_1062, 0.95);  add_1062 = None
        div_288 = torch.ops.aten.div.Tensor(div_74, clamp_min_185);  div_74 = None
        neg_80 = torch.ops.aten.neg.default(add_1072)
        mul_1515 = torch.ops.aten.mul.Tensor(neg_80, div_288);  neg_80 = div_288 = None
        div_289 = torch.ops.aten.div.Tensor(add_1072, clamp_min_185);  add_1072 = clamp_min_185 = None
        add_1073 = torch.ops.aten.add.Tensor(add_1065, mul_1515);  add_1065 = mul_1515 = None
        slice_scatter_2614 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1513, 1, 37, 38);  mul_1513 = None
        add_1074 = torch.ops.aten.add.Tensor(add_1053, slice_scatter_2614);  add_1053 = slice_scatter_2614 = None
        slice_scatter_2617 = torch.ops.aten.slice_scatter.default(full_default_17, div_289, 1, 37, 38);  div_289 = None
        add_1075 = torch.ops.aten.add.Tensor(add_1054, slice_scatter_2617);  add_1054 = slice_scatter_2617 = None
        ge_134 = torch.ops.aten.ge.Scalar(exp_73, 1e-06)
        where_134 = torch.ops.aten.where.self(ge_134, add_1073, full_default_9);  ge_134 = add_1073 = None
        mul_1516 = torch.ops.aten.mul.Tensor(where_134, exp_73);  where_134 = None
        add_1076 = torch.ops.aten.add.Tensor(where_131, mul_1516);  where_131 = mul_1516 = None
        slice_11291 = torch.ops.aten.slice.Tensor(slice_scatter_2587, 1, 36, 37)
        clone_243 = torch.ops.aten.clone.default(slice_11291, memory_format = torch.contiguous_format)
        copy_1063 = torch.ops.aten.copy.default(slice_11291, full_default);  slice_11291 = None
        slice_scatter_2620 = torch.ops.aten.slice_scatter.default(slice_scatter_2587, copy_1063, 1, 36, 37);  slice_scatter_2587 = copy_1063 = None
        add_1077 = torch.ops.aten.add.Tensor(mul_1514, clone_243);  mul_1514 = clone_243 = None
        slice_11302 = torch.ops.aten.slice.Tensor(slice_scatter_2590, 1, 36, 37)
        clone_244 = torch.ops.aten.clone.default(slice_11302, memory_format = torch.contiguous_format)
        copy_1065 = torch.ops.aten.copy.default(slice_11302, full_default);  slice_11302 = None
        slice_scatter_2623 = torch.ops.aten.slice_scatter.default(slice_scatter_2590, copy_1065, 1, 36, 37);  slice_scatter_2590 = copy_1065 = None
        add_1078 = torch.ops.aten.add.Tensor(mul_1510, clone_244);  mul_1510 = clone_244 = None
        slice_11313 = torch.ops.aten.slice.Tensor(slice_scatter_2593, 1, 36, 37)
        clone_245 = torch.ops.aten.clone.default(slice_11313, memory_format = torch.contiguous_format)
        copy_1067 = torch.ops.aten.copy.default(slice_11313, full_default);  slice_11313 = None
        slice_scatter_2626 = torch.ops.aten.slice_scatter.default(slice_scatter_2593, copy_1067, 1, 36, 37);  slice_scatter_2593 = copy_1067 = None
        add_1079 = torch.ops.aten.add.Tensor(mul_1512, clone_245);  mul_1512 = clone_245 = None
        slice_11324 = torch.ops.aten.slice.Tensor(slice_scatter_2596, 1, 36, 37)
        clone_246 = torch.ops.aten.clone.default(slice_11324, memory_format = torch.contiguous_format)
        copy_1069 = torch.ops.aten.copy.default(slice_11324, full_default);  slice_11324 = None
        slice_scatter_2629 = torch.ops.aten.slice_scatter.default(slice_scatter_2596, copy_1069, 1, 36, 37);  slice_scatter_2596 = copy_1069 = None
        add_1080 = torch.ops.aten.add.Tensor(add_1064, clone_246);  add_1064 = clone_246 = None
        slice_11335 = torch.ops.aten.slice.Tensor(slice_scatter_2599, 1, 36, 37)
        clone_247 = torch.ops.aten.clone.default(slice_11335, memory_format = torch.contiguous_format)
        copy_1071 = torch.ops.aten.copy.default(slice_11335, full_default);  slice_11335 = None
        slice_scatter_2632 = torch.ops.aten.slice_scatter.default(slice_scatter_2599, copy_1071, 1, 36, 37);  slice_scatter_2599 = copy_1071 = None
        slice_11346 = torch.ops.aten.slice.Tensor(slice_scatter_2602, 1, 36, 37)
        clone_248 = torch.ops.aten.clone.default(slice_11346, memory_format = torch.contiguous_format)
        copy_1073 = torch.ops.aten.copy.default(slice_11346, full_default);  slice_11346 = None
        slice_scatter_2635 = torch.ops.aten.slice_scatter.default(slice_scatter_2602, copy_1073, 1, 36, 37);  slice_scatter_2602 = copy_1073 = None
        slice_11357 = torch.ops.aten.slice.Tensor(slice_scatter_2605, 1, 36, 37)
        clone_249 = torch.ops.aten.clone.default(slice_11357, memory_format = torch.contiguous_format)
        copy_1075 = torch.ops.aten.copy.default(slice_11357, full_default);  slice_11357 = None
        slice_scatter_2638 = torch.ops.aten.slice_scatter.default(slice_scatter_2605, copy_1075, 1, 36, 37);  slice_scatter_2605 = copy_1075 = None
        slice_11368 = torch.ops.aten.slice.Tensor(slice_scatter_2608, 1, 36, 37)
        clone_250 = torch.ops.aten.clone.default(slice_11368, memory_format = torch.contiguous_format)
        copy_1077 = torch.ops.aten.copy.default(slice_11368, full_default);  slice_11368 = None
        slice_scatter_2641 = torch.ops.aten.slice_scatter.default(slice_scatter_2608, copy_1077, 1, 36, 37);  slice_scatter_2608 = copy_1077 = None
        slice_11379 = torch.ops.aten.slice.Tensor(slice_scatter_2611, 1, 36, 37)
        clone_251 = torch.ops.aten.clone.default(slice_11379, memory_format = torch.contiguous_format)
        copy_1079 = torch.ops.aten.copy.default(slice_11379, full_default);  slice_11379 = None
        slice_scatter_2644 = torch.ops.aten.slice_scatter.default(slice_scatter_2611, copy_1079, 1, 36, 37);  slice_scatter_2611 = copy_1079 = None
        add_294 = torch.ops.aten.add.Tensor(add_293, clamp_min_180)
        clamp_min_182 = torch.ops.aten.clamp_min.default(add_294, 1e-06)
        div_73 = torch.ops.aten.div.Tensor(add_293, clamp_min_182)
        sub_147 = torch.ops.aten.sub.Tensor(1.0, div_73)
        mul_517 = torch.ops.aten.mul.Tensor(sub_147, add_293)
        ge_135 = torch.ops.aten.ge.Scalar(mul_517, 1e-06);  mul_517 = None
        where_135 = torch.ops.aten.where.self(ge_135, add_1080, full_default_9);  ge_135 = add_1080 = None
        mul_1517 = torch.ops.aten.mul.Tensor(where_135, sub_147);  sub_147 = None
        mul_1518 = torch.ops.aten.mul.Tensor(where_135, add_293);  where_135 = add_293 = None
        neg_81 = torch.ops.aten.neg.default(mul_1518);  mul_1518 = None
        add_1081 = torch.ops.aten.add.Tensor(clone_251, neg_81);  clone_251 = neg_81 = None
        mul_1519 = torch.ops.aten.mul.Tensor(clone_247, exp_73);  clone_247 = exp_73 = None
        add_1082 = torch.ops.aten.add.Tensor(add_1076, mul_1519);  add_1076 = mul_1519 = None
        where_136 = torch.ops.aten.where.self(logical_and_27, add_1082, full_default_9);  logical_and_27 = add_1082 = None
        mul_1520 = torch.ops.aten.mul.Tensor(where_136, 0.02)
        slice_4841 = torch.ops.aten.slice.Tensor(primals_4, 1, 36, 37)
        mul_514 = torch.ops.aten.mul.Tensor(add_288, slice_4841);  add_288 = None
        mul_1521 = torch.ops.aten.mul.Tensor(mul_1520, mul_514);  mul_514 = None
        sub_144 = torch.ops.aten.sub.Tensor(div_72, 1.0)
        mul_1522 = torch.ops.aten.mul.Tensor(mul_1520, sub_144);  mul_1520 = None
        mul_1523 = torch.ops.aten.mul.Tensor(mul_1522, slice_4841);  mul_1522 = slice_4841 = None
        add_1083 = torch.ops.aten.add.Tensor(add_1077, mul_1523);  add_1077 = mul_1523 = None
        div_291 = torch.ops.aten.div.Tensor(div_73, clamp_min_182);  div_73 = None
        neg_82 = torch.ops.aten.neg.default(add_1081)
        mul_1524 = torch.ops.aten.mul.Tensor(neg_82, div_291);  neg_82 = div_291 = None
        div_292 = torch.ops.aten.div.Tensor(add_1081, clamp_min_182);  add_1081 = clamp_min_182 = None
        add_1084 = torch.ops.aten.add.Tensor(mul_1517, div_292);  mul_1517 = div_292 = None
        ge_137 = torch.ops.aten.ge.Scalar(add_294, 1e-06);  add_294 = None
        where_137 = torch.ops.aten.where.self(ge_137, mul_1524, full_default_9);  ge_137 = mul_1524 = None
        add_1085 = torch.ops.aten.add.Tensor(add_1084, where_137);  add_1084 = None
        add_1086 = torch.ops.aten.add.Tensor(clone_248, where_137);  clone_248 = where_137 = None
        mul_1525 = torch.ops.aten.mul.Tensor(add_1085, 0.25)
        add_1087 = torch.ops.aten.add.Tensor(clone_249, mul_1525);  clone_249 = mul_1525 = None
        sub_283 = torch.ops.aten.sub.Tensor(1, sigmoid_36)
        mul_1526 = torch.ops.aten.mul.Tensor(sigmoid_36, sub_283);  sigmoid_36 = sub_283 = None
        mul_1527 = torch.ops.aten.mul.Tensor(add_1087, mul_1526);  add_1087 = mul_1526 = None
        mul_1528 = torch.ops.aten.mul.Tensor(mul_1527, 2.0)
        add_1088 = torch.ops.aten.add.Tensor(add_1078, mul_1528);  add_1078 = mul_1528 = None
        mul_1529 = torch.ops.aten.mul.Tensor(mul_1527, 4.0);  mul_1527 = None
        add_1089 = torch.ops.aten.add.Tensor(add_1079, mul_1529);  add_1079 = mul_1529 = None
        where_138 = torch.ops.aten.where.self(ge_138, add_1088, full_default_9);  ge_138 = add_1088 = None
        mul_1530 = torch.ops.aten.mul.Tensor(where_138, 0.05)
        mul_1531 = torch.ops.aten.mul.Tensor(mul_1530, sub_144);  mul_1530 = sub_144 = None
        add_1090 = torch.ops.aten.add.Tensor(mul_1521, mul_1531);  mul_1521 = None
        add_1091 = torch.ops.aten.add.Tensor(add_1090, mul_1531);  add_1090 = mul_1531 = None
        mul_1533 = torch.ops.aten.mul.Tensor(where_138, 0.95);  where_138 = None
        add_1092 = torch.ops.aten.add.Tensor(clone_250, add_1091);  clone_250 = add_1091 = None
        mul_1534 = torch.ops.aten.mul.Tensor(add_1089, 0.05)
        add_1093 = torch.ops.aten.add.Tensor(add_1092, mul_1534);  add_1092 = mul_1534 = None
        mul_1535 = torch.ops.aten.mul.Tensor(add_1089, 0.95);  add_1089 = None
        convert_element_type_27 = torch.ops.prims.convert_element_type.default(add_1083, torch.bfloat16)
        mul_1536 = torch.ops.aten.mul.Tensor(convert_element_type_27, 0.05);  convert_element_type_27 = None
        mul_1537 = torch.ops.aten.mul.Tensor(add_1083, 0.95);  add_1083 = None
        div_294 = torch.ops.aten.div.Tensor(div_72, clamp_min_180);  div_72 = None
        neg_83 = torch.ops.aten.neg.default(add_1093)
        mul_1538 = torch.ops.aten.mul.Tensor(neg_83, div_294);  neg_83 = div_294 = None
        div_295 = torch.ops.aten.div.Tensor(add_1093, clamp_min_180);  add_1093 = clamp_min_180 = None
        add_1094 = torch.ops.aten.add.Tensor(add_1086, mul_1538);  add_1086 = mul_1538 = None
        slice_scatter_2647 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1536, 1, 36, 37);  mul_1536 = None
        add_1095 = torch.ops.aten.add.Tensor(add_1074, slice_scatter_2647);  add_1074 = slice_scatter_2647 = None
        slice_scatter_2650 = torch.ops.aten.slice_scatter.default(full_default_17, div_295, 1, 36, 37);  div_295 = None
        add_1096 = torch.ops.aten.add.Tensor(add_1075, slice_scatter_2650);  add_1075 = slice_scatter_2650 = None
        ge_139 = torch.ops.aten.ge.Scalar(exp_71, 1e-06)
        where_139 = torch.ops.aten.where.self(ge_139, add_1094, full_default_9);  ge_139 = add_1094 = None
        mul_1539 = torch.ops.aten.mul.Tensor(where_139, exp_71);  where_139 = None
        add_1097 = torch.ops.aten.add.Tensor(where_136, mul_1539);  where_136 = mul_1539 = None
        slice_11390 = torch.ops.aten.slice.Tensor(slice_scatter_2620, 1, 35, 36)
        clone_252 = torch.ops.aten.clone.default(slice_11390, memory_format = torch.contiguous_format)
        copy_1081 = torch.ops.aten.copy.default(slice_11390, full_default);  slice_11390 = None
        slice_scatter_2653 = torch.ops.aten.slice_scatter.default(slice_scatter_2620, copy_1081, 1, 35, 36);  slice_scatter_2620 = copy_1081 = None
        add_1098 = torch.ops.aten.add.Tensor(mul_1537, clone_252);  mul_1537 = clone_252 = None
        slice_11401 = torch.ops.aten.slice.Tensor(slice_scatter_2623, 1, 35, 36)
        clone_253 = torch.ops.aten.clone.default(slice_11401, memory_format = torch.contiguous_format)
        copy_1083 = torch.ops.aten.copy.default(slice_11401, full_default);  slice_11401 = None
        slice_scatter_2656 = torch.ops.aten.slice_scatter.default(slice_scatter_2623, copy_1083, 1, 35, 36);  slice_scatter_2623 = copy_1083 = None
        add_1099 = torch.ops.aten.add.Tensor(mul_1533, clone_253);  mul_1533 = clone_253 = None
        slice_11412 = torch.ops.aten.slice.Tensor(slice_scatter_2626, 1, 35, 36)
        clone_254 = torch.ops.aten.clone.default(slice_11412, memory_format = torch.contiguous_format)
        copy_1085 = torch.ops.aten.copy.default(slice_11412, full_default);  slice_11412 = None
        slice_scatter_2659 = torch.ops.aten.slice_scatter.default(slice_scatter_2626, copy_1085, 1, 35, 36);  slice_scatter_2626 = copy_1085 = None
        add_1100 = torch.ops.aten.add.Tensor(mul_1535, clone_254);  mul_1535 = clone_254 = None
        slice_11423 = torch.ops.aten.slice.Tensor(slice_scatter_2629, 1, 35, 36)
        clone_255 = torch.ops.aten.clone.default(slice_11423, memory_format = torch.contiguous_format)
        copy_1087 = torch.ops.aten.copy.default(slice_11423, full_default);  slice_11423 = None
        slice_scatter_2662 = torch.ops.aten.slice_scatter.default(slice_scatter_2629, copy_1087, 1, 35, 36);  slice_scatter_2629 = copy_1087 = None
        add_1101 = torch.ops.aten.add.Tensor(add_1085, clone_255);  add_1085 = clone_255 = None
        slice_11434 = torch.ops.aten.slice.Tensor(slice_scatter_2632, 1, 35, 36)
        clone_256 = torch.ops.aten.clone.default(slice_11434, memory_format = torch.contiguous_format)
        copy_1089 = torch.ops.aten.copy.default(slice_11434, full_default);  slice_11434 = None
        slice_scatter_2665 = torch.ops.aten.slice_scatter.default(slice_scatter_2632, copy_1089, 1, 35, 36);  slice_scatter_2632 = copy_1089 = None
        slice_11445 = torch.ops.aten.slice.Tensor(slice_scatter_2635, 1, 35, 36)
        clone_257 = torch.ops.aten.clone.default(slice_11445, memory_format = torch.contiguous_format)
        copy_1091 = torch.ops.aten.copy.default(slice_11445, full_default);  slice_11445 = None
        slice_scatter_2668 = torch.ops.aten.slice_scatter.default(slice_scatter_2635, copy_1091, 1, 35, 36);  slice_scatter_2635 = copy_1091 = None
        slice_11456 = torch.ops.aten.slice.Tensor(slice_scatter_2638, 1, 35, 36)
        clone_258 = torch.ops.aten.clone.default(slice_11456, memory_format = torch.contiguous_format)
        copy_1093 = torch.ops.aten.copy.default(slice_11456, full_default);  slice_11456 = None
        slice_scatter_2671 = torch.ops.aten.slice_scatter.default(slice_scatter_2638, copy_1093, 1, 35, 36);  slice_scatter_2638 = copy_1093 = None
        slice_11467 = torch.ops.aten.slice.Tensor(slice_scatter_2641, 1, 35, 36)
        clone_259 = torch.ops.aten.clone.default(slice_11467, memory_format = torch.contiguous_format)
        copy_1095 = torch.ops.aten.copy.default(slice_11467, full_default);  slice_11467 = None
        slice_scatter_2674 = torch.ops.aten.slice_scatter.default(slice_scatter_2641, copy_1095, 1, 35, 36);  slice_scatter_2641 = copy_1095 = None
        slice_11478 = torch.ops.aten.slice.Tensor(slice_scatter_2644, 1, 35, 36)
        clone_260 = torch.ops.aten.clone.default(slice_11478, memory_format = torch.contiguous_format)
        copy_1097 = torch.ops.aten.copy.default(slice_11478, full_default);  slice_11478 = None
        slice_scatter_2677 = torch.ops.aten.slice_scatter.default(slice_scatter_2644, copy_1097, 1, 35, 36);  slice_scatter_2644 = copy_1097 = None
        add_286 = torch.ops.aten.add.Tensor(add_285, clamp_min_175)
        clamp_min_177 = torch.ops.aten.clamp_min.default(add_286, 1e-06)
        div_71 = torch.ops.aten.div.Tensor(add_285, clamp_min_177)
        sub_143 = torch.ops.aten.sub.Tensor(1.0, div_71)
        mul_503 = torch.ops.aten.mul.Tensor(sub_143, add_285)
        ge_140 = torch.ops.aten.ge.Scalar(mul_503, 1e-06);  mul_503 = None
        where_140 = torch.ops.aten.where.self(ge_140, add_1101, full_default_9);  ge_140 = add_1101 = None
        mul_1540 = torch.ops.aten.mul.Tensor(where_140, sub_143);  sub_143 = None
        mul_1541 = torch.ops.aten.mul.Tensor(where_140, add_285);  where_140 = add_285 = None
        neg_84 = torch.ops.aten.neg.default(mul_1541);  mul_1541 = None
        add_1102 = torch.ops.aten.add.Tensor(clone_260, neg_84);  clone_260 = neg_84 = None
        mul_1542 = torch.ops.aten.mul.Tensor(clone_256, exp_71);  clone_256 = exp_71 = None
        add_1103 = torch.ops.aten.add.Tensor(add_1097, mul_1542);  add_1097 = mul_1542 = None
        where_141 = torch.ops.aten.where.self(logical_and_28, add_1103, full_default_9);  logical_and_28 = add_1103 = None
        mul_1543 = torch.ops.aten.mul.Tensor(where_141, 0.02)
        slice_4706 = torch.ops.aten.slice.Tensor(primals_4, 1, 35, 36)
        mul_500 = torch.ops.aten.mul.Tensor(add_280, slice_4706);  add_280 = None
        mul_1544 = torch.ops.aten.mul.Tensor(mul_1543, mul_500);  mul_500 = None
        sub_140 = torch.ops.aten.sub.Tensor(div_70, 1.0)
        mul_1545 = torch.ops.aten.mul.Tensor(mul_1543, sub_140);  mul_1543 = None
        mul_1546 = torch.ops.aten.mul.Tensor(mul_1545, slice_4706);  mul_1545 = slice_4706 = None
        add_1104 = torch.ops.aten.add.Tensor(add_1098, mul_1546);  add_1098 = mul_1546 = None
        div_297 = torch.ops.aten.div.Tensor(div_71, clamp_min_177);  div_71 = None
        neg_85 = torch.ops.aten.neg.default(add_1102)
        mul_1547 = torch.ops.aten.mul.Tensor(neg_85, div_297);  neg_85 = div_297 = None
        div_298 = torch.ops.aten.div.Tensor(add_1102, clamp_min_177);  add_1102 = clamp_min_177 = None
        add_1105 = torch.ops.aten.add.Tensor(mul_1540, div_298);  mul_1540 = div_298 = None
        ge_142 = torch.ops.aten.ge.Scalar(add_286, 1e-06);  add_286 = None
        where_142 = torch.ops.aten.where.self(ge_142, mul_1547, full_default_9);  ge_142 = mul_1547 = None
        add_1106 = torch.ops.aten.add.Tensor(add_1105, where_142);  add_1105 = None
        add_1107 = torch.ops.aten.add.Tensor(clone_257, where_142);  clone_257 = where_142 = None
        mul_1548 = torch.ops.aten.mul.Tensor(add_1106, 0.25)
        add_1108 = torch.ops.aten.add.Tensor(clone_258, mul_1548);  clone_258 = mul_1548 = None
        sub_284 = torch.ops.aten.sub.Tensor(1, sigmoid_35)
        mul_1549 = torch.ops.aten.mul.Tensor(sigmoid_35, sub_284);  sigmoid_35 = sub_284 = None
        mul_1550 = torch.ops.aten.mul.Tensor(add_1108, mul_1549);  add_1108 = mul_1549 = None
        mul_1551 = torch.ops.aten.mul.Tensor(mul_1550, 2.0)
        add_1109 = torch.ops.aten.add.Tensor(add_1099, mul_1551);  add_1099 = mul_1551 = None
        mul_1552 = torch.ops.aten.mul.Tensor(mul_1550, 4.0);  mul_1550 = None
        add_1110 = torch.ops.aten.add.Tensor(add_1100, mul_1552);  add_1100 = mul_1552 = None
        where_143 = torch.ops.aten.where.self(ge_143, add_1109, full_default_9);  ge_143 = add_1109 = None
        mul_1553 = torch.ops.aten.mul.Tensor(where_143, 0.05)
        mul_1554 = torch.ops.aten.mul.Tensor(mul_1553, sub_140);  mul_1553 = sub_140 = None
        add_1111 = torch.ops.aten.add.Tensor(mul_1544, mul_1554);  mul_1544 = None
        add_1112 = torch.ops.aten.add.Tensor(add_1111, mul_1554);  add_1111 = mul_1554 = None
        mul_1556 = torch.ops.aten.mul.Tensor(where_143, 0.95);  where_143 = None
        add_1113 = torch.ops.aten.add.Tensor(clone_259, add_1112);  clone_259 = add_1112 = None
        mul_1557 = torch.ops.aten.mul.Tensor(add_1110, 0.05)
        add_1114 = torch.ops.aten.add.Tensor(add_1113, mul_1557);  add_1113 = mul_1557 = None
        mul_1558 = torch.ops.aten.mul.Tensor(add_1110, 0.95);  add_1110 = None
        convert_element_type_28 = torch.ops.prims.convert_element_type.default(add_1104, torch.bfloat16)
        mul_1559 = torch.ops.aten.mul.Tensor(convert_element_type_28, 0.05);  convert_element_type_28 = None
        mul_1560 = torch.ops.aten.mul.Tensor(add_1104, 0.95);  add_1104 = None
        div_300 = torch.ops.aten.div.Tensor(div_70, clamp_min_175);  div_70 = None
        neg_86 = torch.ops.aten.neg.default(add_1114)
        mul_1561 = torch.ops.aten.mul.Tensor(neg_86, div_300);  neg_86 = div_300 = None
        div_301 = torch.ops.aten.div.Tensor(add_1114, clamp_min_175);  add_1114 = clamp_min_175 = None
        add_1115 = torch.ops.aten.add.Tensor(add_1107, mul_1561);  add_1107 = mul_1561 = None
        slice_scatter_2680 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1559, 1, 35, 36);  mul_1559 = None
        add_1116 = torch.ops.aten.add.Tensor(add_1095, slice_scatter_2680);  add_1095 = slice_scatter_2680 = None
        slice_scatter_2683 = torch.ops.aten.slice_scatter.default(full_default_17, div_301, 1, 35, 36);  div_301 = None
        add_1117 = torch.ops.aten.add.Tensor(add_1096, slice_scatter_2683);  add_1096 = slice_scatter_2683 = None
        ge_144 = torch.ops.aten.ge.Scalar(exp_69, 1e-06)
        where_144 = torch.ops.aten.where.self(ge_144, add_1115, full_default_9);  ge_144 = add_1115 = None
        mul_1562 = torch.ops.aten.mul.Tensor(where_144, exp_69);  where_144 = None
        add_1118 = torch.ops.aten.add.Tensor(where_141, mul_1562);  where_141 = mul_1562 = None
        slice_11489 = torch.ops.aten.slice.Tensor(slice_scatter_2653, 1, 34, 35)
        clone_261 = torch.ops.aten.clone.default(slice_11489, memory_format = torch.contiguous_format)
        copy_1099 = torch.ops.aten.copy.default(slice_11489, full_default);  slice_11489 = None
        slice_scatter_2686 = torch.ops.aten.slice_scatter.default(slice_scatter_2653, copy_1099, 1, 34, 35);  slice_scatter_2653 = copy_1099 = None
        add_1119 = torch.ops.aten.add.Tensor(mul_1560, clone_261);  mul_1560 = clone_261 = None
        slice_11500 = torch.ops.aten.slice.Tensor(slice_scatter_2656, 1, 34, 35)
        clone_262 = torch.ops.aten.clone.default(slice_11500, memory_format = torch.contiguous_format)
        copy_1101 = torch.ops.aten.copy.default(slice_11500, full_default);  slice_11500 = None
        slice_scatter_2689 = torch.ops.aten.slice_scatter.default(slice_scatter_2656, copy_1101, 1, 34, 35);  slice_scatter_2656 = copy_1101 = None
        add_1120 = torch.ops.aten.add.Tensor(mul_1556, clone_262);  mul_1556 = clone_262 = None
        slice_11511 = torch.ops.aten.slice.Tensor(slice_scatter_2659, 1, 34, 35)
        clone_263 = torch.ops.aten.clone.default(slice_11511, memory_format = torch.contiguous_format)
        copy_1103 = torch.ops.aten.copy.default(slice_11511, full_default);  slice_11511 = None
        slice_scatter_2692 = torch.ops.aten.slice_scatter.default(slice_scatter_2659, copy_1103, 1, 34, 35);  slice_scatter_2659 = copy_1103 = None
        add_1121 = torch.ops.aten.add.Tensor(mul_1558, clone_263);  mul_1558 = clone_263 = None
        slice_11522 = torch.ops.aten.slice.Tensor(slice_scatter_2662, 1, 34, 35)
        clone_264 = torch.ops.aten.clone.default(slice_11522, memory_format = torch.contiguous_format)
        copy_1105 = torch.ops.aten.copy.default(slice_11522, full_default);  slice_11522 = None
        slice_scatter_2695 = torch.ops.aten.slice_scatter.default(slice_scatter_2662, copy_1105, 1, 34, 35);  slice_scatter_2662 = copy_1105 = None
        add_1122 = torch.ops.aten.add.Tensor(add_1106, clone_264);  add_1106 = clone_264 = None
        slice_11533 = torch.ops.aten.slice.Tensor(slice_scatter_2665, 1, 34, 35)
        clone_265 = torch.ops.aten.clone.default(slice_11533, memory_format = torch.contiguous_format)
        copy_1107 = torch.ops.aten.copy.default(slice_11533, full_default);  slice_11533 = None
        slice_scatter_2698 = torch.ops.aten.slice_scatter.default(slice_scatter_2665, copy_1107, 1, 34, 35);  slice_scatter_2665 = copy_1107 = None
        slice_11544 = torch.ops.aten.slice.Tensor(slice_scatter_2668, 1, 34, 35)
        clone_266 = torch.ops.aten.clone.default(slice_11544, memory_format = torch.contiguous_format)
        copy_1109 = torch.ops.aten.copy.default(slice_11544, full_default);  slice_11544 = None
        slice_scatter_2701 = torch.ops.aten.slice_scatter.default(slice_scatter_2668, copy_1109, 1, 34, 35);  slice_scatter_2668 = copy_1109 = None
        slice_11555 = torch.ops.aten.slice.Tensor(slice_scatter_2671, 1, 34, 35)
        clone_267 = torch.ops.aten.clone.default(slice_11555, memory_format = torch.contiguous_format)
        copy_1111 = torch.ops.aten.copy.default(slice_11555, full_default);  slice_11555 = None
        slice_scatter_2704 = torch.ops.aten.slice_scatter.default(slice_scatter_2671, copy_1111, 1, 34, 35);  slice_scatter_2671 = copy_1111 = None
        slice_11566 = torch.ops.aten.slice.Tensor(slice_scatter_2674, 1, 34, 35)
        clone_268 = torch.ops.aten.clone.default(slice_11566, memory_format = torch.contiguous_format)
        copy_1113 = torch.ops.aten.copy.default(slice_11566, full_default);  slice_11566 = None
        slice_scatter_2707 = torch.ops.aten.slice_scatter.default(slice_scatter_2674, copy_1113, 1, 34, 35);  slice_scatter_2674 = copy_1113 = None
        slice_11577 = torch.ops.aten.slice.Tensor(slice_scatter_2677, 1, 34, 35)
        clone_269 = torch.ops.aten.clone.default(slice_11577, memory_format = torch.contiguous_format)
        copy_1115 = torch.ops.aten.copy.default(slice_11577, full_default);  slice_11577 = None
        slice_scatter_2710 = torch.ops.aten.slice_scatter.default(slice_scatter_2677, copy_1115, 1, 34, 35);  slice_scatter_2677 = copy_1115 = None
        add_278 = torch.ops.aten.add.Tensor(add_277, clamp_min_170)
        clamp_min_172 = torch.ops.aten.clamp_min.default(add_278, 1e-06)
        div_69 = torch.ops.aten.div.Tensor(add_277, clamp_min_172)
        sub_139 = torch.ops.aten.sub.Tensor(1.0, div_69)
        mul_489 = torch.ops.aten.mul.Tensor(sub_139, add_277)
        ge_145 = torch.ops.aten.ge.Scalar(mul_489, 1e-06);  mul_489 = None
        where_145 = torch.ops.aten.where.self(ge_145, add_1122, full_default_9);  ge_145 = add_1122 = None
        mul_1563 = torch.ops.aten.mul.Tensor(where_145, sub_139);  sub_139 = None
        mul_1564 = torch.ops.aten.mul.Tensor(where_145, add_277);  where_145 = add_277 = None
        neg_87 = torch.ops.aten.neg.default(mul_1564);  mul_1564 = None
        add_1123 = torch.ops.aten.add.Tensor(clone_269, neg_87);  clone_269 = neg_87 = None
        mul_1565 = torch.ops.aten.mul.Tensor(clone_265, exp_69);  clone_265 = exp_69 = None
        add_1124 = torch.ops.aten.add.Tensor(add_1118, mul_1565);  add_1118 = mul_1565 = None
        where_146 = torch.ops.aten.where.self(logical_and_29, add_1124, full_default_9);  logical_and_29 = add_1124 = None
        mul_1566 = torch.ops.aten.mul.Tensor(where_146, 0.02)
        slice_4571 = torch.ops.aten.slice.Tensor(primals_4, 1, 34, 35)
        mul_486 = torch.ops.aten.mul.Tensor(add_272, slice_4571);  add_272 = None
        mul_1567 = torch.ops.aten.mul.Tensor(mul_1566, mul_486);  mul_486 = None
        sub_136 = torch.ops.aten.sub.Tensor(div_68, 1.0)
        mul_1568 = torch.ops.aten.mul.Tensor(mul_1566, sub_136);  mul_1566 = None
        mul_1569 = torch.ops.aten.mul.Tensor(mul_1568, slice_4571);  mul_1568 = slice_4571 = None
        add_1125 = torch.ops.aten.add.Tensor(add_1119, mul_1569);  add_1119 = mul_1569 = None
        div_303 = torch.ops.aten.div.Tensor(div_69, clamp_min_172);  div_69 = None
        neg_88 = torch.ops.aten.neg.default(add_1123)
        mul_1570 = torch.ops.aten.mul.Tensor(neg_88, div_303);  neg_88 = div_303 = None
        div_304 = torch.ops.aten.div.Tensor(add_1123, clamp_min_172);  add_1123 = clamp_min_172 = None
        add_1126 = torch.ops.aten.add.Tensor(mul_1563, div_304);  mul_1563 = div_304 = None
        ge_147 = torch.ops.aten.ge.Scalar(add_278, 1e-06);  add_278 = None
        where_147 = torch.ops.aten.where.self(ge_147, mul_1570, full_default_9);  ge_147 = mul_1570 = None
        add_1127 = torch.ops.aten.add.Tensor(add_1126, where_147);  add_1126 = None
        add_1128 = torch.ops.aten.add.Tensor(clone_266, where_147);  clone_266 = where_147 = None
        mul_1571 = torch.ops.aten.mul.Tensor(add_1127, 0.25)
        add_1129 = torch.ops.aten.add.Tensor(clone_267, mul_1571);  clone_267 = mul_1571 = None
        sub_285 = torch.ops.aten.sub.Tensor(1, sigmoid_34)
        mul_1572 = torch.ops.aten.mul.Tensor(sigmoid_34, sub_285);  sigmoid_34 = sub_285 = None
        mul_1573 = torch.ops.aten.mul.Tensor(add_1129, mul_1572);  add_1129 = mul_1572 = None
        mul_1574 = torch.ops.aten.mul.Tensor(mul_1573, 2.0)
        add_1130 = torch.ops.aten.add.Tensor(add_1120, mul_1574);  add_1120 = mul_1574 = None
        mul_1575 = torch.ops.aten.mul.Tensor(mul_1573, 4.0);  mul_1573 = None
        add_1131 = torch.ops.aten.add.Tensor(add_1121, mul_1575);  add_1121 = mul_1575 = None
        where_148 = torch.ops.aten.where.self(ge_148, add_1130, full_default_9);  ge_148 = add_1130 = None
        mul_1576 = torch.ops.aten.mul.Tensor(where_148, 0.05)
        mul_1577 = torch.ops.aten.mul.Tensor(mul_1576, sub_136);  mul_1576 = sub_136 = None
        add_1132 = torch.ops.aten.add.Tensor(mul_1567, mul_1577);  mul_1567 = None
        add_1133 = torch.ops.aten.add.Tensor(add_1132, mul_1577);  add_1132 = mul_1577 = None
        mul_1579 = torch.ops.aten.mul.Tensor(where_148, 0.95);  where_148 = None
        add_1134 = torch.ops.aten.add.Tensor(clone_268, add_1133);  clone_268 = add_1133 = None
        mul_1580 = torch.ops.aten.mul.Tensor(add_1131, 0.05)
        add_1135 = torch.ops.aten.add.Tensor(add_1134, mul_1580);  add_1134 = mul_1580 = None
        mul_1581 = torch.ops.aten.mul.Tensor(add_1131, 0.95);  add_1131 = None
        convert_element_type_29 = torch.ops.prims.convert_element_type.default(add_1125, torch.bfloat16)
        mul_1582 = torch.ops.aten.mul.Tensor(convert_element_type_29, 0.05);  convert_element_type_29 = None
        mul_1583 = torch.ops.aten.mul.Tensor(add_1125, 0.95);  add_1125 = None
        div_306 = torch.ops.aten.div.Tensor(div_68, clamp_min_170);  div_68 = None
        neg_89 = torch.ops.aten.neg.default(add_1135)
        mul_1584 = torch.ops.aten.mul.Tensor(neg_89, div_306);  neg_89 = div_306 = None
        div_307 = torch.ops.aten.div.Tensor(add_1135, clamp_min_170);  add_1135 = clamp_min_170 = None
        add_1136 = torch.ops.aten.add.Tensor(add_1128, mul_1584);  add_1128 = mul_1584 = None
        slice_scatter_2713 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1582, 1, 34, 35);  mul_1582 = None
        add_1137 = torch.ops.aten.add.Tensor(add_1116, slice_scatter_2713);  add_1116 = slice_scatter_2713 = None
        slice_scatter_2716 = torch.ops.aten.slice_scatter.default(full_default_17, div_307, 1, 34, 35);  div_307 = None
        add_1138 = torch.ops.aten.add.Tensor(add_1117, slice_scatter_2716);  add_1117 = slice_scatter_2716 = None
        ge_149 = torch.ops.aten.ge.Scalar(exp_67, 1e-06)
        where_149 = torch.ops.aten.where.self(ge_149, add_1136, full_default_9);  ge_149 = add_1136 = None
        mul_1585 = torch.ops.aten.mul.Tensor(where_149, exp_67);  where_149 = None
        add_1139 = torch.ops.aten.add.Tensor(where_146, mul_1585);  where_146 = mul_1585 = None
        slice_11588 = torch.ops.aten.slice.Tensor(slice_scatter_2686, 1, 33, 34)
        clone_270 = torch.ops.aten.clone.default(slice_11588, memory_format = torch.contiguous_format)
        copy_1117 = torch.ops.aten.copy.default(slice_11588, full_default);  slice_11588 = None
        slice_scatter_2719 = torch.ops.aten.slice_scatter.default(slice_scatter_2686, copy_1117, 1, 33, 34);  slice_scatter_2686 = copy_1117 = None
        add_1140 = torch.ops.aten.add.Tensor(mul_1583, clone_270);  mul_1583 = clone_270 = None
        slice_11599 = torch.ops.aten.slice.Tensor(slice_scatter_2689, 1, 33, 34)
        clone_271 = torch.ops.aten.clone.default(slice_11599, memory_format = torch.contiguous_format)
        copy_1119 = torch.ops.aten.copy.default(slice_11599, full_default);  slice_11599 = None
        slice_scatter_2722 = torch.ops.aten.slice_scatter.default(slice_scatter_2689, copy_1119, 1, 33, 34);  slice_scatter_2689 = copy_1119 = None
        add_1141 = torch.ops.aten.add.Tensor(mul_1579, clone_271);  mul_1579 = clone_271 = None
        slice_11610 = torch.ops.aten.slice.Tensor(slice_scatter_2692, 1, 33, 34)
        clone_272 = torch.ops.aten.clone.default(slice_11610, memory_format = torch.contiguous_format)
        copy_1121 = torch.ops.aten.copy.default(slice_11610, full_default);  slice_11610 = None
        slice_scatter_2725 = torch.ops.aten.slice_scatter.default(slice_scatter_2692, copy_1121, 1, 33, 34);  slice_scatter_2692 = copy_1121 = None
        add_1142 = torch.ops.aten.add.Tensor(mul_1581, clone_272);  mul_1581 = clone_272 = None
        slice_11621 = torch.ops.aten.slice.Tensor(slice_scatter_2695, 1, 33, 34)
        clone_273 = torch.ops.aten.clone.default(slice_11621, memory_format = torch.contiguous_format)
        copy_1123 = torch.ops.aten.copy.default(slice_11621, full_default);  slice_11621 = None
        slice_scatter_2728 = torch.ops.aten.slice_scatter.default(slice_scatter_2695, copy_1123, 1, 33, 34);  slice_scatter_2695 = copy_1123 = None
        add_1143 = torch.ops.aten.add.Tensor(add_1127, clone_273);  add_1127 = clone_273 = None
        slice_11632 = torch.ops.aten.slice.Tensor(slice_scatter_2698, 1, 33, 34)
        clone_274 = torch.ops.aten.clone.default(slice_11632, memory_format = torch.contiguous_format)
        copy_1125 = torch.ops.aten.copy.default(slice_11632, full_default);  slice_11632 = None
        slice_scatter_2731 = torch.ops.aten.slice_scatter.default(slice_scatter_2698, copy_1125, 1, 33, 34);  slice_scatter_2698 = copy_1125 = None
        slice_11643 = torch.ops.aten.slice.Tensor(slice_scatter_2701, 1, 33, 34)
        clone_275 = torch.ops.aten.clone.default(slice_11643, memory_format = torch.contiguous_format)
        copy_1127 = torch.ops.aten.copy.default(slice_11643, full_default);  slice_11643 = None
        slice_scatter_2734 = torch.ops.aten.slice_scatter.default(slice_scatter_2701, copy_1127, 1, 33, 34);  slice_scatter_2701 = copy_1127 = None
        slice_11654 = torch.ops.aten.slice.Tensor(slice_scatter_2704, 1, 33, 34)
        clone_276 = torch.ops.aten.clone.default(slice_11654, memory_format = torch.contiguous_format)
        copy_1129 = torch.ops.aten.copy.default(slice_11654, full_default);  slice_11654 = None
        slice_scatter_2737 = torch.ops.aten.slice_scatter.default(slice_scatter_2704, copy_1129, 1, 33, 34);  slice_scatter_2704 = copy_1129 = None
        slice_11665 = torch.ops.aten.slice.Tensor(slice_scatter_2707, 1, 33, 34)
        clone_277 = torch.ops.aten.clone.default(slice_11665, memory_format = torch.contiguous_format)
        copy_1131 = torch.ops.aten.copy.default(slice_11665, full_default);  slice_11665 = None
        slice_scatter_2740 = torch.ops.aten.slice_scatter.default(slice_scatter_2707, copy_1131, 1, 33, 34);  slice_scatter_2707 = copy_1131 = None
        slice_11676 = torch.ops.aten.slice.Tensor(slice_scatter_2710, 1, 33, 34)
        clone_278 = torch.ops.aten.clone.default(slice_11676, memory_format = torch.contiguous_format)
        copy_1133 = torch.ops.aten.copy.default(slice_11676, full_default);  slice_11676 = None
        slice_scatter_2743 = torch.ops.aten.slice_scatter.default(slice_scatter_2710, copy_1133, 1, 33, 34);  slice_scatter_2710 = copy_1133 = None
        add_270 = torch.ops.aten.add.Tensor(add_269, clamp_min_165)
        clamp_min_167 = torch.ops.aten.clamp_min.default(add_270, 1e-06)
        div_67 = torch.ops.aten.div.Tensor(add_269, clamp_min_167)
        sub_135 = torch.ops.aten.sub.Tensor(1.0, div_67)
        mul_475 = torch.ops.aten.mul.Tensor(sub_135, add_269)
        ge_150 = torch.ops.aten.ge.Scalar(mul_475, 1e-06);  mul_475 = None
        where_150 = torch.ops.aten.where.self(ge_150, add_1143, full_default_9);  ge_150 = add_1143 = None
        mul_1586 = torch.ops.aten.mul.Tensor(where_150, sub_135);  sub_135 = None
        mul_1587 = torch.ops.aten.mul.Tensor(where_150, add_269);  where_150 = add_269 = None
        neg_90 = torch.ops.aten.neg.default(mul_1587);  mul_1587 = None
        add_1144 = torch.ops.aten.add.Tensor(clone_278, neg_90);  clone_278 = neg_90 = None
        mul_1588 = torch.ops.aten.mul.Tensor(clone_274, exp_67);  clone_274 = exp_67 = None
        add_1145 = torch.ops.aten.add.Tensor(add_1139, mul_1588);  add_1139 = mul_1588 = None
        where_151 = torch.ops.aten.where.self(logical_and_30, add_1145, full_default_9);  logical_and_30 = add_1145 = None
        mul_1589 = torch.ops.aten.mul.Tensor(where_151, 0.02)
        slice_4436 = torch.ops.aten.slice.Tensor(primals_4, 1, 33, 34)
        mul_472 = torch.ops.aten.mul.Tensor(add_264, slice_4436);  add_264 = None
        mul_1590 = torch.ops.aten.mul.Tensor(mul_1589, mul_472);  mul_472 = None
        sub_132 = torch.ops.aten.sub.Tensor(div_66, 1.0)
        mul_1591 = torch.ops.aten.mul.Tensor(mul_1589, sub_132);  mul_1589 = None
        mul_1592 = torch.ops.aten.mul.Tensor(mul_1591, slice_4436);  mul_1591 = slice_4436 = None
        add_1146 = torch.ops.aten.add.Tensor(add_1140, mul_1592);  add_1140 = mul_1592 = None
        div_309 = torch.ops.aten.div.Tensor(div_67, clamp_min_167);  div_67 = None
        neg_91 = torch.ops.aten.neg.default(add_1144)
        mul_1593 = torch.ops.aten.mul.Tensor(neg_91, div_309);  neg_91 = div_309 = None
        div_310 = torch.ops.aten.div.Tensor(add_1144, clamp_min_167);  add_1144 = clamp_min_167 = None
        add_1147 = torch.ops.aten.add.Tensor(mul_1586, div_310);  mul_1586 = div_310 = None
        ge_152 = torch.ops.aten.ge.Scalar(add_270, 1e-06);  add_270 = None
        where_152 = torch.ops.aten.where.self(ge_152, mul_1593, full_default_9);  ge_152 = mul_1593 = None
        add_1148 = torch.ops.aten.add.Tensor(add_1147, where_152);  add_1147 = None
        add_1149 = torch.ops.aten.add.Tensor(clone_275, where_152);  clone_275 = where_152 = None
        mul_1594 = torch.ops.aten.mul.Tensor(add_1148, 0.25)
        add_1150 = torch.ops.aten.add.Tensor(clone_276, mul_1594);  clone_276 = mul_1594 = None
        sub_286 = torch.ops.aten.sub.Tensor(1, sigmoid_33)
        mul_1595 = torch.ops.aten.mul.Tensor(sigmoid_33, sub_286);  sigmoid_33 = sub_286 = None
        mul_1596 = torch.ops.aten.mul.Tensor(add_1150, mul_1595);  add_1150 = mul_1595 = None
        mul_1597 = torch.ops.aten.mul.Tensor(mul_1596, 2.0)
        add_1151 = torch.ops.aten.add.Tensor(add_1141, mul_1597);  add_1141 = mul_1597 = None
        mul_1598 = torch.ops.aten.mul.Tensor(mul_1596, 4.0);  mul_1596 = None
        add_1152 = torch.ops.aten.add.Tensor(add_1142, mul_1598);  add_1142 = mul_1598 = None
        where_153 = torch.ops.aten.where.self(ge_153, add_1151, full_default_9);  ge_153 = add_1151 = None
        mul_1599 = torch.ops.aten.mul.Tensor(where_153, 0.05)
        mul_1600 = torch.ops.aten.mul.Tensor(mul_1599, sub_132);  mul_1599 = sub_132 = None
        add_1153 = torch.ops.aten.add.Tensor(mul_1590, mul_1600);  mul_1590 = None
        add_1154 = torch.ops.aten.add.Tensor(add_1153, mul_1600);  add_1153 = mul_1600 = None
        mul_1602 = torch.ops.aten.mul.Tensor(where_153, 0.95);  where_153 = None
        add_1155 = torch.ops.aten.add.Tensor(clone_277, add_1154);  clone_277 = add_1154 = None
        mul_1603 = torch.ops.aten.mul.Tensor(add_1152, 0.05)
        add_1156 = torch.ops.aten.add.Tensor(add_1155, mul_1603);  add_1155 = mul_1603 = None
        mul_1604 = torch.ops.aten.mul.Tensor(add_1152, 0.95);  add_1152 = None
        convert_element_type_30 = torch.ops.prims.convert_element_type.default(add_1146, torch.bfloat16)
        mul_1605 = torch.ops.aten.mul.Tensor(convert_element_type_30, 0.05);  convert_element_type_30 = None
        mul_1606 = torch.ops.aten.mul.Tensor(add_1146, 0.95);  add_1146 = None
        div_312 = torch.ops.aten.div.Tensor(div_66, clamp_min_165);  div_66 = None
        neg_92 = torch.ops.aten.neg.default(add_1156)
        mul_1607 = torch.ops.aten.mul.Tensor(neg_92, div_312);  neg_92 = div_312 = None
        div_313 = torch.ops.aten.div.Tensor(add_1156, clamp_min_165);  add_1156 = clamp_min_165 = None
        add_1157 = torch.ops.aten.add.Tensor(add_1149, mul_1607);  add_1149 = mul_1607 = None
        slice_scatter_2746 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1605, 1, 33, 34);  mul_1605 = None
        add_1158 = torch.ops.aten.add.Tensor(add_1137, slice_scatter_2746);  add_1137 = slice_scatter_2746 = None
        slice_scatter_2749 = torch.ops.aten.slice_scatter.default(full_default_17, div_313, 1, 33, 34);  div_313 = None
        add_1159 = torch.ops.aten.add.Tensor(add_1138, slice_scatter_2749);  add_1138 = slice_scatter_2749 = None
        ge_154 = torch.ops.aten.ge.Scalar(exp_65, 1e-06)
        where_154 = torch.ops.aten.where.self(ge_154, add_1157, full_default_9);  ge_154 = add_1157 = None
        mul_1608 = torch.ops.aten.mul.Tensor(where_154, exp_65);  where_154 = None
        add_1160 = torch.ops.aten.add.Tensor(where_151, mul_1608);  where_151 = mul_1608 = None
        slice_11687 = torch.ops.aten.slice.Tensor(slice_scatter_2719, 1, 32, 33)
        clone_279 = torch.ops.aten.clone.default(slice_11687, memory_format = torch.contiguous_format)
        copy_1135 = torch.ops.aten.copy.default(slice_11687, full_default);  slice_11687 = None
        slice_scatter_2752 = torch.ops.aten.slice_scatter.default(slice_scatter_2719, copy_1135, 1, 32, 33);  slice_scatter_2719 = copy_1135 = None
        add_1161 = torch.ops.aten.add.Tensor(mul_1606, clone_279);  mul_1606 = clone_279 = None
        slice_11698 = torch.ops.aten.slice.Tensor(slice_scatter_2722, 1, 32, 33)
        clone_280 = torch.ops.aten.clone.default(slice_11698, memory_format = torch.contiguous_format)
        copy_1137 = torch.ops.aten.copy.default(slice_11698, full_default);  slice_11698 = None
        slice_scatter_2755 = torch.ops.aten.slice_scatter.default(slice_scatter_2722, copy_1137, 1, 32, 33);  slice_scatter_2722 = copy_1137 = None
        add_1162 = torch.ops.aten.add.Tensor(mul_1602, clone_280);  mul_1602 = clone_280 = None
        slice_11709 = torch.ops.aten.slice.Tensor(slice_scatter_2725, 1, 32, 33)
        clone_281 = torch.ops.aten.clone.default(slice_11709, memory_format = torch.contiguous_format)
        copy_1139 = torch.ops.aten.copy.default(slice_11709, full_default);  slice_11709 = None
        slice_scatter_2758 = torch.ops.aten.slice_scatter.default(slice_scatter_2725, copy_1139, 1, 32, 33);  slice_scatter_2725 = copy_1139 = None
        add_1163 = torch.ops.aten.add.Tensor(mul_1604, clone_281);  mul_1604 = clone_281 = None
        slice_11720 = torch.ops.aten.slice.Tensor(slice_scatter_2728, 1, 32, 33)
        clone_282 = torch.ops.aten.clone.default(slice_11720, memory_format = torch.contiguous_format)
        copy_1141 = torch.ops.aten.copy.default(slice_11720, full_default);  slice_11720 = None
        slice_scatter_2761 = torch.ops.aten.slice_scatter.default(slice_scatter_2728, copy_1141, 1, 32, 33);  slice_scatter_2728 = copy_1141 = None
        add_1164 = torch.ops.aten.add.Tensor(add_1148, clone_282);  add_1148 = clone_282 = None
        slice_11731 = torch.ops.aten.slice.Tensor(slice_scatter_2731, 1, 32, 33)
        clone_283 = torch.ops.aten.clone.default(slice_11731, memory_format = torch.contiguous_format)
        copy_1143 = torch.ops.aten.copy.default(slice_11731, full_default);  slice_11731 = None
        slice_scatter_2764 = torch.ops.aten.slice_scatter.default(slice_scatter_2731, copy_1143, 1, 32, 33);  slice_scatter_2731 = copy_1143 = None
        slice_11742 = torch.ops.aten.slice.Tensor(slice_scatter_2734, 1, 32, 33)
        clone_284 = torch.ops.aten.clone.default(slice_11742, memory_format = torch.contiguous_format)
        copy_1145 = torch.ops.aten.copy.default(slice_11742, full_default);  slice_11742 = None
        slice_scatter_2767 = torch.ops.aten.slice_scatter.default(slice_scatter_2734, copy_1145, 1, 32, 33);  slice_scatter_2734 = copy_1145 = None
        slice_11753 = torch.ops.aten.slice.Tensor(slice_scatter_2737, 1, 32, 33)
        clone_285 = torch.ops.aten.clone.default(slice_11753, memory_format = torch.contiguous_format)
        copy_1147 = torch.ops.aten.copy.default(slice_11753, full_default);  slice_11753 = None
        slice_scatter_2770 = torch.ops.aten.slice_scatter.default(slice_scatter_2737, copy_1147, 1, 32, 33);  slice_scatter_2737 = copy_1147 = None
        slice_11764 = torch.ops.aten.slice.Tensor(slice_scatter_2740, 1, 32, 33)
        clone_286 = torch.ops.aten.clone.default(slice_11764, memory_format = torch.contiguous_format)
        copy_1149 = torch.ops.aten.copy.default(slice_11764, full_default);  slice_11764 = None
        slice_scatter_2773 = torch.ops.aten.slice_scatter.default(slice_scatter_2740, copy_1149, 1, 32, 33);  slice_scatter_2740 = copy_1149 = None
        slice_11775 = torch.ops.aten.slice.Tensor(slice_scatter_2743, 1, 32, 33)
        clone_287 = torch.ops.aten.clone.default(slice_11775, memory_format = torch.contiguous_format)
        copy_1151 = torch.ops.aten.copy.default(slice_11775, full_default);  slice_11775 = None
        slice_scatter_2776 = torch.ops.aten.slice_scatter.default(slice_scatter_2743, copy_1151, 1, 32, 33);  slice_scatter_2743 = copy_1151 = None
        add_262 = torch.ops.aten.add.Tensor(add_261, clamp_min_160)
        clamp_min_162 = torch.ops.aten.clamp_min.default(add_262, 1e-06)
        div_65 = torch.ops.aten.div.Tensor(add_261, clamp_min_162)
        sub_131 = torch.ops.aten.sub.Tensor(1.0, div_65)
        mul_461 = torch.ops.aten.mul.Tensor(sub_131, add_261)
        ge_155 = torch.ops.aten.ge.Scalar(mul_461, 1e-06);  mul_461 = None
        where_155 = torch.ops.aten.where.self(ge_155, add_1164, full_default_9);  ge_155 = add_1164 = None
        mul_1609 = torch.ops.aten.mul.Tensor(where_155, sub_131);  sub_131 = None
        mul_1610 = torch.ops.aten.mul.Tensor(where_155, add_261);  where_155 = add_261 = None
        neg_93 = torch.ops.aten.neg.default(mul_1610);  mul_1610 = None
        add_1165 = torch.ops.aten.add.Tensor(clone_287, neg_93);  clone_287 = neg_93 = None
        mul_1611 = torch.ops.aten.mul.Tensor(clone_283, exp_65);  clone_283 = exp_65 = None
        add_1166 = torch.ops.aten.add.Tensor(add_1160, mul_1611);  add_1160 = mul_1611 = None
        where_156 = torch.ops.aten.where.self(logical_and_31, add_1166, full_default_9);  logical_and_31 = add_1166 = None
        mul_1612 = torch.ops.aten.mul.Tensor(where_156, 0.02)
        slice_4301 = torch.ops.aten.slice.Tensor(primals_4, 1, 32, 33)
        mul_458 = torch.ops.aten.mul.Tensor(add_256, slice_4301);  add_256 = None
        mul_1613 = torch.ops.aten.mul.Tensor(mul_1612, mul_458);  mul_458 = None
        sub_128 = torch.ops.aten.sub.Tensor(div_64, 1.0)
        mul_1614 = torch.ops.aten.mul.Tensor(mul_1612, sub_128);  mul_1612 = None
        mul_1615 = torch.ops.aten.mul.Tensor(mul_1614, slice_4301);  mul_1614 = slice_4301 = None
        add_1167 = torch.ops.aten.add.Tensor(add_1161, mul_1615);  add_1161 = mul_1615 = None
        div_315 = torch.ops.aten.div.Tensor(div_65, clamp_min_162);  div_65 = None
        neg_94 = torch.ops.aten.neg.default(add_1165)
        mul_1616 = torch.ops.aten.mul.Tensor(neg_94, div_315);  neg_94 = div_315 = None
        div_316 = torch.ops.aten.div.Tensor(add_1165, clamp_min_162);  add_1165 = clamp_min_162 = None
        add_1168 = torch.ops.aten.add.Tensor(mul_1609, div_316);  mul_1609 = div_316 = None
        ge_157 = torch.ops.aten.ge.Scalar(add_262, 1e-06);  add_262 = None
        where_157 = torch.ops.aten.where.self(ge_157, mul_1616, full_default_9);  ge_157 = mul_1616 = None
        add_1169 = torch.ops.aten.add.Tensor(add_1168, where_157);  add_1168 = None
        add_1170 = torch.ops.aten.add.Tensor(clone_284, where_157);  clone_284 = where_157 = None
        mul_1617 = torch.ops.aten.mul.Tensor(add_1169, 0.25)
        add_1171 = torch.ops.aten.add.Tensor(clone_285, mul_1617);  clone_285 = mul_1617 = None
        sub_287 = torch.ops.aten.sub.Tensor(1, sigmoid_32)
        mul_1618 = torch.ops.aten.mul.Tensor(sigmoid_32, sub_287);  sigmoid_32 = sub_287 = None
        mul_1619 = torch.ops.aten.mul.Tensor(add_1171, mul_1618);  add_1171 = mul_1618 = None
        mul_1620 = torch.ops.aten.mul.Tensor(mul_1619, 2.0)
        add_1172 = torch.ops.aten.add.Tensor(add_1162, mul_1620);  add_1162 = mul_1620 = None
        mul_1621 = torch.ops.aten.mul.Tensor(mul_1619, 4.0);  mul_1619 = None
        add_1173 = torch.ops.aten.add.Tensor(add_1163, mul_1621);  add_1163 = mul_1621 = None
        where_158 = torch.ops.aten.where.self(ge_158, add_1172, full_default_9);  ge_158 = add_1172 = None
        mul_1622 = torch.ops.aten.mul.Tensor(where_158, 0.05)
        mul_1623 = torch.ops.aten.mul.Tensor(mul_1622, sub_128);  mul_1622 = sub_128 = None
        add_1174 = torch.ops.aten.add.Tensor(mul_1613, mul_1623);  mul_1613 = None
        add_1175 = torch.ops.aten.add.Tensor(add_1174, mul_1623);  add_1174 = mul_1623 = None
        mul_1625 = torch.ops.aten.mul.Tensor(where_158, 0.95);  where_158 = None
        add_1176 = torch.ops.aten.add.Tensor(clone_286, add_1175);  clone_286 = add_1175 = None
        mul_1626 = torch.ops.aten.mul.Tensor(add_1173, 0.05)
        add_1177 = torch.ops.aten.add.Tensor(add_1176, mul_1626);  add_1176 = mul_1626 = None
        mul_1627 = torch.ops.aten.mul.Tensor(add_1173, 0.95);  add_1173 = None
        convert_element_type_31 = torch.ops.prims.convert_element_type.default(add_1167, torch.bfloat16)
        mul_1628 = torch.ops.aten.mul.Tensor(convert_element_type_31, 0.05);  convert_element_type_31 = None
        mul_1629 = torch.ops.aten.mul.Tensor(add_1167, 0.95);  add_1167 = None
        div_318 = torch.ops.aten.div.Tensor(div_64, clamp_min_160);  div_64 = None
        neg_95 = torch.ops.aten.neg.default(add_1177)
        mul_1630 = torch.ops.aten.mul.Tensor(neg_95, div_318);  neg_95 = div_318 = None
        div_319 = torch.ops.aten.div.Tensor(add_1177, clamp_min_160);  add_1177 = clamp_min_160 = None
        add_1178 = torch.ops.aten.add.Tensor(add_1170, mul_1630);  add_1170 = mul_1630 = None
        slice_scatter_2779 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1628, 1, 32, 33);  mul_1628 = None
        add_1179 = torch.ops.aten.add.Tensor(add_1158, slice_scatter_2779);  add_1158 = slice_scatter_2779 = None
        slice_scatter_2782 = torch.ops.aten.slice_scatter.default(full_default_17, div_319, 1, 32, 33);  div_319 = None
        add_1180 = torch.ops.aten.add.Tensor(add_1159, slice_scatter_2782);  add_1159 = slice_scatter_2782 = None
        ge_159 = torch.ops.aten.ge.Scalar(exp_63, 1e-06)
        where_159 = torch.ops.aten.where.self(ge_159, add_1178, full_default_9);  ge_159 = add_1178 = None
        mul_1631 = torch.ops.aten.mul.Tensor(where_159, exp_63);  where_159 = None
        add_1181 = torch.ops.aten.add.Tensor(where_156, mul_1631);  where_156 = mul_1631 = None
        slice_11786 = torch.ops.aten.slice.Tensor(slice_scatter_2752, 1, 31, 32)
        clone_288 = torch.ops.aten.clone.default(slice_11786, memory_format = torch.contiguous_format)
        copy_1153 = torch.ops.aten.copy.default(slice_11786, full_default);  slice_11786 = None
        slice_scatter_2785 = torch.ops.aten.slice_scatter.default(slice_scatter_2752, copy_1153, 1, 31, 32);  slice_scatter_2752 = copy_1153 = None
        add_1182 = torch.ops.aten.add.Tensor(mul_1629, clone_288);  mul_1629 = clone_288 = None
        slice_11797 = torch.ops.aten.slice.Tensor(slice_scatter_2755, 1, 31, 32)
        clone_289 = torch.ops.aten.clone.default(slice_11797, memory_format = torch.contiguous_format)
        copy_1155 = torch.ops.aten.copy.default(slice_11797, full_default);  slice_11797 = None
        slice_scatter_2788 = torch.ops.aten.slice_scatter.default(slice_scatter_2755, copy_1155, 1, 31, 32);  slice_scatter_2755 = copy_1155 = None
        add_1183 = torch.ops.aten.add.Tensor(mul_1625, clone_289);  mul_1625 = clone_289 = None
        slice_11808 = torch.ops.aten.slice.Tensor(slice_scatter_2758, 1, 31, 32)
        clone_290 = torch.ops.aten.clone.default(slice_11808, memory_format = torch.contiguous_format)
        copy_1157 = torch.ops.aten.copy.default(slice_11808, full_default);  slice_11808 = None
        slice_scatter_2791 = torch.ops.aten.slice_scatter.default(slice_scatter_2758, copy_1157, 1, 31, 32);  slice_scatter_2758 = copy_1157 = None
        add_1184 = torch.ops.aten.add.Tensor(mul_1627, clone_290);  mul_1627 = clone_290 = None
        slice_11819 = torch.ops.aten.slice.Tensor(slice_scatter_2761, 1, 31, 32)
        clone_291 = torch.ops.aten.clone.default(slice_11819, memory_format = torch.contiguous_format)
        copy_1159 = torch.ops.aten.copy.default(slice_11819, full_default);  slice_11819 = None
        slice_scatter_2794 = torch.ops.aten.slice_scatter.default(slice_scatter_2761, copy_1159, 1, 31, 32);  slice_scatter_2761 = copy_1159 = None
        add_1185 = torch.ops.aten.add.Tensor(add_1169, clone_291);  add_1169 = clone_291 = None
        slice_11830 = torch.ops.aten.slice.Tensor(slice_scatter_2764, 1, 31, 32)
        clone_292 = torch.ops.aten.clone.default(slice_11830, memory_format = torch.contiguous_format)
        copy_1161 = torch.ops.aten.copy.default(slice_11830, full_default);  slice_11830 = None
        slice_scatter_2797 = torch.ops.aten.slice_scatter.default(slice_scatter_2764, copy_1161, 1, 31, 32);  slice_scatter_2764 = copy_1161 = None
        slice_11841 = torch.ops.aten.slice.Tensor(slice_scatter_2767, 1, 31, 32)
        clone_293 = torch.ops.aten.clone.default(slice_11841, memory_format = torch.contiguous_format)
        copy_1163 = torch.ops.aten.copy.default(slice_11841, full_default);  slice_11841 = None
        slice_scatter_2800 = torch.ops.aten.slice_scatter.default(slice_scatter_2767, copy_1163, 1, 31, 32);  slice_scatter_2767 = copy_1163 = None
        slice_11852 = torch.ops.aten.slice.Tensor(slice_scatter_2770, 1, 31, 32)
        clone_294 = torch.ops.aten.clone.default(slice_11852, memory_format = torch.contiguous_format)
        copy_1165 = torch.ops.aten.copy.default(slice_11852, full_default);  slice_11852 = None
        slice_scatter_2803 = torch.ops.aten.slice_scatter.default(slice_scatter_2770, copy_1165, 1, 31, 32);  slice_scatter_2770 = copy_1165 = None
        slice_11863 = torch.ops.aten.slice.Tensor(slice_scatter_2773, 1, 31, 32)
        clone_295 = torch.ops.aten.clone.default(slice_11863, memory_format = torch.contiguous_format)
        copy_1167 = torch.ops.aten.copy.default(slice_11863, full_default);  slice_11863 = None
        slice_scatter_2806 = torch.ops.aten.slice_scatter.default(slice_scatter_2773, copy_1167, 1, 31, 32);  slice_scatter_2773 = copy_1167 = None
        slice_11874 = torch.ops.aten.slice.Tensor(slice_scatter_2776, 1, 31, 32)
        clone_296 = torch.ops.aten.clone.default(slice_11874, memory_format = torch.contiguous_format)
        copy_1169 = torch.ops.aten.copy.default(slice_11874, full_default);  slice_11874 = None
        slice_scatter_2809 = torch.ops.aten.slice_scatter.default(slice_scatter_2776, copy_1169, 1, 31, 32);  slice_scatter_2776 = copy_1169 = None
        add_254 = torch.ops.aten.add.Tensor(add_253, clamp_min_155)
        clamp_min_157 = torch.ops.aten.clamp_min.default(add_254, 1e-06)
        div_63 = torch.ops.aten.div.Tensor(add_253, clamp_min_157)
        sub_127 = torch.ops.aten.sub.Tensor(1.0, div_63)
        mul_447 = torch.ops.aten.mul.Tensor(sub_127, add_253)
        ge_160 = torch.ops.aten.ge.Scalar(mul_447, 1e-06);  mul_447 = None
        where_160 = torch.ops.aten.where.self(ge_160, add_1185, full_default_9);  ge_160 = add_1185 = None
        mul_1632 = torch.ops.aten.mul.Tensor(where_160, sub_127);  sub_127 = None
        mul_1633 = torch.ops.aten.mul.Tensor(where_160, add_253);  where_160 = add_253 = None
        neg_96 = torch.ops.aten.neg.default(mul_1633);  mul_1633 = None
        add_1186 = torch.ops.aten.add.Tensor(clone_296, neg_96);  clone_296 = neg_96 = None
        mul_1634 = torch.ops.aten.mul.Tensor(clone_292, exp_63);  clone_292 = exp_63 = None
        add_1187 = torch.ops.aten.add.Tensor(add_1181, mul_1634);  add_1181 = mul_1634 = None
        where_161 = torch.ops.aten.where.self(logical_and_32, add_1187, full_default_9);  logical_and_32 = add_1187 = None
        mul_1635 = torch.ops.aten.mul.Tensor(where_161, 0.02)
        slice_4166 = torch.ops.aten.slice.Tensor(primals_4, 1, 31, 32)
        mul_444 = torch.ops.aten.mul.Tensor(add_248, slice_4166);  add_248 = None
        mul_1636 = torch.ops.aten.mul.Tensor(mul_1635, mul_444);  mul_444 = None
        sub_124 = torch.ops.aten.sub.Tensor(div_62, 1.0)
        mul_1637 = torch.ops.aten.mul.Tensor(mul_1635, sub_124);  mul_1635 = None
        mul_1638 = torch.ops.aten.mul.Tensor(mul_1637, slice_4166);  mul_1637 = slice_4166 = None
        add_1188 = torch.ops.aten.add.Tensor(add_1182, mul_1638);  add_1182 = mul_1638 = None
        div_321 = torch.ops.aten.div.Tensor(div_63, clamp_min_157);  div_63 = None
        neg_97 = torch.ops.aten.neg.default(add_1186)
        mul_1639 = torch.ops.aten.mul.Tensor(neg_97, div_321);  neg_97 = div_321 = None
        div_322 = torch.ops.aten.div.Tensor(add_1186, clamp_min_157);  add_1186 = clamp_min_157 = None
        add_1189 = torch.ops.aten.add.Tensor(mul_1632, div_322);  mul_1632 = div_322 = None
        ge_162 = torch.ops.aten.ge.Scalar(add_254, 1e-06);  add_254 = None
        where_162 = torch.ops.aten.where.self(ge_162, mul_1639, full_default_9);  ge_162 = mul_1639 = None
        add_1190 = torch.ops.aten.add.Tensor(add_1189, where_162);  add_1189 = None
        add_1191 = torch.ops.aten.add.Tensor(clone_293, where_162);  clone_293 = where_162 = None
        mul_1640 = torch.ops.aten.mul.Tensor(add_1190, 0.25)
        add_1192 = torch.ops.aten.add.Tensor(clone_294, mul_1640);  clone_294 = mul_1640 = None
        sub_288 = torch.ops.aten.sub.Tensor(1, sigmoid_31)
        mul_1641 = torch.ops.aten.mul.Tensor(sigmoid_31, sub_288);  sigmoid_31 = sub_288 = None
        mul_1642 = torch.ops.aten.mul.Tensor(add_1192, mul_1641);  add_1192 = mul_1641 = None
        mul_1643 = torch.ops.aten.mul.Tensor(mul_1642, 2.0)
        add_1193 = torch.ops.aten.add.Tensor(add_1183, mul_1643);  add_1183 = mul_1643 = None
        mul_1644 = torch.ops.aten.mul.Tensor(mul_1642, 4.0);  mul_1642 = None
        add_1194 = torch.ops.aten.add.Tensor(add_1184, mul_1644);  add_1184 = mul_1644 = None
        where_163 = torch.ops.aten.where.self(ge_163, add_1193, full_default_9);  ge_163 = add_1193 = None
        mul_1645 = torch.ops.aten.mul.Tensor(where_163, 0.05)
        mul_1646 = torch.ops.aten.mul.Tensor(mul_1645, sub_124);  mul_1645 = sub_124 = None
        add_1195 = torch.ops.aten.add.Tensor(mul_1636, mul_1646);  mul_1636 = None
        add_1196 = torch.ops.aten.add.Tensor(add_1195, mul_1646);  add_1195 = mul_1646 = None
        mul_1648 = torch.ops.aten.mul.Tensor(where_163, 0.95);  where_163 = None
        add_1197 = torch.ops.aten.add.Tensor(clone_295, add_1196);  clone_295 = add_1196 = None
        mul_1649 = torch.ops.aten.mul.Tensor(add_1194, 0.05)
        add_1198 = torch.ops.aten.add.Tensor(add_1197, mul_1649);  add_1197 = mul_1649 = None
        mul_1650 = torch.ops.aten.mul.Tensor(add_1194, 0.95);  add_1194 = None
        convert_element_type_32 = torch.ops.prims.convert_element_type.default(add_1188, torch.bfloat16)
        mul_1651 = torch.ops.aten.mul.Tensor(convert_element_type_32, 0.05);  convert_element_type_32 = None
        mul_1652 = torch.ops.aten.mul.Tensor(add_1188, 0.95);  add_1188 = None
        div_324 = torch.ops.aten.div.Tensor(div_62, clamp_min_155);  div_62 = None
        neg_98 = torch.ops.aten.neg.default(add_1198)
        mul_1653 = torch.ops.aten.mul.Tensor(neg_98, div_324);  neg_98 = div_324 = None
        div_325 = torch.ops.aten.div.Tensor(add_1198, clamp_min_155);  add_1198 = clamp_min_155 = None
        add_1199 = torch.ops.aten.add.Tensor(add_1191, mul_1653);  add_1191 = mul_1653 = None
        slice_scatter_2812 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1651, 1, 31, 32);  mul_1651 = None
        add_1200 = torch.ops.aten.add.Tensor(add_1179, slice_scatter_2812);  add_1179 = slice_scatter_2812 = None
        slice_scatter_2815 = torch.ops.aten.slice_scatter.default(full_default_17, div_325, 1, 31, 32);  div_325 = None
        add_1201 = torch.ops.aten.add.Tensor(add_1180, slice_scatter_2815);  add_1180 = slice_scatter_2815 = None
        ge_164 = torch.ops.aten.ge.Scalar(exp_61, 1e-06)
        where_164 = torch.ops.aten.where.self(ge_164, add_1199, full_default_9);  ge_164 = add_1199 = None
        mul_1654 = torch.ops.aten.mul.Tensor(where_164, exp_61);  where_164 = None
        add_1202 = torch.ops.aten.add.Tensor(where_161, mul_1654);  where_161 = mul_1654 = None
        slice_11885 = torch.ops.aten.slice.Tensor(slice_scatter_2785, 1, 30, 31)
        clone_297 = torch.ops.aten.clone.default(slice_11885, memory_format = torch.contiguous_format)
        copy_1171 = torch.ops.aten.copy.default(slice_11885, full_default);  slice_11885 = None
        slice_scatter_2818 = torch.ops.aten.slice_scatter.default(slice_scatter_2785, copy_1171, 1, 30, 31);  slice_scatter_2785 = copy_1171 = None
        add_1203 = torch.ops.aten.add.Tensor(mul_1652, clone_297);  mul_1652 = clone_297 = None
        slice_11896 = torch.ops.aten.slice.Tensor(slice_scatter_2788, 1, 30, 31)
        clone_298 = torch.ops.aten.clone.default(slice_11896, memory_format = torch.contiguous_format)
        copy_1173 = torch.ops.aten.copy.default(slice_11896, full_default);  slice_11896 = None
        slice_scatter_2821 = torch.ops.aten.slice_scatter.default(slice_scatter_2788, copy_1173, 1, 30, 31);  slice_scatter_2788 = copy_1173 = None
        add_1204 = torch.ops.aten.add.Tensor(mul_1648, clone_298);  mul_1648 = clone_298 = None
        slice_11907 = torch.ops.aten.slice.Tensor(slice_scatter_2791, 1, 30, 31)
        clone_299 = torch.ops.aten.clone.default(slice_11907, memory_format = torch.contiguous_format)
        copy_1175 = torch.ops.aten.copy.default(slice_11907, full_default);  slice_11907 = None
        slice_scatter_2824 = torch.ops.aten.slice_scatter.default(slice_scatter_2791, copy_1175, 1, 30, 31);  slice_scatter_2791 = copy_1175 = None
        add_1205 = torch.ops.aten.add.Tensor(mul_1650, clone_299);  mul_1650 = clone_299 = None
        slice_11918 = torch.ops.aten.slice.Tensor(slice_scatter_2794, 1, 30, 31)
        clone_300 = torch.ops.aten.clone.default(slice_11918, memory_format = torch.contiguous_format)
        copy_1177 = torch.ops.aten.copy.default(slice_11918, full_default);  slice_11918 = None
        slice_scatter_2827 = torch.ops.aten.slice_scatter.default(slice_scatter_2794, copy_1177, 1, 30, 31);  slice_scatter_2794 = copy_1177 = None
        add_1206 = torch.ops.aten.add.Tensor(add_1190, clone_300);  add_1190 = clone_300 = None
        slice_11929 = torch.ops.aten.slice.Tensor(slice_scatter_2797, 1, 30, 31)
        clone_301 = torch.ops.aten.clone.default(slice_11929, memory_format = torch.contiguous_format)
        copy_1179 = torch.ops.aten.copy.default(slice_11929, full_default);  slice_11929 = None
        slice_scatter_2830 = torch.ops.aten.slice_scatter.default(slice_scatter_2797, copy_1179, 1, 30, 31);  slice_scatter_2797 = copy_1179 = None
        slice_11940 = torch.ops.aten.slice.Tensor(slice_scatter_2800, 1, 30, 31)
        clone_302 = torch.ops.aten.clone.default(slice_11940, memory_format = torch.contiguous_format)
        copy_1181 = torch.ops.aten.copy.default(slice_11940, full_default);  slice_11940 = None
        slice_scatter_2833 = torch.ops.aten.slice_scatter.default(slice_scatter_2800, copy_1181, 1, 30, 31);  slice_scatter_2800 = copy_1181 = None
        slice_11951 = torch.ops.aten.slice.Tensor(slice_scatter_2803, 1, 30, 31)
        clone_303 = torch.ops.aten.clone.default(slice_11951, memory_format = torch.contiguous_format)
        copy_1183 = torch.ops.aten.copy.default(slice_11951, full_default);  slice_11951 = None
        slice_scatter_2836 = torch.ops.aten.slice_scatter.default(slice_scatter_2803, copy_1183, 1, 30, 31);  slice_scatter_2803 = copy_1183 = None
        slice_11962 = torch.ops.aten.slice.Tensor(slice_scatter_2806, 1, 30, 31)
        clone_304 = torch.ops.aten.clone.default(slice_11962, memory_format = torch.contiguous_format)
        copy_1185 = torch.ops.aten.copy.default(slice_11962, full_default);  slice_11962 = None
        slice_scatter_2839 = torch.ops.aten.slice_scatter.default(slice_scatter_2806, copy_1185, 1, 30, 31);  slice_scatter_2806 = copy_1185 = None
        slice_11973 = torch.ops.aten.slice.Tensor(slice_scatter_2809, 1, 30, 31)
        clone_305 = torch.ops.aten.clone.default(slice_11973, memory_format = torch.contiguous_format)
        copy_1187 = torch.ops.aten.copy.default(slice_11973, full_default);  slice_11973 = None
        slice_scatter_2842 = torch.ops.aten.slice_scatter.default(slice_scatter_2809, copy_1187, 1, 30, 31);  slice_scatter_2809 = copy_1187 = None
        add_246 = torch.ops.aten.add.Tensor(add_245, clamp_min_150)
        clamp_min_152 = torch.ops.aten.clamp_min.default(add_246, 1e-06)
        div_61 = torch.ops.aten.div.Tensor(add_245, clamp_min_152)
        sub_123 = torch.ops.aten.sub.Tensor(1.0, div_61)
        mul_433 = torch.ops.aten.mul.Tensor(sub_123, add_245)
        ge_165 = torch.ops.aten.ge.Scalar(mul_433, 1e-06);  mul_433 = None
        where_165 = torch.ops.aten.where.self(ge_165, add_1206, full_default_9);  ge_165 = add_1206 = None
        mul_1655 = torch.ops.aten.mul.Tensor(where_165, sub_123);  sub_123 = None
        mul_1656 = torch.ops.aten.mul.Tensor(where_165, add_245);  where_165 = add_245 = None
        neg_99 = torch.ops.aten.neg.default(mul_1656);  mul_1656 = None
        add_1207 = torch.ops.aten.add.Tensor(clone_305, neg_99);  clone_305 = neg_99 = None
        mul_1657 = torch.ops.aten.mul.Tensor(clone_301, exp_61);  clone_301 = exp_61 = None
        add_1208 = torch.ops.aten.add.Tensor(add_1202, mul_1657);  add_1202 = mul_1657 = None
        where_166 = torch.ops.aten.where.self(logical_and_33, add_1208, full_default_9);  logical_and_33 = add_1208 = None
        mul_1658 = torch.ops.aten.mul.Tensor(where_166, 0.02)
        slice_4031 = torch.ops.aten.slice.Tensor(primals_4, 1, 30, 31)
        mul_430 = torch.ops.aten.mul.Tensor(add_240, slice_4031);  add_240 = None
        mul_1659 = torch.ops.aten.mul.Tensor(mul_1658, mul_430);  mul_430 = None
        sub_120 = torch.ops.aten.sub.Tensor(div_60, 1.0)
        mul_1660 = torch.ops.aten.mul.Tensor(mul_1658, sub_120);  mul_1658 = None
        mul_1661 = torch.ops.aten.mul.Tensor(mul_1660, slice_4031);  mul_1660 = slice_4031 = None
        add_1209 = torch.ops.aten.add.Tensor(add_1203, mul_1661);  add_1203 = mul_1661 = None
        div_327 = torch.ops.aten.div.Tensor(div_61, clamp_min_152);  div_61 = None
        neg_100 = torch.ops.aten.neg.default(add_1207)
        mul_1662 = torch.ops.aten.mul.Tensor(neg_100, div_327);  neg_100 = div_327 = None
        div_328 = torch.ops.aten.div.Tensor(add_1207, clamp_min_152);  add_1207 = clamp_min_152 = None
        add_1210 = torch.ops.aten.add.Tensor(mul_1655, div_328);  mul_1655 = div_328 = None
        ge_167 = torch.ops.aten.ge.Scalar(add_246, 1e-06);  add_246 = None
        where_167 = torch.ops.aten.where.self(ge_167, mul_1662, full_default_9);  ge_167 = mul_1662 = None
        add_1211 = torch.ops.aten.add.Tensor(add_1210, where_167);  add_1210 = None
        add_1212 = torch.ops.aten.add.Tensor(clone_302, where_167);  clone_302 = where_167 = None
        mul_1663 = torch.ops.aten.mul.Tensor(add_1211, 0.25)
        add_1213 = torch.ops.aten.add.Tensor(clone_303, mul_1663);  clone_303 = mul_1663 = None
        sub_289 = torch.ops.aten.sub.Tensor(1, sigmoid_30)
        mul_1664 = torch.ops.aten.mul.Tensor(sigmoid_30, sub_289);  sigmoid_30 = sub_289 = None
        mul_1665 = torch.ops.aten.mul.Tensor(add_1213, mul_1664);  add_1213 = mul_1664 = None
        mul_1666 = torch.ops.aten.mul.Tensor(mul_1665, 2.0)
        add_1214 = torch.ops.aten.add.Tensor(add_1204, mul_1666);  add_1204 = mul_1666 = None
        mul_1667 = torch.ops.aten.mul.Tensor(mul_1665, 4.0);  mul_1665 = None
        add_1215 = torch.ops.aten.add.Tensor(add_1205, mul_1667);  add_1205 = mul_1667 = None
        where_168 = torch.ops.aten.where.self(ge_168, add_1214, full_default_9);  ge_168 = add_1214 = None
        mul_1668 = torch.ops.aten.mul.Tensor(where_168, 0.05)
        mul_1669 = torch.ops.aten.mul.Tensor(mul_1668, sub_120);  mul_1668 = sub_120 = None
        add_1216 = torch.ops.aten.add.Tensor(mul_1659, mul_1669);  mul_1659 = None
        add_1217 = torch.ops.aten.add.Tensor(add_1216, mul_1669);  add_1216 = mul_1669 = None
        mul_1671 = torch.ops.aten.mul.Tensor(where_168, 0.95);  where_168 = None
        add_1218 = torch.ops.aten.add.Tensor(clone_304, add_1217);  clone_304 = add_1217 = None
        mul_1672 = torch.ops.aten.mul.Tensor(add_1215, 0.05)
        add_1219 = torch.ops.aten.add.Tensor(add_1218, mul_1672);  add_1218 = mul_1672 = None
        mul_1673 = torch.ops.aten.mul.Tensor(add_1215, 0.95);  add_1215 = None
        convert_element_type_33 = torch.ops.prims.convert_element_type.default(add_1209, torch.bfloat16)
        mul_1674 = torch.ops.aten.mul.Tensor(convert_element_type_33, 0.05);  convert_element_type_33 = None
        mul_1675 = torch.ops.aten.mul.Tensor(add_1209, 0.95);  add_1209 = None
        div_330 = torch.ops.aten.div.Tensor(div_60, clamp_min_150);  div_60 = None
        neg_101 = torch.ops.aten.neg.default(add_1219)
        mul_1676 = torch.ops.aten.mul.Tensor(neg_101, div_330);  neg_101 = div_330 = None
        div_331 = torch.ops.aten.div.Tensor(add_1219, clamp_min_150);  add_1219 = clamp_min_150 = None
        add_1220 = torch.ops.aten.add.Tensor(add_1212, mul_1676);  add_1212 = mul_1676 = None
        slice_scatter_2845 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1674, 1, 30, 31);  mul_1674 = None
        add_1221 = torch.ops.aten.add.Tensor(add_1200, slice_scatter_2845);  add_1200 = slice_scatter_2845 = None
        slice_scatter_2848 = torch.ops.aten.slice_scatter.default(full_default_17, div_331, 1, 30, 31);  div_331 = None
        add_1222 = torch.ops.aten.add.Tensor(add_1201, slice_scatter_2848);  add_1201 = slice_scatter_2848 = None
        ge_169 = torch.ops.aten.ge.Scalar(exp_59, 1e-06)
        where_169 = torch.ops.aten.where.self(ge_169, add_1220, full_default_9);  ge_169 = add_1220 = None
        mul_1677 = torch.ops.aten.mul.Tensor(where_169, exp_59);  where_169 = None
        add_1223 = torch.ops.aten.add.Tensor(where_166, mul_1677);  where_166 = mul_1677 = None
        slice_11984 = torch.ops.aten.slice.Tensor(slice_scatter_2818, 1, 29, 30)
        clone_306 = torch.ops.aten.clone.default(slice_11984, memory_format = torch.contiguous_format)
        copy_1189 = torch.ops.aten.copy.default(slice_11984, full_default);  slice_11984 = None
        slice_scatter_2851 = torch.ops.aten.slice_scatter.default(slice_scatter_2818, copy_1189, 1, 29, 30);  slice_scatter_2818 = copy_1189 = None
        add_1224 = torch.ops.aten.add.Tensor(mul_1675, clone_306);  mul_1675 = clone_306 = None
        slice_11995 = torch.ops.aten.slice.Tensor(slice_scatter_2821, 1, 29, 30)
        clone_307 = torch.ops.aten.clone.default(slice_11995, memory_format = torch.contiguous_format)
        copy_1191 = torch.ops.aten.copy.default(slice_11995, full_default);  slice_11995 = None
        slice_scatter_2854 = torch.ops.aten.slice_scatter.default(slice_scatter_2821, copy_1191, 1, 29, 30);  slice_scatter_2821 = copy_1191 = None
        add_1225 = torch.ops.aten.add.Tensor(mul_1671, clone_307);  mul_1671 = clone_307 = None
        slice_12006 = torch.ops.aten.slice.Tensor(slice_scatter_2824, 1, 29, 30)
        clone_308 = torch.ops.aten.clone.default(slice_12006, memory_format = torch.contiguous_format)
        copy_1193 = torch.ops.aten.copy.default(slice_12006, full_default);  slice_12006 = None
        slice_scatter_2857 = torch.ops.aten.slice_scatter.default(slice_scatter_2824, copy_1193, 1, 29, 30);  slice_scatter_2824 = copy_1193 = None
        add_1226 = torch.ops.aten.add.Tensor(mul_1673, clone_308);  mul_1673 = clone_308 = None
        slice_12017 = torch.ops.aten.slice.Tensor(slice_scatter_2827, 1, 29, 30)
        clone_309 = torch.ops.aten.clone.default(slice_12017, memory_format = torch.contiguous_format)
        copy_1195 = torch.ops.aten.copy.default(slice_12017, full_default);  slice_12017 = None
        slice_scatter_2860 = torch.ops.aten.slice_scatter.default(slice_scatter_2827, copy_1195, 1, 29, 30);  slice_scatter_2827 = copy_1195 = None
        add_1227 = torch.ops.aten.add.Tensor(add_1211, clone_309);  add_1211 = clone_309 = None
        slice_12028 = torch.ops.aten.slice.Tensor(slice_scatter_2830, 1, 29, 30)
        clone_310 = torch.ops.aten.clone.default(slice_12028, memory_format = torch.contiguous_format)
        copy_1197 = torch.ops.aten.copy.default(slice_12028, full_default);  slice_12028 = None
        slice_scatter_2863 = torch.ops.aten.slice_scatter.default(slice_scatter_2830, copy_1197, 1, 29, 30);  slice_scatter_2830 = copy_1197 = None
        slice_12039 = torch.ops.aten.slice.Tensor(slice_scatter_2833, 1, 29, 30)
        clone_311 = torch.ops.aten.clone.default(slice_12039, memory_format = torch.contiguous_format)
        copy_1199 = torch.ops.aten.copy.default(slice_12039, full_default);  slice_12039 = None
        slice_scatter_2866 = torch.ops.aten.slice_scatter.default(slice_scatter_2833, copy_1199, 1, 29, 30);  slice_scatter_2833 = copy_1199 = None
        slice_12050 = torch.ops.aten.slice.Tensor(slice_scatter_2836, 1, 29, 30)
        clone_312 = torch.ops.aten.clone.default(slice_12050, memory_format = torch.contiguous_format)
        copy_1201 = torch.ops.aten.copy.default(slice_12050, full_default);  slice_12050 = None
        slice_scatter_2869 = torch.ops.aten.slice_scatter.default(slice_scatter_2836, copy_1201, 1, 29, 30);  slice_scatter_2836 = copy_1201 = None
        slice_12061 = torch.ops.aten.slice.Tensor(slice_scatter_2839, 1, 29, 30)
        clone_313 = torch.ops.aten.clone.default(slice_12061, memory_format = torch.contiguous_format)
        copy_1203 = torch.ops.aten.copy.default(slice_12061, full_default);  slice_12061 = None
        slice_scatter_2872 = torch.ops.aten.slice_scatter.default(slice_scatter_2839, copy_1203, 1, 29, 30);  slice_scatter_2839 = copy_1203 = None
        slice_12072 = torch.ops.aten.slice.Tensor(slice_scatter_2842, 1, 29, 30)
        clone_314 = torch.ops.aten.clone.default(slice_12072, memory_format = torch.contiguous_format)
        copy_1205 = torch.ops.aten.copy.default(slice_12072, full_default);  slice_12072 = None
        slice_scatter_2875 = torch.ops.aten.slice_scatter.default(slice_scatter_2842, copy_1205, 1, 29, 30);  slice_scatter_2842 = copy_1205 = None
        add_238 = torch.ops.aten.add.Tensor(add_237, clamp_min_145)
        clamp_min_147 = torch.ops.aten.clamp_min.default(add_238, 1e-06)
        div_59 = torch.ops.aten.div.Tensor(add_237, clamp_min_147)
        sub_119 = torch.ops.aten.sub.Tensor(1.0, div_59)
        mul_419 = torch.ops.aten.mul.Tensor(sub_119, add_237)
        ge_170 = torch.ops.aten.ge.Scalar(mul_419, 1e-06);  mul_419 = None
        where_170 = torch.ops.aten.where.self(ge_170, add_1227, full_default_9);  ge_170 = add_1227 = None
        mul_1678 = torch.ops.aten.mul.Tensor(where_170, sub_119);  sub_119 = None
        mul_1679 = torch.ops.aten.mul.Tensor(where_170, add_237);  where_170 = add_237 = None
        neg_102 = torch.ops.aten.neg.default(mul_1679);  mul_1679 = None
        add_1228 = torch.ops.aten.add.Tensor(clone_314, neg_102);  clone_314 = neg_102 = None
        mul_1680 = torch.ops.aten.mul.Tensor(clone_310, exp_59);  clone_310 = exp_59 = None
        add_1229 = torch.ops.aten.add.Tensor(add_1223, mul_1680);  add_1223 = mul_1680 = None
        where_171 = torch.ops.aten.where.self(logical_and_34, add_1229, full_default_9);  logical_and_34 = add_1229 = None
        mul_1681 = torch.ops.aten.mul.Tensor(where_171, 0.02)
        slice_3896 = torch.ops.aten.slice.Tensor(primals_4, 1, 29, 30)
        mul_416 = torch.ops.aten.mul.Tensor(add_232, slice_3896);  add_232 = None
        mul_1682 = torch.ops.aten.mul.Tensor(mul_1681, mul_416);  mul_416 = None
        sub_116 = torch.ops.aten.sub.Tensor(div_58, 1.0)
        mul_1683 = torch.ops.aten.mul.Tensor(mul_1681, sub_116);  mul_1681 = None
        mul_1684 = torch.ops.aten.mul.Tensor(mul_1683, slice_3896);  mul_1683 = slice_3896 = None
        add_1230 = torch.ops.aten.add.Tensor(add_1224, mul_1684);  add_1224 = mul_1684 = None
        div_333 = torch.ops.aten.div.Tensor(div_59, clamp_min_147);  div_59 = None
        neg_103 = torch.ops.aten.neg.default(add_1228)
        mul_1685 = torch.ops.aten.mul.Tensor(neg_103, div_333);  neg_103 = div_333 = None
        div_334 = torch.ops.aten.div.Tensor(add_1228, clamp_min_147);  add_1228 = clamp_min_147 = None
        add_1231 = torch.ops.aten.add.Tensor(mul_1678, div_334);  mul_1678 = div_334 = None
        ge_172 = torch.ops.aten.ge.Scalar(add_238, 1e-06);  add_238 = None
        where_172 = torch.ops.aten.where.self(ge_172, mul_1685, full_default_9);  ge_172 = mul_1685 = None
        add_1232 = torch.ops.aten.add.Tensor(add_1231, where_172);  add_1231 = None
        add_1233 = torch.ops.aten.add.Tensor(clone_311, where_172);  clone_311 = where_172 = None
        mul_1686 = torch.ops.aten.mul.Tensor(add_1232, 0.25)
        add_1234 = torch.ops.aten.add.Tensor(clone_312, mul_1686);  clone_312 = mul_1686 = None
        sub_290 = torch.ops.aten.sub.Tensor(1, sigmoid_29)
        mul_1687 = torch.ops.aten.mul.Tensor(sigmoid_29, sub_290);  sigmoid_29 = sub_290 = None
        mul_1688 = torch.ops.aten.mul.Tensor(add_1234, mul_1687);  add_1234 = mul_1687 = None
        mul_1689 = torch.ops.aten.mul.Tensor(mul_1688, 2.0)
        add_1235 = torch.ops.aten.add.Tensor(add_1225, mul_1689);  add_1225 = mul_1689 = None
        mul_1690 = torch.ops.aten.mul.Tensor(mul_1688, 4.0);  mul_1688 = None
        add_1236 = torch.ops.aten.add.Tensor(add_1226, mul_1690);  add_1226 = mul_1690 = None
        where_173 = torch.ops.aten.where.self(ge_173, add_1235, full_default_9);  ge_173 = add_1235 = None
        mul_1691 = torch.ops.aten.mul.Tensor(where_173, 0.05)
        mul_1692 = torch.ops.aten.mul.Tensor(mul_1691, sub_116);  mul_1691 = sub_116 = None
        add_1237 = torch.ops.aten.add.Tensor(mul_1682, mul_1692);  mul_1682 = None
        add_1238 = torch.ops.aten.add.Tensor(add_1237, mul_1692);  add_1237 = mul_1692 = None
        mul_1694 = torch.ops.aten.mul.Tensor(where_173, 0.95);  where_173 = None
        add_1239 = torch.ops.aten.add.Tensor(clone_313, add_1238);  clone_313 = add_1238 = None
        mul_1695 = torch.ops.aten.mul.Tensor(add_1236, 0.05)
        add_1240 = torch.ops.aten.add.Tensor(add_1239, mul_1695);  add_1239 = mul_1695 = None
        mul_1696 = torch.ops.aten.mul.Tensor(add_1236, 0.95);  add_1236 = None
        convert_element_type_34 = torch.ops.prims.convert_element_type.default(add_1230, torch.bfloat16)
        mul_1697 = torch.ops.aten.mul.Tensor(convert_element_type_34, 0.05);  convert_element_type_34 = None
        mul_1698 = torch.ops.aten.mul.Tensor(add_1230, 0.95);  add_1230 = None
        div_336 = torch.ops.aten.div.Tensor(div_58, clamp_min_145);  div_58 = None
        neg_104 = torch.ops.aten.neg.default(add_1240)
        mul_1699 = torch.ops.aten.mul.Tensor(neg_104, div_336);  neg_104 = div_336 = None
        div_337 = torch.ops.aten.div.Tensor(add_1240, clamp_min_145);  add_1240 = clamp_min_145 = None
        add_1241 = torch.ops.aten.add.Tensor(add_1233, mul_1699);  add_1233 = mul_1699 = None
        slice_scatter_2878 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1697, 1, 29, 30);  mul_1697 = None
        add_1242 = torch.ops.aten.add.Tensor(add_1221, slice_scatter_2878);  add_1221 = slice_scatter_2878 = None
        slice_scatter_2881 = torch.ops.aten.slice_scatter.default(full_default_17, div_337, 1, 29, 30);  div_337 = None
        add_1243 = torch.ops.aten.add.Tensor(add_1222, slice_scatter_2881);  add_1222 = slice_scatter_2881 = None
        ge_174 = torch.ops.aten.ge.Scalar(exp_57, 1e-06)
        where_174 = torch.ops.aten.where.self(ge_174, add_1241, full_default_9);  ge_174 = add_1241 = None
        mul_1700 = torch.ops.aten.mul.Tensor(where_174, exp_57);  where_174 = None
        add_1244 = torch.ops.aten.add.Tensor(where_171, mul_1700);  where_171 = mul_1700 = None
        slice_12083 = torch.ops.aten.slice.Tensor(slice_scatter_2851, 1, 28, 29)
        clone_315 = torch.ops.aten.clone.default(slice_12083, memory_format = torch.contiguous_format)
        copy_1207 = torch.ops.aten.copy.default(slice_12083, full_default);  slice_12083 = None
        slice_scatter_2884 = torch.ops.aten.slice_scatter.default(slice_scatter_2851, copy_1207, 1, 28, 29);  slice_scatter_2851 = copy_1207 = None
        add_1245 = torch.ops.aten.add.Tensor(mul_1698, clone_315);  mul_1698 = clone_315 = None
        slice_12094 = torch.ops.aten.slice.Tensor(slice_scatter_2854, 1, 28, 29)
        clone_316 = torch.ops.aten.clone.default(slice_12094, memory_format = torch.contiguous_format)
        copy_1209 = torch.ops.aten.copy.default(slice_12094, full_default);  slice_12094 = None
        slice_scatter_2887 = torch.ops.aten.slice_scatter.default(slice_scatter_2854, copy_1209, 1, 28, 29);  slice_scatter_2854 = copy_1209 = None
        add_1246 = torch.ops.aten.add.Tensor(mul_1694, clone_316);  mul_1694 = clone_316 = None
        slice_12105 = torch.ops.aten.slice.Tensor(slice_scatter_2857, 1, 28, 29)
        clone_317 = torch.ops.aten.clone.default(slice_12105, memory_format = torch.contiguous_format)
        copy_1211 = torch.ops.aten.copy.default(slice_12105, full_default);  slice_12105 = None
        slice_scatter_2890 = torch.ops.aten.slice_scatter.default(slice_scatter_2857, copy_1211, 1, 28, 29);  slice_scatter_2857 = copy_1211 = None
        add_1247 = torch.ops.aten.add.Tensor(mul_1696, clone_317);  mul_1696 = clone_317 = None
        slice_12116 = torch.ops.aten.slice.Tensor(slice_scatter_2860, 1, 28, 29)
        clone_318 = torch.ops.aten.clone.default(slice_12116, memory_format = torch.contiguous_format)
        copy_1213 = torch.ops.aten.copy.default(slice_12116, full_default);  slice_12116 = None
        slice_scatter_2893 = torch.ops.aten.slice_scatter.default(slice_scatter_2860, copy_1213, 1, 28, 29);  slice_scatter_2860 = copy_1213 = None
        add_1248 = torch.ops.aten.add.Tensor(add_1232, clone_318);  add_1232 = clone_318 = None
        slice_12127 = torch.ops.aten.slice.Tensor(slice_scatter_2863, 1, 28, 29)
        clone_319 = torch.ops.aten.clone.default(slice_12127, memory_format = torch.contiguous_format)
        copy_1215 = torch.ops.aten.copy.default(slice_12127, full_default);  slice_12127 = None
        slice_scatter_2896 = torch.ops.aten.slice_scatter.default(slice_scatter_2863, copy_1215, 1, 28, 29);  slice_scatter_2863 = copy_1215 = None
        slice_12138 = torch.ops.aten.slice.Tensor(slice_scatter_2866, 1, 28, 29)
        clone_320 = torch.ops.aten.clone.default(slice_12138, memory_format = torch.contiguous_format)
        copy_1217 = torch.ops.aten.copy.default(slice_12138, full_default);  slice_12138 = None
        slice_scatter_2899 = torch.ops.aten.slice_scatter.default(slice_scatter_2866, copy_1217, 1, 28, 29);  slice_scatter_2866 = copy_1217 = None
        slice_12149 = torch.ops.aten.slice.Tensor(slice_scatter_2869, 1, 28, 29)
        clone_321 = torch.ops.aten.clone.default(slice_12149, memory_format = torch.contiguous_format)
        copy_1219 = torch.ops.aten.copy.default(slice_12149, full_default);  slice_12149 = None
        slice_scatter_2902 = torch.ops.aten.slice_scatter.default(slice_scatter_2869, copy_1219, 1, 28, 29);  slice_scatter_2869 = copy_1219 = None
        slice_12160 = torch.ops.aten.slice.Tensor(slice_scatter_2872, 1, 28, 29)
        clone_322 = torch.ops.aten.clone.default(slice_12160, memory_format = torch.contiguous_format)
        copy_1221 = torch.ops.aten.copy.default(slice_12160, full_default);  slice_12160 = None
        slice_scatter_2905 = torch.ops.aten.slice_scatter.default(slice_scatter_2872, copy_1221, 1, 28, 29);  slice_scatter_2872 = copy_1221 = None
        slice_12171 = torch.ops.aten.slice.Tensor(slice_scatter_2875, 1, 28, 29)
        clone_323 = torch.ops.aten.clone.default(slice_12171, memory_format = torch.contiguous_format)
        copy_1223 = torch.ops.aten.copy.default(slice_12171, full_default);  slice_12171 = None
        slice_scatter_2908 = torch.ops.aten.slice_scatter.default(slice_scatter_2875, copy_1223, 1, 28, 29);  slice_scatter_2875 = copy_1223 = None
        add_230 = torch.ops.aten.add.Tensor(add_229, clamp_min_140)
        clamp_min_142 = torch.ops.aten.clamp_min.default(add_230, 1e-06)
        div_57 = torch.ops.aten.div.Tensor(add_229, clamp_min_142)
        sub_115 = torch.ops.aten.sub.Tensor(1.0, div_57)
        mul_405 = torch.ops.aten.mul.Tensor(sub_115, add_229)
        ge_175 = torch.ops.aten.ge.Scalar(mul_405, 1e-06);  mul_405 = None
        where_175 = torch.ops.aten.where.self(ge_175, add_1248, full_default_9);  ge_175 = add_1248 = None
        mul_1701 = torch.ops.aten.mul.Tensor(where_175, sub_115);  sub_115 = None
        mul_1702 = torch.ops.aten.mul.Tensor(where_175, add_229);  where_175 = add_229 = None
        neg_105 = torch.ops.aten.neg.default(mul_1702);  mul_1702 = None
        add_1249 = torch.ops.aten.add.Tensor(clone_323, neg_105);  clone_323 = neg_105 = None
        mul_1703 = torch.ops.aten.mul.Tensor(clone_319, exp_57);  clone_319 = exp_57 = None
        add_1250 = torch.ops.aten.add.Tensor(add_1244, mul_1703);  add_1244 = mul_1703 = None
        where_176 = torch.ops.aten.where.self(logical_and_35, add_1250, full_default_9);  logical_and_35 = add_1250 = None
        mul_1704 = torch.ops.aten.mul.Tensor(where_176, 0.02)
        slice_3761 = torch.ops.aten.slice.Tensor(primals_4, 1, 28, 29)
        mul_402 = torch.ops.aten.mul.Tensor(add_224, slice_3761);  add_224 = None
        mul_1705 = torch.ops.aten.mul.Tensor(mul_1704, mul_402);  mul_402 = None
        sub_112 = torch.ops.aten.sub.Tensor(div_56, 1.0)
        mul_1706 = torch.ops.aten.mul.Tensor(mul_1704, sub_112);  mul_1704 = None
        mul_1707 = torch.ops.aten.mul.Tensor(mul_1706, slice_3761);  mul_1706 = slice_3761 = None
        add_1251 = torch.ops.aten.add.Tensor(add_1245, mul_1707);  add_1245 = mul_1707 = None
        div_339 = torch.ops.aten.div.Tensor(div_57, clamp_min_142);  div_57 = None
        neg_106 = torch.ops.aten.neg.default(add_1249)
        mul_1708 = torch.ops.aten.mul.Tensor(neg_106, div_339);  neg_106 = div_339 = None
        div_340 = torch.ops.aten.div.Tensor(add_1249, clamp_min_142);  add_1249 = clamp_min_142 = None
        add_1252 = torch.ops.aten.add.Tensor(mul_1701, div_340);  mul_1701 = div_340 = None
        ge_177 = torch.ops.aten.ge.Scalar(add_230, 1e-06);  add_230 = None
        where_177 = torch.ops.aten.where.self(ge_177, mul_1708, full_default_9);  ge_177 = mul_1708 = None
        add_1253 = torch.ops.aten.add.Tensor(add_1252, where_177);  add_1252 = None
        add_1254 = torch.ops.aten.add.Tensor(clone_320, where_177);  clone_320 = where_177 = None
        mul_1709 = torch.ops.aten.mul.Tensor(add_1253, 0.25)
        add_1255 = torch.ops.aten.add.Tensor(clone_321, mul_1709);  clone_321 = mul_1709 = None
        sub_291 = torch.ops.aten.sub.Tensor(1, sigmoid_28)
        mul_1710 = torch.ops.aten.mul.Tensor(sigmoid_28, sub_291);  sigmoid_28 = sub_291 = None
        mul_1711 = torch.ops.aten.mul.Tensor(add_1255, mul_1710);  add_1255 = mul_1710 = None
        mul_1712 = torch.ops.aten.mul.Tensor(mul_1711, 2.0)
        add_1256 = torch.ops.aten.add.Tensor(add_1246, mul_1712);  add_1246 = mul_1712 = None
        mul_1713 = torch.ops.aten.mul.Tensor(mul_1711, 4.0);  mul_1711 = None
        add_1257 = torch.ops.aten.add.Tensor(add_1247, mul_1713);  add_1247 = mul_1713 = None
        where_178 = torch.ops.aten.where.self(ge_178, add_1256, full_default_9);  ge_178 = add_1256 = None
        mul_1714 = torch.ops.aten.mul.Tensor(where_178, 0.05)
        mul_1715 = torch.ops.aten.mul.Tensor(mul_1714, sub_112);  mul_1714 = sub_112 = None
        add_1258 = torch.ops.aten.add.Tensor(mul_1705, mul_1715);  mul_1705 = None
        add_1259 = torch.ops.aten.add.Tensor(add_1258, mul_1715);  add_1258 = mul_1715 = None
        mul_1717 = torch.ops.aten.mul.Tensor(where_178, 0.95);  where_178 = None
        add_1260 = torch.ops.aten.add.Tensor(clone_322, add_1259);  clone_322 = add_1259 = None
        mul_1718 = torch.ops.aten.mul.Tensor(add_1257, 0.05)
        add_1261 = torch.ops.aten.add.Tensor(add_1260, mul_1718);  add_1260 = mul_1718 = None
        mul_1719 = torch.ops.aten.mul.Tensor(add_1257, 0.95);  add_1257 = None
        convert_element_type_35 = torch.ops.prims.convert_element_type.default(add_1251, torch.bfloat16)
        mul_1720 = torch.ops.aten.mul.Tensor(convert_element_type_35, 0.05);  convert_element_type_35 = None
        mul_1721 = torch.ops.aten.mul.Tensor(add_1251, 0.95);  add_1251 = None
        div_342 = torch.ops.aten.div.Tensor(div_56, clamp_min_140);  div_56 = None
        neg_107 = torch.ops.aten.neg.default(add_1261)
        mul_1722 = torch.ops.aten.mul.Tensor(neg_107, div_342);  neg_107 = div_342 = None
        div_343 = torch.ops.aten.div.Tensor(add_1261, clamp_min_140);  add_1261 = clamp_min_140 = None
        add_1262 = torch.ops.aten.add.Tensor(add_1254, mul_1722);  add_1254 = mul_1722 = None
        slice_scatter_2911 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1720, 1, 28, 29);  mul_1720 = None
        add_1263 = torch.ops.aten.add.Tensor(add_1242, slice_scatter_2911);  add_1242 = slice_scatter_2911 = None
        slice_scatter_2914 = torch.ops.aten.slice_scatter.default(full_default_17, div_343, 1, 28, 29);  div_343 = None
        add_1264 = torch.ops.aten.add.Tensor(add_1243, slice_scatter_2914);  add_1243 = slice_scatter_2914 = None
        ge_179 = torch.ops.aten.ge.Scalar(exp_55, 1e-06)
        where_179 = torch.ops.aten.where.self(ge_179, add_1262, full_default_9);  ge_179 = add_1262 = None
        mul_1723 = torch.ops.aten.mul.Tensor(where_179, exp_55);  where_179 = None
        add_1265 = torch.ops.aten.add.Tensor(where_176, mul_1723);  where_176 = mul_1723 = None
        slice_12182 = torch.ops.aten.slice.Tensor(slice_scatter_2884, 1, 27, 28)
        clone_324 = torch.ops.aten.clone.default(slice_12182, memory_format = torch.contiguous_format)
        copy_1225 = torch.ops.aten.copy.default(slice_12182, full_default);  slice_12182 = None
        slice_scatter_2917 = torch.ops.aten.slice_scatter.default(slice_scatter_2884, copy_1225, 1, 27, 28);  slice_scatter_2884 = copy_1225 = None
        add_1266 = torch.ops.aten.add.Tensor(mul_1721, clone_324);  mul_1721 = clone_324 = None
        slice_12193 = torch.ops.aten.slice.Tensor(slice_scatter_2887, 1, 27, 28)
        clone_325 = torch.ops.aten.clone.default(slice_12193, memory_format = torch.contiguous_format)
        copy_1227 = torch.ops.aten.copy.default(slice_12193, full_default);  slice_12193 = None
        slice_scatter_2920 = torch.ops.aten.slice_scatter.default(slice_scatter_2887, copy_1227, 1, 27, 28);  slice_scatter_2887 = copy_1227 = None
        add_1267 = torch.ops.aten.add.Tensor(mul_1717, clone_325);  mul_1717 = clone_325 = None
        slice_12204 = torch.ops.aten.slice.Tensor(slice_scatter_2890, 1, 27, 28)
        clone_326 = torch.ops.aten.clone.default(slice_12204, memory_format = torch.contiguous_format)
        copy_1229 = torch.ops.aten.copy.default(slice_12204, full_default);  slice_12204 = None
        slice_scatter_2923 = torch.ops.aten.slice_scatter.default(slice_scatter_2890, copy_1229, 1, 27, 28);  slice_scatter_2890 = copy_1229 = None
        add_1268 = torch.ops.aten.add.Tensor(mul_1719, clone_326);  mul_1719 = clone_326 = None
        slice_12215 = torch.ops.aten.slice.Tensor(slice_scatter_2893, 1, 27, 28)
        clone_327 = torch.ops.aten.clone.default(slice_12215, memory_format = torch.contiguous_format)
        copy_1231 = torch.ops.aten.copy.default(slice_12215, full_default);  slice_12215 = None
        slice_scatter_2926 = torch.ops.aten.slice_scatter.default(slice_scatter_2893, copy_1231, 1, 27, 28);  slice_scatter_2893 = copy_1231 = None
        add_1269 = torch.ops.aten.add.Tensor(add_1253, clone_327);  add_1253 = clone_327 = None
        slice_12226 = torch.ops.aten.slice.Tensor(slice_scatter_2896, 1, 27, 28)
        clone_328 = torch.ops.aten.clone.default(slice_12226, memory_format = torch.contiguous_format)
        copy_1233 = torch.ops.aten.copy.default(slice_12226, full_default);  slice_12226 = None
        slice_scatter_2929 = torch.ops.aten.slice_scatter.default(slice_scatter_2896, copy_1233, 1, 27, 28);  slice_scatter_2896 = copy_1233 = None
        slice_12237 = torch.ops.aten.slice.Tensor(slice_scatter_2899, 1, 27, 28)
        clone_329 = torch.ops.aten.clone.default(slice_12237, memory_format = torch.contiguous_format)
        copy_1235 = torch.ops.aten.copy.default(slice_12237, full_default);  slice_12237 = None
        slice_scatter_2932 = torch.ops.aten.slice_scatter.default(slice_scatter_2899, copy_1235, 1, 27, 28);  slice_scatter_2899 = copy_1235 = None
        slice_12248 = torch.ops.aten.slice.Tensor(slice_scatter_2902, 1, 27, 28)
        clone_330 = torch.ops.aten.clone.default(slice_12248, memory_format = torch.contiguous_format)
        copy_1237 = torch.ops.aten.copy.default(slice_12248, full_default);  slice_12248 = None
        slice_scatter_2935 = torch.ops.aten.slice_scatter.default(slice_scatter_2902, copy_1237, 1, 27, 28);  slice_scatter_2902 = copy_1237 = None
        slice_12259 = torch.ops.aten.slice.Tensor(slice_scatter_2905, 1, 27, 28)
        clone_331 = torch.ops.aten.clone.default(slice_12259, memory_format = torch.contiguous_format)
        copy_1239 = torch.ops.aten.copy.default(slice_12259, full_default);  slice_12259 = None
        slice_scatter_2938 = torch.ops.aten.slice_scatter.default(slice_scatter_2905, copy_1239, 1, 27, 28);  slice_scatter_2905 = copy_1239 = None
        slice_12270 = torch.ops.aten.slice.Tensor(slice_scatter_2908, 1, 27, 28)
        clone_332 = torch.ops.aten.clone.default(slice_12270, memory_format = torch.contiguous_format)
        copy_1241 = torch.ops.aten.copy.default(slice_12270, full_default);  slice_12270 = None
        slice_scatter_2941 = torch.ops.aten.slice_scatter.default(slice_scatter_2908, copy_1241, 1, 27, 28);  slice_scatter_2908 = copy_1241 = None
        add_222 = torch.ops.aten.add.Tensor(add_221, clamp_min_135)
        clamp_min_137 = torch.ops.aten.clamp_min.default(add_222, 1e-06)
        div_55 = torch.ops.aten.div.Tensor(add_221, clamp_min_137)
        sub_111 = torch.ops.aten.sub.Tensor(1.0, div_55)
        mul_391 = torch.ops.aten.mul.Tensor(sub_111, add_221)
        ge_180 = torch.ops.aten.ge.Scalar(mul_391, 1e-06);  mul_391 = None
        where_180 = torch.ops.aten.where.self(ge_180, add_1269, full_default_9);  ge_180 = add_1269 = None
        mul_1724 = torch.ops.aten.mul.Tensor(where_180, sub_111);  sub_111 = None
        mul_1725 = torch.ops.aten.mul.Tensor(where_180, add_221);  where_180 = add_221 = None
        neg_108 = torch.ops.aten.neg.default(mul_1725);  mul_1725 = None
        add_1270 = torch.ops.aten.add.Tensor(clone_332, neg_108);  clone_332 = neg_108 = None
        mul_1726 = torch.ops.aten.mul.Tensor(clone_328, exp_55);  clone_328 = exp_55 = None
        add_1271 = torch.ops.aten.add.Tensor(add_1265, mul_1726);  add_1265 = mul_1726 = None
        where_181 = torch.ops.aten.where.self(logical_and_36, add_1271, full_default_9);  logical_and_36 = add_1271 = None
        mul_1727 = torch.ops.aten.mul.Tensor(where_181, 0.02)
        slice_3626 = torch.ops.aten.slice.Tensor(primals_4, 1, 27, 28)
        mul_388 = torch.ops.aten.mul.Tensor(add_216, slice_3626);  add_216 = None
        mul_1728 = torch.ops.aten.mul.Tensor(mul_1727, mul_388);  mul_388 = None
        sub_108 = torch.ops.aten.sub.Tensor(div_54, 1.0)
        mul_1729 = torch.ops.aten.mul.Tensor(mul_1727, sub_108);  mul_1727 = None
        mul_1730 = torch.ops.aten.mul.Tensor(mul_1729, slice_3626);  mul_1729 = slice_3626 = None
        add_1272 = torch.ops.aten.add.Tensor(add_1266, mul_1730);  add_1266 = mul_1730 = None
        div_345 = torch.ops.aten.div.Tensor(div_55, clamp_min_137);  div_55 = None
        neg_109 = torch.ops.aten.neg.default(add_1270)
        mul_1731 = torch.ops.aten.mul.Tensor(neg_109, div_345);  neg_109 = div_345 = None
        div_346 = torch.ops.aten.div.Tensor(add_1270, clamp_min_137);  add_1270 = clamp_min_137 = None
        add_1273 = torch.ops.aten.add.Tensor(mul_1724, div_346);  mul_1724 = div_346 = None
        ge_182 = torch.ops.aten.ge.Scalar(add_222, 1e-06);  add_222 = None
        where_182 = torch.ops.aten.where.self(ge_182, mul_1731, full_default_9);  ge_182 = mul_1731 = None
        add_1274 = torch.ops.aten.add.Tensor(add_1273, where_182);  add_1273 = None
        add_1275 = torch.ops.aten.add.Tensor(clone_329, where_182);  clone_329 = where_182 = None
        mul_1732 = torch.ops.aten.mul.Tensor(add_1274, 0.25)
        add_1276 = torch.ops.aten.add.Tensor(clone_330, mul_1732);  clone_330 = mul_1732 = None
        sub_292 = torch.ops.aten.sub.Tensor(1, sigmoid_27)
        mul_1733 = torch.ops.aten.mul.Tensor(sigmoid_27, sub_292);  sigmoid_27 = sub_292 = None
        mul_1734 = torch.ops.aten.mul.Tensor(add_1276, mul_1733);  add_1276 = mul_1733 = None
        mul_1735 = torch.ops.aten.mul.Tensor(mul_1734, 2.0)
        add_1277 = torch.ops.aten.add.Tensor(add_1267, mul_1735);  add_1267 = mul_1735 = None
        mul_1736 = torch.ops.aten.mul.Tensor(mul_1734, 4.0);  mul_1734 = None
        add_1278 = torch.ops.aten.add.Tensor(add_1268, mul_1736);  add_1268 = mul_1736 = None
        where_183 = torch.ops.aten.where.self(ge_183, add_1277, full_default_9);  ge_183 = add_1277 = None
        mul_1737 = torch.ops.aten.mul.Tensor(where_183, 0.05)
        mul_1738 = torch.ops.aten.mul.Tensor(mul_1737, sub_108);  mul_1737 = sub_108 = None
        add_1279 = torch.ops.aten.add.Tensor(mul_1728, mul_1738);  mul_1728 = None
        add_1280 = torch.ops.aten.add.Tensor(add_1279, mul_1738);  add_1279 = mul_1738 = None
        mul_1740 = torch.ops.aten.mul.Tensor(where_183, 0.95);  where_183 = None
        add_1281 = torch.ops.aten.add.Tensor(clone_331, add_1280);  clone_331 = add_1280 = None
        mul_1741 = torch.ops.aten.mul.Tensor(add_1278, 0.05)
        add_1282 = torch.ops.aten.add.Tensor(add_1281, mul_1741);  add_1281 = mul_1741 = None
        mul_1742 = torch.ops.aten.mul.Tensor(add_1278, 0.95);  add_1278 = None
        convert_element_type_36 = torch.ops.prims.convert_element_type.default(add_1272, torch.bfloat16)
        mul_1743 = torch.ops.aten.mul.Tensor(convert_element_type_36, 0.05);  convert_element_type_36 = None
        mul_1744 = torch.ops.aten.mul.Tensor(add_1272, 0.95);  add_1272 = None
        div_348 = torch.ops.aten.div.Tensor(div_54, clamp_min_135);  div_54 = None
        neg_110 = torch.ops.aten.neg.default(add_1282)
        mul_1745 = torch.ops.aten.mul.Tensor(neg_110, div_348);  neg_110 = div_348 = None
        div_349 = torch.ops.aten.div.Tensor(add_1282, clamp_min_135);  add_1282 = clamp_min_135 = None
        add_1283 = torch.ops.aten.add.Tensor(add_1275, mul_1745);  add_1275 = mul_1745 = None
        slice_scatter_2944 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1743, 1, 27, 28);  mul_1743 = None
        add_1284 = torch.ops.aten.add.Tensor(add_1263, slice_scatter_2944);  add_1263 = slice_scatter_2944 = None
        slice_scatter_2947 = torch.ops.aten.slice_scatter.default(full_default_17, div_349, 1, 27, 28);  div_349 = None
        add_1285 = torch.ops.aten.add.Tensor(add_1264, slice_scatter_2947);  add_1264 = slice_scatter_2947 = None
        ge_184 = torch.ops.aten.ge.Scalar(exp_53, 1e-06)
        where_184 = torch.ops.aten.where.self(ge_184, add_1283, full_default_9);  ge_184 = add_1283 = None
        mul_1746 = torch.ops.aten.mul.Tensor(where_184, exp_53);  where_184 = None
        add_1286 = torch.ops.aten.add.Tensor(where_181, mul_1746);  where_181 = mul_1746 = None
        slice_12281 = torch.ops.aten.slice.Tensor(slice_scatter_2917, 1, 26, 27)
        clone_333 = torch.ops.aten.clone.default(slice_12281, memory_format = torch.contiguous_format)
        copy_1243 = torch.ops.aten.copy.default(slice_12281, full_default);  slice_12281 = None
        slice_scatter_2950 = torch.ops.aten.slice_scatter.default(slice_scatter_2917, copy_1243, 1, 26, 27);  slice_scatter_2917 = copy_1243 = None
        add_1287 = torch.ops.aten.add.Tensor(mul_1744, clone_333);  mul_1744 = clone_333 = None
        slice_12292 = torch.ops.aten.slice.Tensor(slice_scatter_2920, 1, 26, 27)
        clone_334 = torch.ops.aten.clone.default(slice_12292, memory_format = torch.contiguous_format)
        copy_1245 = torch.ops.aten.copy.default(slice_12292, full_default);  slice_12292 = None
        slice_scatter_2953 = torch.ops.aten.slice_scatter.default(slice_scatter_2920, copy_1245, 1, 26, 27);  slice_scatter_2920 = copy_1245 = None
        add_1288 = torch.ops.aten.add.Tensor(mul_1740, clone_334);  mul_1740 = clone_334 = None
        slice_12303 = torch.ops.aten.slice.Tensor(slice_scatter_2923, 1, 26, 27)
        clone_335 = torch.ops.aten.clone.default(slice_12303, memory_format = torch.contiguous_format)
        copy_1247 = torch.ops.aten.copy.default(slice_12303, full_default);  slice_12303 = None
        slice_scatter_2956 = torch.ops.aten.slice_scatter.default(slice_scatter_2923, copy_1247, 1, 26, 27);  slice_scatter_2923 = copy_1247 = None
        add_1289 = torch.ops.aten.add.Tensor(mul_1742, clone_335);  mul_1742 = clone_335 = None
        slice_12314 = torch.ops.aten.slice.Tensor(slice_scatter_2926, 1, 26, 27)
        clone_336 = torch.ops.aten.clone.default(slice_12314, memory_format = torch.contiguous_format)
        copy_1249 = torch.ops.aten.copy.default(slice_12314, full_default);  slice_12314 = None
        slice_scatter_2959 = torch.ops.aten.slice_scatter.default(slice_scatter_2926, copy_1249, 1, 26, 27);  slice_scatter_2926 = copy_1249 = None
        add_1290 = torch.ops.aten.add.Tensor(add_1274, clone_336);  add_1274 = clone_336 = None
        slice_12325 = torch.ops.aten.slice.Tensor(slice_scatter_2929, 1, 26, 27)
        clone_337 = torch.ops.aten.clone.default(slice_12325, memory_format = torch.contiguous_format)
        copy_1251 = torch.ops.aten.copy.default(slice_12325, full_default);  slice_12325 = None
        slice_scatter_2962 = torch.ops.aten.slice_scatter.default(slice_scatter_2929, copy_1251, 1, 26, 27);  slice_scatter_2929 = copy_1251 = None
        slice_12336 = torch.ops.aten.slice.Tensor(slice_scatter_2932, 1, 26, 27)
        clone_338 = torch.ops.aten.clone.default(slice_12336, memory_format = torch.contiguous_format)
        copy_1253 = torch.ops.aten.copy.default(slice_12336, full_default);  slice_12336 = None
        slice_scatter_2965 = torch.ops.aten.slice_scatter.default(slice_scatter_2932, copy_1253, 1, 26, 27);  slice_scatter_2932 = copy_1253 = None
        slice_12347 = torch.ops.aten.slice.Tensor(slice_scatter_2935, 1, 26, 27)
        clone_339 = torch.ops.aten.clone.default(slice_12347, memory_format = torch.contiguous_format)
        copy_1255 = torch.ops.aten.copy.default(slice_12347, full_default);  slice_12347 = None
        slice_scatter_2968 = torch.ops.aten.slice_scatter.default(slice_scatter_2935, copy_1255, 1, 26, 27);  slice_scatter_2935 = copy_1255 = None
        slice_12358 = torch.ops.aten.slice.Tensor(slice_scatter_2938, 1, 26, 27)
        clone_340 = torch.ops.aten.clone.default(slice_12358, memory_format = torch.contiguous_format)
        copy_1257 = torch.ops.aten.copy.default(slice_12358, full_default);  slice_12358 = None
        slice_scatter_2971 = torch.ops.aten.slice_scatter.default(slice_scatter_2938, copy_1257, 1, 26, 27);  slice_scatter_2938 = copy_1257 = None
        slice_12369 = torch.ops.aten.slice.Tensor(slice_scatter_2941, 1, 26, 27)
        clone_341 = torch.ops.aten.clone.default(slice_12369, memory_format = torch.contiguous_format)
        copy_1259 = torch.ops.aten.copy.default(slice_12369, full_default);  slice_12369 = None
        slice_scatter_2974 = torch.ops.aten.slice_scatter.default(slice_scatter_2941, copy_1259, 1, 26, 27);  slice_scatter_2941 = copy_1259 = None
        add_214 = torch.ops.aten.add.Tensor(add_213, clamp_min_130)
        clamp_min_132 = torch.ops.aten.clamp_min.default(add_214, 1e-06)
        div_53 = torch.ops.aten.div.Tensor(add_213, clamp_min_132)
        sub_107 = torch.ops.aten.sub.Tensor(1.0, div_53)
        mul_377 = torch.ops.aten.mul.Tensor(sub_107, add_213)
        ge_185 = torch.ops.aten.ge.Scalar(mul_377, 1e-06);  mul_377 = None
        where_185 = torch.ops.aten.where.self(ge_185, add_1290, full_default_9);  ge_185 = add_1290 = None
        mul_1747 = torch.ops.aten.mul.Tensor(where_185, sub_107);  sub_107 = None
        mul_1748 = torch.ops.aten.mul.Tensor(where_185, add_213);  where_185 = add_213 = None
        neg_111 = torch.ops.aten.neg.default(mul_1748);  mul_1748 = None
        add_1291 = torch.ops.aten.add.Tensor(clone_341, neg_111);  clone_341 = neg_111 = None
        mul_1749 = torch.ops.aten.mul.Tensor(clone_337, exp_53);  clone_337 = exp_53 = None
        add_1292 = torch.ops.aten.add.Tensor(add_1286, mul_1749);  add_1286 = mul_1749 = None
        where_186 = torch.ops.aten.where.self(logical_and_37, add_1292, full_default_9);  logical_and_37 = add_1292 = None
        mul_1750 = torch.ops.aten.mul.Tensor(where_186, 0.02)
        slice_3491 = torch.ops.aten.slice.Tensor(primals_4, 1, 26, 27)
        mul_374 = torch.ops.aten.mul.Tensor(add_208, slice_3491);  add_208 = None
        mul_1751 = torch.ops.aten.mul.Tensor(mul_1750, mul_374);  mul_374 = None
        sub_104 = torch.ops.aten.sub.Tensor(div_52, 1.0)
        mul_1752 = torch.ops.aten.mul.Tensor(mul_1750, sub_104);  mul_1750 = None
        mul_1753 = torch.ops.aten.mul.Tensor(mul_1752, slice_3491);  mul_1752 = slice_3491 = None
        add_1293 = torch.ops.aten.add.Tensor(add_1287, mul_1753);  add_1287 = mul_1753 = None
        div_351 = torch.ops.aten.div.Tensor(div_53, clamp_min_132);  div_53 = None
        neg_112 = torch.ops.aten.neg.default(add_1291)
        mul_1754 = torch.ops.aten.mul.Tensor(neg_112, div_351);  neg_112 = div_351 = None
        div_352 = torch.ops.aten.div.Tensor(add_1291, clamp_min_132);  add_1291 = clamp_min_132 = None
        add_1294 = torch.ops.aten.add.Tensor(mul_1747, div_352);  mul_1747 = div_352 = None
        ge_187 = torch.ops.aten.ge.Scalar(add_214, 1e-06);  add_214 = None
        where_187 = torch.ops.aten.where.self(ge_187, mul_1754, full_default_9);  ge_187 = mul_1754 = None
        add_1295 = torch.ops.aten.add.Tensor(add_1294, where_187);  add_1294 = None
        add_1296 = torch.ops.aten.add.Tensor(clone_338, where_187);  clone_338 = where_187 = None
        mul_1755 = torch.ops.aten.mul.Tensor(add_1295, 0.25)
        add_1297 = torch.ops.aten.add.Tensor(clone_339, mul_1755);  clone_339 = mul_1755 = None
        sub_293 = torch.ops.aten.sub.Tensor(1, sigmoid_26)
        mul_1756 = torch.ops.aten.mul.Tensor(sigmoid_26, sub_293);  sigmoid_26 = sub_293 = None
        mul_1757 = torch.ops.aten.mul.Tensor(add_1297, mul_1756);  add_1297 = mul_1756 = None
        mul_1758 = torch.ops.aten.mul.Tensor(mul_1757, 2.0)
        add_1298 = torch.ops.aten.add.Tensor(add_1288, mul_1758);  add_1288 = mul_1758 = None
        mul_1759 = torch.ops.aten.mul.Tensor(mul_1757, 4.0);  mul_1757 = None
        add_1299 = torch.ops.aten.add.Tensor(add_1289, mul_1759);  add_1289 = mul_1759 = None
        where_188 = torch.ops.aten.where.self(ge_188, add_1298, full_default_9);  ge_188 = add_1298 = None
        mul_1760 = torch.ops.aten.mul.Tensor(where_188, 0.05)
        mul_1761 = torch.ops.aten.mul.Tensor(mul_1760, sub_104);  mul_1760 = sub_104 = None
        add_1300 = torch.ops.aten.add.Tensor(mul_1751, mul_1761);  mul_1751 = None
        add_1301 = torch.ops.aten.add.Tensor(add_1300, mul_1761);  add_1300 = mul_1761 = None
        mul_1763 = torch.ops.aten.mul.Tensor(where_188, 0.95);  where_188 = None
        add_1302 = torch.ops.aten.add.Tensor(clone_340, add_1301);  clone_340 = add_1301 = None
        mul_1764 = torch.ops.aten.mul.Tensor(add_1299, 0.05)
        add_1303 = torch.ops.aten.add.Tensor(add_1302, mul_1764);  add_1302 = mul_1764 = None
        mul_1765 = torch.ops.aten.mul.Tensor(add_1299, 0.95);  add_1299 = None
        convert_element_type_37 = torch.ops.prims.convert_element_type.default(add_1293, torch.bfloat16)
        mul_1766 = torch.ops.aten.mul.Tensor(convert_element_type_37, 0.05);  convert_element_type_37 = None
        mul_1767 = torch.ops.aten.mul.Tensor(add_1293, 0.95);  add_1293 = None
        div_354 = torch.ops.aten.div.Tensor(div_52, clamp_min_130);  div_52 = None
        neg_113 = torch.ops.aten.neg.default(add_1303)
        mul_1768 = torch.ops.aten.mul.Tensor(neg_113, div_354);  neg_113 = div_354 = None
        div_355 = torch.ops.aten.div.Tensor(add_1303, clamp_min_130);  add_1303 = clamp_min_130 = None
        add_1304 = torch.ops.aten.add.Tensor(add_1296, mul_1768);  add_1296 = mul_1768 = None
        slice_scatter_2977 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1766, 1, 26, 27);  mul_1766 = None
        add_1305 = torch.ops.aten.add.Tensor(add_1284, slice_scatter_2977);  add_1284 = slice_scatter_2977 = None
        slice_scatter_2980 = torch.ops.aten.slice_scatter.default(full_default_17, div_355, 1, 26, 27);  div_355 = None
        add_1306 = torch.ops.aten.add.Tensor(add_1285, slice_scatter_2980);  add_1285 = slice_scatter_2980 = None
        ge_189 = torch.ops.aten.ge.Scalar(exp_51, 1e-06)
        where_189 = torch.ops.aten.where.self(ge_189, add_1304, full_default_9);  ge_189 = add_1304 = None
        mul_1769 = torch.ops.aten.mul.Tensor(where_189, exp_51);  where_189 = None
        add_1307 = torch.ops.aten.add.Tensor(where_186, mul_1769);  where_186 = mul_1769 = None
        slice_12380 = torch.ops.aten.slice.Tensor(slice_scatter_2950, 1, 25, 26)
        clone_342 = torch.ops.aten.clone.default(slice_12380, memory_format = torch.contiguous_format)
        copy_1261 = torch.ops.aten.copy.default(slice_12380, full_default);  slice_12380 = None
        slice_scatter_2983 = torch.ops.aten.slice_scatter.default(slice_scatter_2950, copy_1261, 1, 25, 26);  slice_scatter_2950 = copy_1261 = None
        add_1308 = torch.ops.aten.add.Tensor(mul_1767, clone_342);  mul_1767 = clone_342 = None
        slice_12391 = torch.ops.aten.slice.Tensor(slice_scatter_2953, 1, 25, 26)
        clone_343 = torch.ops.aten.clone.default(slice_12391, memory_format = torch.contiguous_format)
        copy_1263 = torch.ops.aten.copy.default(slice_12391, full_default);  slice_12391 = None
        slice_scatter_2986 = torch.ops.aten.slice_scatter.default(slice_scatter_2953, copy_1263, 1, 25, 26);  slice_scatter_2953 = copy_1263 = None
        add_1309 = torch.ops.aten.add.Tensor(mul_1763, clone_343);  mul_1763 = clone_343 = None
        slice_12402 = torch.ops.aten.slice.Tensor(slice_scatter_2956, 1, 25, 26)
        clone_344 = torch.ops.aten.clone.default(slice_12402, memory_format = torch.contiguous_format)
        copy_1265 = torch.ops.aten.copy.default(slice_12402, full_default);  slice_12402 = None
        slice_scatter_2989 = torch.ops.aten.slice_scatter.default(slice_scatter_2956, copy_1265, 1, 25, 26);  slice_scatter_2956 = copy_1265 = None
        add_1310 = torch.ops.aten.add.Tensor(mul_1765, clone_344);  mul_1765 = clone_344 = None
        slice_12413 = torch.ops.aten.slice.Tensor(slice_scatter_2959, 1, 25, 26)
        clone_345 = torch.ops.aten.clone.default(slice_12413, memory_format = torch.contiguous_format)
        copy_1267 = torch.ops.aten.copy.default(slice_12413, full_default);  slice_12413 = None
        slice_scatter_2992 = torch.ops.aten.slice_scatter.default(slice_scatter_2959, copy_1267, 1, 25, 26);  slice_scatter_2959 = copy_1267 = None
        add_1311 = torch.ops.aten.add.Tensor(add_1295, clone_345);  add_1295 = clone_345 = None
        slice_12424 = torch.ops.aten.slice.Tensor(slice_scatter_2962, 1, 25, 26)
        clone_346 = torch.ops.aten.clone.default(slice_12424, memory_format = torch.contiguous_format)
        copy_1269 = torch.ops.aten.copy.default(slice_12424, full_default);  slice_12424 = None
        slice_scatter_2995 = torch.ops.aten.slice_scatter.default(slice_scatter_2962, copy_1269, 1, 25, 26);  slice_scatter_2962 = copy_1269 = None
        slice_12435 = torch.ops.aten.slice.Tensor(slice_scatter_2965, 1, 25, 26)
        clone_347 = torch.ops.aten.clone.default(slice_12435, memory_format = torch.contiguous_format)
        copy_1271 = torch.ops.aten.copy.default(slice_12435, full_default);  slice_12435 = None
        slice_scatter_2998 = torch.ops.aten.slice_scatter.default(slice_scatter_2965, copy_1271, 1, 25, 26);  slice_scatter_2965 = copy_1271 = None
        slice_12446 = torch.ops.aten.slice.Tensor(slice_scatter_2968, 1, 25, 26)
        clone_348 = torch.ops.aten.clone.default(slice_12446, memory_format = torch.contiguous_format)
        copy_1273 = torch.ops.aten.copy.default(slice_12446, full_default);  slice_12446 = None
        slice_scatter_3001 = torch.ops.aten.slice_scatter.default(slice_scatter_2968, copy_1273, 1, 25, 26);  slice_scatter_2968 = copy_1273 = None
        slice_12457 = torch.ops.aten.slice.Tensor(slice_scatter_2971, 1, 25, 26)
        clone_349 = torch.ops.aten.clone.default(slice_12457, memory_format = torch.contiguous_format)
        copy_1275 = torch.ops.aten.copy.default(slice_12457, full_default);  slice_12457 = None
        slice_scatter_3004 = torch.ops.aten.slice_scatter.default(slice_scatter_2971, copy_1275, 1, 25, 26);  slice_scatter_2971 = copy_1275 = None
        slice_12468 = torch.ops.aten.slice.Tensor(slice_scatter_2974, 1, 25, 26)
        clone_350 = torch.ops.aten.clone.default(slice_12468, memory_format = torch.contiguous_format)
        copy_1277 = torch.ops.aten.copy.default(slice_12468, full_default);  slice_12468 = None
        slice_scatter_3007 = torch.ops.aten.slice_scatter.default(slice_scatter_2974, copy_1277, 1, 25, 26);  slice_scatter_2974 = copy_1277 = None
        add_206 = torch.ops.aten.add.Tensor(add_205, clamp_min_125)
        clamp_min_127 = torch.ops.aten.clamp_min.default(add_206, 1e-06)
        div_51 = torch.ops.aten.div.Tensor(add_205, clamp_min_127)
        sub_103 = torch.ops.aten.sub.Tensor(1.0, div_51)
        mul_363 = torch.ops.aten.mul.Tensor(sub_103, add_205)
        ge_190 = torch.ops.aten.ge.Scalar(mul_363, 1e-06);  mul_363 = None
        where_190 = torch.ops.aten.where.self(ge_190, add_1311, full_default_9);  ge_190 = add_1311 = None
        mul_1770 = torch.ops.aten.mul.Tensor(where_190, sub_103);  sub_103 = None
        mul_1771 = torch.ops.aten.mul.Tensor(where_190, add_205);  where_190 = add_205 = None
        neg_114 = torch.ops.aten.neg.default(mul_1771);  mul_1771 = None
        add_1312 = torch.ops.aten.add.Tensor(clone_350, neg_114);  clone_350 = neg_114 = None
        mul_1772 = torch.ops.aten.mul.Tensor(clone_346, exp_51);  clone_346 = exp_51 = None
        add_1313 = torch.ops.aten.add.Tensor(add_1307, mul_1772);  add_1307 = mul_1772 = None
        where_191 = torch.ops.aten.where.self(logical_and_38, add_1313, full_default_9);  logical_and_38 = add_1313 = None
        mul_1773 = torch.ops.aten.mul.Tensor(where_191, 0.02)
        slice_3356 = torch.ops.aten.slice.Tensor(primals_4, 1, 25, 26)
        mul_360 = torch.ops.aten.mul.Tensor(add_200, slice_3356);  add_200 = None
        mul_1774 = torch.ops.aten.mul.Tensor(mul_1773, mul_360);  mul_360 = None
        sub_100 = torch.ops.aten.sub.Tensor(div_50, 1.0)
        mul_1775 = torch.ops.aten.mul.Tensor(mul_1773, sub_100);  mul_1773 = None
        mul_1776 = torch.ops.aten.mul.Tensor(mul_1775, slice_3356);  mul_1775 = slice_3356 = None
        add_1314 = torch.ops.aten.add.Tensor(add_1308, mul_1776);  add_1308 = mul_1776 = None
        div_357 = torch.ops.aten.div.Tensor(div_51, clamp_min_127);  div_51 = None
        neg_115 = torch.ops.aten.neg.default(add_1312)
        mul_1777 = torch.ops.aten.mul.Tensor(neg_115, div_357);  neg_115 = div_357 = None
        div_358 = torch.ops.aten.div.Tensor(add_1312, clamp_min_127);  add_1312 = clamp_min_127 = None
        add_1315 = torch.ops.aten.add.Tensor(mul_1770, div_358);  mul_1770 = div_358 = None
        ge_192 = torch.ops.aten.ge.Scalar(add_206, 1e-06);  add_206 = None
        where_192 = torch.ops.aten.where.self(ge_192, mul_1777, full_default_9);  ge_192 = mul_1777 = None
        add_1316 = torch.ops.aten.add.Tensor(add_1315, where_192);  add_1315 = None
        add_1317 = torch.ops.aten.add.Tensor(clone_347, where_192);  clone_347 = where_192 = None
        mul_1778 = torch.ops.aten.mul.Tensor(add_1316, 0.25)
        add_1318 = torch.ops.aten.add.Tensor(clone_348, mul_1778);  clone_348 = mul_1778 = None
        sub_294 = torch.ops.aten.sub.Tensor(1, sigmoid_25)
        mul_1779 = torch.ops.aten.mul.Tensor(sigmoid_25, sub_294);  sigmoid_25 = sub_294 = None
        mul_1780 = torch.ops.aten.mul.Tensor(add_1318, mul_1779);  add_1318 = mul_1779 = None
        mul_1781 = torch.ops.aten.mul.Tensor(mul_1780, 2.0)
        add_1319 = torch.ops.aten.add.Tensor(add_1309, mul_1781);  add_1309 = mul_1781 = None
        mul_1782 = torch.ops.aten.mul.Tensor(mul_1780, 4.0);  mul_1780 = None
        add_1320 = torch.ops.aten.add.Tensor(add_1310, mul_1782);  add_1310 = mul_1782 = None
        where_193 = torch.ops.aten.where.self(ge_193, add_1319, full_default_9);  ge_193 = add_1319 = None
        mul_1783 = torch.ops.aten.mul.Tensor(where_193, 0.05)
        mul_1784 = torch.ops.aten.mul.Tensor(mul_1783, sub_100);  mul_1783 = sub_100 = None
        add_1321 = torch.ops.aten.add.Tensor(mul_1774, mul_1784);  mul_1774 = None
        add_1322 = torch.ops.aten.add.Tensor(add_1321, mul_1784);  add_1321 = mul_1784 = None
        mul_1786 = torch.ops.aten.mul.Tensor(where_193, 0.95);  where_193 = None
        add_1323 = torch.ops.aten.add.Tensor(clone_349, add_1322);  clone_349 = add_1322 = None
        mul_1787 = torch.ops.aten.mul.Tensor(add_1320, 0.05)
        add_1324 = torch.ops.aten.add.Tensor(add_1323, mul_1787);  add_1323 = mul_1787 = None
        mul_1788 = torch.ops.aten.mul.Tensor(add_1320, 0.95);  add_1320 = None
        convert_element_type_38 = torch.ops.prims.convert_element_type.default(add_1314, torch.bfloat16)
        mul_1789 = torch.ops.aten.mul.Tensor(convert_element_type_38, 0.05);  convert_element_type_38 = None
        mul_1790 = torch.ops.aten.mul.Tensor(add_1314, 0.95);  add_1314 = None
        div_360 = torch.ops.aten.div.Tensor(div_50, clamp_min_125);  div_50 = None
        neg_116 = torch.ops.aten.neg.default(add_1324)
        mul_1791 = torch.ops.aten.mul.Tensor(neg_116, div_360);  neg_116 = div_360 = None
        div_361 = torch.ops.aten.div.Tensor(add_1324, clamp_min_125);  add_1324 = clamp_min_125 = None
        add_1325 = torch.ops.aten.add.Tensor(add_1317, mul_1791);  add_1317 = mul_1791 = None
        slice_scatter_3010 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1789, 1, 25, 26);  mul_1789 = None
        add_1326 = torch.ops.aten.add.Tensor(add_1305, slice_scatter_3010);  add_1305 = slice_scatter_3010 = None
        slice_scatter_3013 = torch.ops.aten.slice_scatter.default(full_default_17, div_361, 1, 25, 26);  div_361 = None
        add_1327 = torch.ops.aten.add.Tensor(add_1306, slice_scatter_3013);  add_1306 = slice_scatter_3013 = None
        ge_194 = torch.ops.aten.ge.Scalar(exp_49, 1e-06)
        where_194 = torch.ops.aten.where.self(ge_194, add_1325, full_default_9);  ge_194 = add_1325 = None
        mul_1792 = torch.ops.aten.mul.Tensor(where_194, exp_49);  where_194 = None
        add_1328 = torch.ops.aten.add.Tensor(where_191, mul_1792);  where_191 = mul_1792 = None
        slice_12479 = torch.ops.aten.slice.Tensor(slice_scatter_2983, 1, 24, 25)
        clone_351 = torch.ops.aten.clone.default(slice_12479, memory_format = torch.contiguous_format)
        copy_1279 = torch.ops.aten.copy.default(slice_12479, full_default);  slice_12479 = None
        slice_scatter_3016 = torch.ops.aten.slice_scatter.default(slice_scatter_2983, copy_1279, 1, 24, 25);  slice_scatter_2983 = copy_1279 = None
        add_1329 = torch.ops.aten.add.Tensor(mul_1790, clone_351);  mul_1790 = clone_351 = None
        slice_12490 = torch.ops.aten.slice.Tensor(slice_scatter_2986, 1, 24, 25)
        clone_352 = torch.ops.aten.clone.default(slice_12490, memory_format = torch.contiguous_format)
        copy_1281 = torch.ops.aten.copy.default(slice_12490, full_default);  slice_12490 = None
        slice_scatter_3019 = torch.ops.aten.slice_scatter.default(slice_scatter_2986, copy_1281, 1, 24, 25);  slice_scatter_2986 = copy_1281 = None
        add_1330 = torch.ops.aten.add.Tensor(mul_1786, clone_352);  mul_1786 = clone_352 = None
        slice_12501 = torch.ops.aten.slice.Tensor(slice_scatter_2989, 1, 24, 25)
        clone_353 = torch.ops.aten.clone.default(slice_12501, memory_format = torch.contiguous_format)
        copy_1283 = torch.ops.aten.copy.default(slice_12501, full_default);  slice_12501 = None
        slice_scatter_3022 = torch.ops.aten.slice_scatter.default(slice_scatter_2989, copy_1283, 1, 24, 25);  slice_scatter_2989 = copy_1283 = None
        add_1331 = torch.ops.aten.add.Tensor(mul_1788, clone_353);  mul_1788 = clone_353 = None
        slice_12512 = torch.ops.aten.slice.Tensor(slice_scatter_2992, 1, 24, 25)
        clone_354 = torch.ops.aten.clone.default(slice_12512, memory_format = torch.contiguous_format)
        copy_1285 = torch.ops.aten.copy.default(slice_12512, full_default);  slice_12512 = None
        slice_scatter_3025 = torch.ops.aten.slice_scatter.default(slice_scatter_2992, copy_1285, 1, 24, 25);  slice_scatter_2992 = copy_1285 = None
        add_1332 = torch.ops.aten.add.Tensor(add_1316, clone_354);  add_1316 = clone_354 = None
        slice_12523 = torch.ops.aten.slice.Tensor(slice_scatter_2995, 1, 24, 25)
        clone_355 = torch.ops.aten.clone.default(slice_12523, memory_format = torch.contiguous_format)
        copy_1287 = torch.ops.aten.copy.default(slice_12523, full_default);  slice_12523 = None
        slice_scatter_3028 = torch.ops.aten.slice_scatter.default(slice_scatter_2995, copy_1287, 1, 24, 25);  slice_scatter_2995 = copy_1287 = None
        slice_12534 = torch.ops.aten.slice.Tensor(slice_scatter_2998, 1, 24, 25)
        clone_356 = torch.ops.aten.clone.default(slice_12534, memory_format = torch.contiguous_format)
        copy_1289 = torch.ops.aten.copy.default(slice_12534, full_default);  slice_12534 = None
        slice_scatter_3031 = torch.ops.aten.slice_scatter.default(slice_scatter_2998, copy_1289, 1, 24, 25);  slice_scatter_2998 = copy_1289 = None
        slice_12545 = torch.ops.aten.slice.Tensor(slice_scatter_3001, 1, 24, 25)
        clone_357 = torch.ops.aten.clone.default(slice_12545, memory_format = torch.contiguous_format)
        copy_1291 = torch.ops.aten.copy.default(slice_12545, full_default);  slice_12545 = None
        slice_scatter_3034 = torch.ops.aten.slice_scatter.default(slice_scatter_3001, copy_1291, 1, 24, 25);  slice_scatter_3001 = copy_1291 = None
        slice_12556 = torch.ops.aten.slice.Tensor(slice_scatter_3004, 1, 24, 25)
        clone_358 = torch.ops.aten.clone.default(slice_12556, memory_format = torch.contiguous_format)
        copy_1293 = torch.ops.aten.copy.default(slice_12556, full_default);  slice_12556 = None
        slice_scatter_3037 = torch.ops.aten.slice_scatter.default(slice_scatter_3004, copy_1293, 1, 24, 25);  slice_scatter_3004 = copy_1293 = None
        slice_12567 = torch.ops.aten.slice.Tensor(slice_scatter_3007, 1, 24, 25)
        clone_359 = torch.ops.aten.clone.default(slice_12567, memory_format = torch.contiguous_format)
        copy_1295 = torch.ops.aten.copy.default(slice_12567, full_default);  slice_12567 = None
        slice_scatter_3040 = torch.ops.aten.slice_scatter.default(slice_scatter_3007, copy_1295, 1, 24, 25);  slice_scatter_3007 = copy_1295 = None
        add_198 = torch.ops.aten.add.Tensor(add_197, clamp_min_120)
        clamp_min_122 = torch.ops.aten.clamp_min.default(add_198, 1e-06)
        div_49 = torch.ops.aten.div.Tensor(add_197, clamp_min_122)
        sub_99 = torch.ops.aten.sub.Tensor(1.0, div_49)
        mul_349 = torch.ops.aten.mul.Tensor(sub_99, add_197)
        ge_195 = torch.ops.aten.ge.Scalar(mul_349, 1e-06);  mul_349 = None
        where_195 = torch.ops.aten.where.self(ge_195, add_1332, full_default_9);  ge_195 = add_1332 = None
        mul_1793 = torch.ops.aten.mul.Tensor(where_195, sub_99);  sub_99 = None
        mul_1794 = torch.ops.aten.mul.Tensor(where_195, add_197);  where_195 = add_197 = None
        neg_117 = torch.ops.aten.neg.default(mul_1794);  mul_1794 = None
        add_1333 = torch.ops.aten.add.Tensor(clone_359, neg_117);  clone_359 = neg_117 = None
        mul_1795 = torch.ops.aten.mul.Tensor(clone_355, exp_49);  clone_355 = exp_49 = None
        add_1334 = torch.ops.aten.add.Tensor(add_1328, mul_1795);  add_1328 = mul_1795 = None
        where_196 = torch.ops.aten.where.self(logical_and_39, add_1334, full_default_9);  logical_and_39 = add_1334 = None
        mul_1796 = torch.ops.aten.mul.Tensor(where_196, 0.02)
        slice_3221 = torch.ops.aten.slice.Tensor(primals_4, 1, 24, 25)
        mul_346 = torch.ops.aten.mul.Tensor(add_192, slice_3221);  add_192 = None
        mul_1797 = torch.ops.aten.mul.Tensor(mul_1796, mul_346);  mul_346 = None
        sub_96 = torch.ops.aten.sub.Tensor(div_48, 1.0)
        mul_1798 = torch.ops.aten.mul.Tensor(mul_1796, sub_96);  mul_1796 = None
        mul_1799 = torch.ops.aten.mul.Tensor(mul_1798, slice_3221);  mul_1798 = slice_3221 = None
        add_1335 = torch.ops.aten.add.Tensor(add_1329, mul_1799);  add_1329 = mul_1799 = None
        div_363 = torch.ops.aten.div.Tensor(div_49, clamp_min_122);  div_49 = None
        neg_118 = torch.ops.aten.neg.default(add_1333)
        mul_1800 = torch.ops.aten.mul.Tensor(neg_118, div_363);  neg_118 = div_363 = None
        div_364 = torch.ops.aten.div.Tensor(add_1333, clamp_min_122);  add_1333 = clamp_min_122 = None
        add_1336 = torch.ops.aten.add.Tensor(mul_1793, div_364);  mul_1793 = div_364 = None
        ge_197 = torch.ops.aten.ge.Scalar(add_198, 1e-06);  add_198 = None
        where_197 = torch.ops.aten.where.self(ge_197, mul_1800, full_default_9);  ge_197 = mul_1800 = None
        add_1337 = torch.ops.aten.add.Tensor(add_1336, where_197);  add_1336 = None
        add_1338 = torch.ops.aten.add.Tensor(clone_356, where_197);  clone_356 = where_197 = None
        mul_1801 = torch.ops.aten.mul.Tensor(add_1337, 0.25)
        add_1339 = torch.ops.aten.add.Tensor(clone_357, mul_1801);  clone_357 = mul_1801 = None
        sub_295 = torch.ops.aten.sub.Tensor(1, sigmoid_24)
        mul_1802 = torch.ops.aten.mul.Tensor(sigmoid_24, sub_295);  sigmoid_24 = sub_295 = None
        mul_1803 = torch.ops.aten.mul.Tensor(add_1339, mul_1802);  add_1339 = mul_1802 = None
        mul_1804 = torch.ops.aten.mul.Tensor(mul_1803, 2.0)
        add_1340 = torch.ops.aten.add.Tensor(add_1330, mul_1804);  add_1330 = mul_1804 = None
        mul_1805 = torch.ops.aten.mul.Tensor(mul_1803, 4.0);  mul_1803 = None
        add_1341 = torch.ops.aten.add.Tensor(add_1331, mul_1805);  add_1331 = mul_1805 = None
        where_198 = torch.ops.aten.where.self(ge_198, add_1340, full_default_9);  ge_198 = add_1340 = None
        mul_1806 = torch.ops.aten.mul.Tensor(where_198, 0.05)
        mul_1807 = torch.ops.aten.mul.Tensor(mul_1806, sub_96);  mul_1806 = sub_96 = None
        add_1342 = torch.ops.aten.add.Tensor(mul_1797, mul_1807);  mul_1797 = None
        add_1343 = torch.ops.aten.add.Tensor(add_1342, mul_1807);  add_1342 = mul_1807 = None
        mul_1809 = torch.ops.aten.mul.Tensor(where_198, 0.95);  where_198 = None
        add_1344 = torch.ops.aten.add.Tensor(clone_358, add_1343);  clone_358 = add_1343 = None
        mul_1810 = torch.ops.aten.mul.Tensor(add_1341, 0.05)
        add_1345 = torch.ops.aten.add.Tensor(add_1344, mul_1810);  add_1344 = mul_1810 = None
        mul_1811 = torch.ops.aten.mul.Tensor(add_1341, 0.95);  add_1341 = None
        convert_element_type_39 = torch.ops.prims.convert_element_type.default(add_1335, torch.bfloat16)
        mul_1812 = torch.ops.aten.mul.Tensor(convert_element_type_39, 0.05);  convert_element_type_39 = None
        mul_1813 = torch.ops.aten.mul.Tensor(add_1335, 0.95);  add_1335 = None
        div_366 = torch.ops.aten.div.Tensor(div_48, clamp_min_120);  div_48 = None
        neg_119 = torch.ops.aten.neg.default(add_1345)
        mul_1814 = torch.ops.aten.mul.Tensor(neg_119, div_366);  neg_119 = div_366 = None
        div_367 = torch.ops.aten.div.Tensor(add_1345, clamp_min_120);  add_1345 = clamp_min_120 = None
        add_1346 = torch.ops.aten.add.Tensor(add_1338, mul_1814);  add_1338 = mul_1814 = None
        slice_scatter_3043 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1812, 1, 24, 25);  mul_1812 = None
        add_1347 = torch.ops.aten.add.Tensor(add_1326, slice_scatter_3043);  add_1326 = slice_scatter_3043 = None
        slice_scatter_3046 = torch.ops.aten.slice_scatter.default(full_default_17, div_367, 1, 24, 25);  div_367 = None
        add_1348 = torch.ops.aten.add.Tensor(add_1327, slice_scatter_3046);  add_1327 = slice_scatter_3046 = None
        ge_199 = torch.ops.aten.ge.Scalar(exp_47, 1e-06)
        where_199 = torch.ops.aten.where.self(ge_199, add_1346, full_default_9);  ge_199 = add_1346 = None
        mul_1815 = torch.ops.aten.mul.Tensor(where_199, exp_47);  where_199 = None
        add_1349 = torch.ops.aten.add.Tensor(where_196, mul_1815);  where_196 = mul_1815 = None
        slice_12578 = torch.ops.aten.slice.Tensor(slice_scatter_3016, 1, 23, 24)
        clone_360 = torch.ops.aten.clone.default(slice_12578, memory_format = torch.contiguous_format)
        copy_1297 = torch.ops.aten.copy.default(slice_12578, full_default);  slice_12578 = None
        slice_scatter_3049 = torch.ops.aten.slice_scatter.default(slice_scatter_3016, copy_1297, 1, 23, 24);  slice_scatter_3016 = copy_1297 = None
        add_1350 = torch.ops.aten.add.Tensor(mul_1813, clone_360);  mul_1813 = clone_360 = None
        slice_12589 = torch.ops.aten.slice.Tensor(slice_scatter_3019, 1, 23, 24)
        clone_361 = torch.ops.aten.clone.default(slice_12589, memory_format = torch.contiguous_format)
        copy_1299 = torch.ops.aten.copy.default(slice_12589, full_default);  slice_12589 = None
        slice_scatter_3052 = torch.ops.aten.slice_scatter.default(slice_scatter_3019, copy_1299, 1, 23, 24);  slice_scatter_3019 = copy_1299 = None
        add_1351 = torch.ops.aten.add.Tensor(mul_1809, clone_361);  mul_1809 = clone_361 = None
        slice_12600 = torch.ops.aten.slice.Tensor(slice_scatter_3022, 1, 23, 24)
        clone_362 = torch.ops.aten.clone.default(slice_12600, memory_format = torch.contiguous_format)
        copy_1301 = torch.ops.aten.copy.default(slice_12600, full_default);  slice_12600 = None
        slice_scatter_3055 = torch.ops.aten.slice_scatter.default(slice_scatter_3022, copy_1301, 1, 23, 24);  slice_scatter_3022 = copy_1301 = None
        add_1352 = torch.ops.aten.add.Tensor(mul_1811, clone_362);  mul_1811 = clone_362 = None
        slice_12611 = torch.ops.aten.slice.Tensor(slice_scatter_3025, 1, 23, 24)
        clone_363 = torch.ops.aten.clone.default(slice_12611, memory_format = torch.contiguous_format)
        copy_1303 = torch.ops.aten.copy.default(slice_12611, full_default);  slice_12611 = None
        slice_scatter_3058 = torch.ops.aten.slice_scatter.default(slice_scatter_3025, copy_1303, 1, 23, 24);  slice_scatter_3025 = copy_1303 = None
        add_1353 = torch.ops.aten.add.Tensor(add_1337, clone_363);  add_1337 = clone_363 = None
        slice_12622 = torch.ops.aten.slice.Tensor(slice_scatter_3028, 1, 23, 24)
        clone_364 = torch.ops.aten.clone.default(slice_12622, memory_format = torch.contiguous_format)
        copy_1305 = torch.ops.aten.copy.default(slice_12622, full_default);  slice_12622 = None
        slice_scatter_3061 = torch.ops.aten.slice_scatter.default(slice_scatter_3028, copy_1305, 1, 23, 24);  slice_scatter_3028 = copy_1305 = None
        slice_12633 = torch.ops.aten.slice.Tensor(slice_scatter_3031, 1, 23, 24)
        clone_365 = torch.ops.aten.clone.default(slice_12633, memory_format = torch.contiguous_format)
        copy_1307 = torch.ops.aten.copy.default(slice_12633, full_default);  slice_12633 = None
        slice_scatter_3064 = torch.ops.aten.slice_scatter.default(slice_scatter_3031, copy_1307, 1, 23, 24);  slice_scatter_3031 = copy_1307 = None
        slice_12644 = torch.ops.aten.slice.Tensor(slice_scatter_3034, 1, 23, 24)
        clone_366 = torch.ops.aten.clone.default(slice_12644, memory_format = torch.contiguous_format)
        copy_1309 = torch.ops.aten.copy.default(slice_12644, full_default);  slice_12644 = None
        slice_scatter_3067 = torch.ops.aten.slice_scatter.default(slice_scatter_3034, copy_1309, 1, 23, 24);  slice_scatter_3034 = copy_1309 = None
        slice_12655 = torch.ops.aten.slice.Tensor(slice_scatter_3037, 1, 23, 24)
        clone_367 = torch.ops.aten.clone.default(slice_12655, memory_format = torch.contiguous_format)
        copy_1311 = torch.ops.aten.copy.default(slice_12655, full_default);  slice_12655 = None
        slice_scatter_3070 = torch.ops.aten.slice_scatter.default(slice_scatter_3037, copy_1311, 1, 23, 24);  slice_scatter_3037 = copy_1311 = None
        slice_12666 = torch.ops.aten.slice.Tensor(slice_scatter_3040, 1, 23, 24)
        clone_368 = torch.ops.aten.clone.default(slice_12666, memory_format = torch.contiguous_format)
        copy_1313 = torch.ops.aten.copy.default(slice_12666, full_default);  slice_12666 = None
        slice_scatter_3073 = torch.ops.aten.slice_scatter.default(slice_scatter_3040, copy_1313, 1, 23, 24);  slice_scatter_3040 = copy_1313 = None
        add_190 = torch.ops.aten.add.Tensor(add_189, clamp_min_115)
        clamp_min_117 = torch.ops.aten.clamp_min.default(add_190, 1e-06)
        div_47 = torch.ops.aten.div.Tensor(add_189, clamp_min_117)
        sub_95 = torch.ops.aten.sub.Tensor(1.0, div_47)
        mul_335 = torch.ops.aten.mul.Tensor(sub_95, add_189)
        ge_200 = torch.ops.aten.ge.Scalar(mul_335, 1e-06);  mul_335 = None
        where_200 = torch.ops.aten.where.self(ge_200, add_1353, full_default_9);  ge_200 = add_1353 = None
        mul_1816 = torch.ops.aten.mul.Tensor(where_200, sub_95);  sub_95 = None
        mul_1817 = torch.ops.aten.mul.Tensor(where_200, add_189);  where_200 = add_189 = None
        neg_120 = torch.ops.aten.neg.default(mul_1817);  mul_1817 = None
        add_1354 = torch.ops.aten.add.Tensor(clone_368, neg_120);  clone_368 = neg_120 = None
        mul_1818 = torch.ops.aten.mul.Tensor(clone_364, exp_47);  clone_364 = exp_47 = None
        add_1355 = torch.ops.aten.add.Tensor(add_1349, mul_1818);  add_1349 = mul_1818 = None
        where_201 = torch.ops.aten.where.self(logical_and_40, add_1355, full_default_9);  logical_and_40 = add_1355 = None
        mul_1819 = torch.ops.aten.mul.Tensor(where_201, 0.02)
        slice_3086 = torch.ops.aten.slice.Tensor(primals_4, 1, 23, 24)
        mul_332 = torch.ops.aten.mul.Tensor(add_184, slice_3086);  add_184 = None
        mul_1820 = torch.ops.aten.mul.Tensor(mul_1819, mul_332);  mul_332 = None
        sub_92 = torch.ops.aten.sub.Tensor(div_46, 1.0)
        mul_1821 = torch.ops.aten.mul.Tensor(mul_1819, sub_92);  mul_1819 = None
        mul_1822 = torch.ops.aten.mul.Tensor(mul_1821, slice_3086);  mul_1821 = slice_3086 = None
        add_1356 = torch.ops.aten.add.Tensor(add_1350, mul_1822);  add_1350 = mul_1822 = None
        div_369 = torch.ops.aten.div.Tensor(div_47, clamp_min_117);  div_47 = None
        neg_121 = torch.ops.aten.neg.default(add_1354)
        mul_1823 = torch.ops.aten.mul.Tensor(neg_121, div_369);  neg_121 = div_369 = None
        div_370 = torch.ops.aten.div.Tensor(add_1354, clamp_min_117);  add_1354 = clamp_min_117 = None
        add_1357 = torch.ops.aten.add.Tensor(mul_1816, div_370);  mul_1816 = div_370 = None
        ge_202 = torch.ops.aten.ge.Scalar(add_190, 1e-06);  add_190 = None
        where_202 = torch.ops.aten.where.self(ge_202, mul_1823, full_default_9);  ge_202 = mul_1823 = None
        add_1358 = torch.ops.aten.add.Tensor(add_1357, where_202);  add_1357 = None
        add_1359 = torch.ops.aten.add.Tensor(clone_365, where_202);  clone_365 = where_202 = None
        mul_1824 = torch.ops.aten.mul.Tensor(add_1358, 0.25)
        add_1360 = torch.ops.aten.add.Tensor(clone_366, mul_1824);  clone_366 = mul_1824 = None
        sub_296 = torch.ops.aten.sub.Tensor(1, sigmoid_23)
        mul_1825 = torch.ops.aten.mul.Tensor(sigmoid_23, sub_296);  sigmoid_23 = sub_296 = None
        mul_1826 = torch.ops.aten.mul.Tensor(add_1360, mul_1825);  add_1360 = mul_1825 = None
        mul_1827 = torch.ops.aten.mul.Tensor(mul_1826, 2.0)
        add_1361 = torch.ops.aten.add.Tensor(add_1351, mul_1827);  add_1351 = mul_1827 = None
        mul_1828 = torch.ops.aten.mul.Tensor(mul_1826, 4.0);  mul_1826 = None
        add_1362 = torch.ops.aten.add.Tensor(add_1352, mul_1828);  add_1352 = mul_1828 = None
        where_203 = torch.ops.aten.where.self(ge_203, add_1361, full_default_9);  ge_203 = add_1361 = None
        mul_1829 = torch.ops.aten.mul.Tensor(where_203, 0.05)
        mul_1830 = torch.ops.aten.mul.Tensor(mul_1829, sub_92);  mul_1829 = sub_92 = None
        add_1363 = torch.ops.aten.add.Tensor(mul_1820, mul_1830);  mul_1820 = None
        add_1364 = torch.ops.aten.add.Tensor(add_1363, mul_1830);  add_1363 = mul_1830 = None
        mul_1832 = torch.ops.aten.mul.Tensor(where_203, 0.95);  where_203 = None
        add_1365 = torch.ops.aten.add.Tensor(clone_367, add_1364);  clone_367 = add_1364 = None
        mul_1833 = torch.ops.aten.mul.Tensor(add_1362, 0.05)
        add_1366 = torch.ops.aten.add.Tensor(add_1365, mul_1833);  add_1365 = mul_1833 = None
        mul_1834 = torch.ops.aten.mul.Tensor(add_1362, 0.95);  add_1362 = None
        convert_element_type_40 = torch.ops.prims.convert_element_type.default(add_1356, torch.bfloat16)
        mul_1835 = torch.ops.aten.mul.Tensor(convert_element_type_40, 0.05);  convert_element_type_40 = None
        mul_1836 = torch.ops.aten.mul.Tensor(add_1356, 0.95);  add_1356 = None
        div_372 = torch.ops.aten.div.Tensor(div_46, clamp_min_115);  div_46 = None
        neg_122 = torch.ops.aten.neg.default(add_1366)
        mul_1837 = torch.ops.aten.mul.Tensor(neg_122, div_372);  neg_122 = div_372 = None
        div_373 = torch.ops.aten.div.Tensor(add_1366, clamp_min_115);  add_1366 = clamp_min_115 = None
        add_1367 = torch.ops.aten.add.Tensor(add_1359, mul_1837);  add_1359 = mul_1837 = None
        slice_scatter_3076 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1835, 1, 23, 24);  mul_1835 = None
        add_1368 = torch.ops.aten.add.Tensor(add_1347, slice_scatter_3076);  add_1347 = slice_scatter_3076 = None
        slice_scatter_3079 = torch.ops.aten.slice_scatter.default(full_default_17, div_373, 1, 23, 24);  div_373 = None
        add_1369 = torch.ops.aten.add.Tensor(add_1348, slice_scatter_3079);  add_1348 = slice_scatter_3079 = None
        ge_204 = torch.ops.aten.ge.Scalar(exp_45, 1e-06)
        where_204 = torch.ops.aten.where.self(ge_204, add_1367, full_default_9);  ge_204 = add_1367 = None
        mul_1838 = torch.ops.aten.mul.Tensor(where_204, exp_45);  where_204 = None
        add_1370 = torch.ops.aten.add.Tensor(where_201, mul_1838);  where_201 = mul_1838 = None
        slice_12677 = torch.ops.aten.slice.Tensor(slice_scatter_3049, 1, 22, 23)
        clone_369 = torch.ops.aten.clone.default(slice_12677, memory_format = torch.contiguous_format)
        copy_1315 = torch.ops.aten.copy.default(slice_12677, full_default);  slice_12677 = None
        slice_scatter_3082 = torch.ops.aten.slice_scatter.default(slice_scatter_3049, copy_1315, 1, 22, 23);  slice_scatter_3049 = copy_1315 = None
        add_1371 = torch.ops.aten.add.Tensor(mul_1836, clone_369);  mul_1836 = clone_369 = None
        slice_12688 = torch.ops.aten.slice.Tensor(slice_scatter_3052, 1, 22, 23)
        clone_370 = torch.ops.aten.clone.default(slice_12688, memory_format = torch.contiguous_format)
        copy_1317 = torch.ops.aten.copy.default(slice_12688, full_default);  slice_12688 = None
        slice_scatter_3085 = torch.ops.aten.slice_scatter.default(slice_scatter_3052, copy_1317, 1, 22, 23);  slice_scatter_3052 = copy_1317 = None
        add_1372 = torch.ops.aten.add.Tensor(mul_1832, clone_370);  mul_1832 = clone_370 = None
        slice_12699 = torch.ops.aten.slice.Tensor(slice_scatter_3055, 1, 22, 23)
        clone_371 = torch.ops.aten.clone.default(slice_12699, memory_format = torch.contiguous_format)
        copy_1319 = torch.ops.aten.copy.default(slice_12699, full_default);  slice_12699 = None
        slice_scatter_3088 = torch.ops.aten.slice_scatter.default(slice_scatter_3055, copy_1319, 1, 22, 23);  slice_scatter_3055 = copy_1319 = None
        add_1373 = torch.ops.aten.add.Tensor(mul_1834, clone_371);  mul_1834 = clone_371 = None
        slice_12710 = torch.ops.aten.slice.Tensor(slice_scatter_3058, 1, 22, 23)
        clone_372 = torch.ops.aten.clone.default(slice_12710, memory_format = torch.contiguous_format)
        copy_1321 = torch.ops.aten.copy.default(slice_12710, full_default);  slice_12710 = None
        slice_scatter_3091 = torch.ops.aten.slice_scatter.default(slice_scatter_3058, copy_1321, 1, 22, 23);  slice_scatter_3058 = copy_1321 = None
        add_1374 = torch.ops.aten.add.Tensor(add_1358, clone_372);  add_1358 = clone_372 = None
        slice_12721 = torch.ops.aten.slice.Tensor(slice_scatter_3061, 1, 22, 23)
        clone_373 = torch.ops.aten.clone.default(slice_12721, memory_format = torch.contiguous_format)
        copy_1323 = torch.ops.aten.copy.default(slice_12721, full_default);  slice_12721 = None
        slice_scatter_3094 = torch.ops.aten.slice_scatter.default(slice_scatter_3061, copy_1323, 1, 22, 23);  slice_scatter_3061 = copy_1323 = None
        slice_12732 = torch.ops.aten.slice.Tensor(slice_scatter_3064, 1, 22, 23)
        clone_374 = torch.ops.aten.clone.default(slice_12732, memory_format = torch.contiguous_format)
        copy_1325 = torch.ops.aten.copy.default(slice_12732, full_default);  slice_12732 = None
        slice_scatter_3097 = torch.ops.aten.slice_scatter.default(slice_scatter_3064, copy_1325, 1, 22, 23);  slice_scatter_3064 = copy_1325 = None
        slice_12743 = torch.ops.aten.slice.Tensor(slice_scatter_3067, 1, 22, 23)
        clone_375 = torch.ops.aten.clone.default(slice_12743, memory_format = torch.contiguous_format)
        copy_1327 = torch.ops.aten.copy.default(slice_12743, full_default);  slice_12743 = None
        slice_scatter_3100 = torch.ops.aten.slice_scatter.default(slice_scatter_3067, copy_1327, 1, 22, 23);  slice_scatter_3067 = copy_1327 = None
        slice_12754 = torch.ops.aten.slice.Tensor(slice_scatter_3070, 1, 22, 23)
        clone_376 = torch.ops.aten.clone.default(slice_12754, memory_format = torch.contiguous_format)
        copy_1329 = torch.ops.aten.copy.default(slice_12754, full_default);  slice_12754 = None
        slice_scatter_3103 = torch.ops.aten.slice_scatter.default(slice_scatter_3070, copy_1329, 1, 22, 23);  slice_scatter_3070 = copy_1329 = None
        slice_12765 = torch.ops.aten.slice.Tensor(slice_scatter_3073, 1, 22, 23)
        clone_377 = torch.ops.aten.clone.default(slice_12765, memory_format = torch.contiguous_format)
        copy_1331 = torch.ops.aten.copy.default(slice_12765, full_default);  slice_12765 = None
        slice_scatter_3106 = torch.ops.aten.slice_scatter.default(slice_scatter_3073, copy_1331, 1, 22, 23);  slice_scatter_3073 = copy_1331 = None
        add_182 = torch.ops.aten.add.Tensor(add_181, clamp_min_110)
        clamp_min_112 = torch.ops.aten.clamp_min.default(add_182, 1e-06)
        div_45 = torch.ops.aten.div.Tensor(add_181, clamp_min_112)
        sub_91 = torch.ops.aten.sub.Tensor(1.0, div_45)
        mul_321 = torch.ops.aten.mul.Tensor(sub_91, add_181)
        ge_205 = torch.ops.aten.ge.Scalar(mul_321, 1e-06);  mul_321 = None
        where_205 = torch.ops.aten.where.self(ge_205, add_1374, full_default_9);  ge_205 = add_1374 = None
        mul_1839 = torch.ops.aten.mul.Tensor(where_205, sub_91);  sub_91 = None
        mul_1840 = torch.ops.aten.mul.Tensor(where_205, add_181);  where_205 = add_181 = None
        neg_123 = torch.ops.aten.neg.default(mul_1840);  mul_1840 = None
        add_1375 = torch.ops.aten.add.Tensor(clone_377, neg_123);  clone_377 = neg_123 = None
        mul_1841 = torch.ops.aten.mul.Tensor(clone_373, exp_45);  clone_373 = exp_45 = None
        add_1376 = torch.ops.aten.add.Tensor(add_1370, mul_1841);  add_1370 = mul_1841 = None
        where_206 = torch.ops.aten.where.self(logical_and_41, add_1376, full_default_9);  logical_and_41 = add_1376 = None
        mul_1842 = torch.ops.aten.mul.Tensor(where_206, 0.02)
        slice_2951 = torch.ops.aten.slice.Tensor(primals_4, 1, 22, 23)
        mul_318 = torch.ops.aten.mul.Tensor(add_176, slice_2951);  add_176 = None
        mul_1843 = torch.ops.aten.mul.Tensor(mul_1842, mul_318);  mul_318 = None
        sub_88 = torch.ops.aten.sub.Tensor(div_44, 1.0)
        mul_1844 = torch.ops.aten.mul.Tensor(mul_1842, sub_88);  mul_1842 = None
        mul_1845 = torch.ops.aten.mul.Tensor(mul_1844, slice_2951);  mul_1844 = slice_2951 = None
        add_1377 = torch.ops.aten.add.Tensor(add_1371, mul_1845);  add_1371 = mul_1845 = None
        div_375 = torch.ops.aten.div.Tensor(div_45, clamp_min_112);  div_45 = None
        neg_124 = torch.ops.aten.neg.default(add_1375)
        mul_1846 = torch.ops.aten.mul.Tensor(neg_124, div_375);  neg_124 = div_375 = None
        div_376 = torch.ops.aten.div.Tensor(add_1375, clamp_min_112);  add_1375 = clamp_min_112 = None
        add_1378 = torch.ops.aten.add.Tensor(mul_1839, div_376);  mul_1839 = div_376 = None
        ge_207 = torch.ops.aten.ge.Scalar(add_182, 1e-06);  add_182 = None
        where_207 = torch.ops.aten.where.self(ge_207, mul_1846, full_default_9);  ge_207 = mul_1846 = None
        add_1379 = torch.ops.aten.add.Tensor(add_1378, where_207);  add_1378 = None
        add_1380 = torch.ops.aten.add.Tensor(clone_374, where_207);  clone_374 = where_207 = None
        mul_1847 = torch.ops.aten.mul.Tensor(add_1379, 0.25)
        add_1381 = torch.ops.aten.add.Tensor(clone_375, mul_1847);  clone_375 = mul_1847 = None
        sub_297 = torch.ops.aten.sub.Tensor(1, sigmoid_22)
        mul_1848 = torch.ops.aten.mul.Tensor(sigmoid_22, sub_297);  sigmoid_22 = sub_297 = None
        mul_1849 = torch.ops.aten.mul.Tensor(add_1381, mul_1848);  add_1381 = mul_1848 = None
        mul_1850 = torch.ops.aten.mul.Tensor(mul_1849, 2.0)
        add_1382 = torch.ops.aten.add.Tensor(add_1372, mul_1850);  add_1372 = mul_1850 = None
        mul_1851 = torch.ops.aten.mul.Tensor(mul_1849, 4.0);  mul_1849 = None
        add_1383 = torch.ops.aten.add.Tensor(add_1373, mul_1851);  add_1373 = mul_1851 = None
        where_208 = torch.ops.aten.where.self(ge_208, add_1382, full_default_9);  ge_208 = add_1382 = None
        mul_1852 = torch.ops.aten.mul.Tensor(where_208, 0.05)
        mul_1853 = torch.ops.aten.mul.Tensor(mul_1852, sub_88);  mul_1852 = sub_88 = None
        add_1384 = torch.ops.aten.add.Tensor(mul_1843, mul_1853);  mul_1843 = None
        add_1385 = torch.ops.aten.add.Tensor(add_1384, mul_1853);  add_1384 = mul_1853 = None
        mul_1855 = torch.ops.aten.mul.Tensor(where_208, 0.95);  where_208 = None
        add_1386 = torch.ops.aten.add.Tensor(clone_376, add_1385);  clone_376 = add_1385 = None
        mul_1856 = torch.ops.aten.mul.Tensor(add_1383, 0.05)
        add_1387 = torch.ops.aten.add.Tensor(add_1386, mul_1856);  add_1386 = mul_1856 = None
        mul_1857 = torch.ops.aten.mul.Tensor(add_1383, 0.95);  add_1383 = None
        convert_element_type_41 = torch.ops.prims.convert_element_type.default(add_1377, torch.bfloat16)
        mul_1858 = torch.ops.aten.mul.Tensor(convert_element_type_41, 0.05);  convert_element_type_41 = None
        mul_1859 = torch.ops.aten.mul.Tensor(add_1377, 0.95);  add_1377 = None
        div_378 = torch.ops.aten.div.Tensor(div_44, clamp_min_110);  div_44 = None
        neg_125 = torch.ops.aten.neg.default(add_1387)
        mul_1860 = torch.ops.aten.mul.Tensor(neg_125, div_378);  neg_125 = div_378 = None
        div_379 = torch.ops.aten.div.Tensor(add_1387, clamp_min_110);  add_1387 = clamp_min_110 = None
        add_1388 = torch.ops.aten.add.Tensor(add_1380, mul_1860);  add_1380 = mul_1860 = None
        slice_scatter_3109 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1858, 1, 22, 23);  mul_1858 = None
        add_1389 = torch.ops.aten.add.Tensor(add_1368, slice_scatter_3109);  add_1368 = slice_scatter_3109 = None
        slice_scatter_3112 = torch.ops.aten.slice_scatter.default(full_default_17, div_379, 1, 22, 23);  div_379 = None
        add_1390 = torch.ops.aten.add.Tensor(add_1369, slice_scatter_3112);  add_1369 = slice_scatter_3112 = None
        ge_209 = torch.ops.aten.ge.Scalar(exp_43, 1e-06)
        where_209 = torch.ops.aten.where.self(ge_209, add_1388, full_default_9);  ge_209 = add_1388 = None
        mul_1861 = torch.ops.aten.mul.Tensor(where_209, exp_43);  where_209 = None
        add_1391 = torch.ops.aten.add.Tensor(where_206, mul_1861);  where_206 = mul_1861 = None
        slice_12776 = torch.ops.aten.slice.Tensor(slice_scatter_3082, 1, 21, 22)
        clone_378 = torch.ops.aten.clone.default(slice_12776, memory_format = torch.contiguous_format)
        copy_1333 = torch.ops.aten.copy.default(slice_12776, full_default);  slice_12776 = None
        slice_scatter_3115 = torch.ops.aten.slice_scatter.default(slice_scatter_3082, copy_1333, 1, 21, 22);  slice_scatter_3082 = copy_1333 = None
        add_1392 = torch.ops.aten.add.Tensor(mul_1859, clone_378);  mul_1859 = clone_378 = None
        slice_12787 = torch.ops.aten.slice.Tensor(slice_scatter_3085, 1, 21, 22)
        clone_379 = torch.ops.aten.clone.default(slice_12787, memory_format = torch.contiguous_format)
        copy_1335 = torch.ops.aten.copy.default(slice_12787, full_default);  slice_12787 = None
        slice_scatter_3118 = torch.ops.aten.slice_scatter.default(slice_scatter_3085, copy_1335, 1, 21, 22);  slice_scatter_3085 = copy_1335 = None
        add_1393 = torch.ops.aten.add.Tensor(mul_1855, clone_379);  mul_1855 = clone_379 = None
        slice_12798 = torch.ops.aten.slice.Tensor(slice_scatter_3088, 1, 21, 22)
        clone_380 = torch.ops.aten.clone.default(slice_12798, memory_format = torch.contiguous_format)
        copy_1337 = torch.ops.aten.copy.default(slice_12798, full_default);  slice_12798 = None
        slice_scatter_3121 = torch.ops.aten.slice_scatter.default(slice_scatter_3088, copy_1337, 1, 21, 22);  slice_scatter_3088 = copy_1337 = None
        add_1394 = torch.ops.aten.add.Tensor(mul_1857, clone_380);  mul_1857 = clone_380 = None
        slice_12809 = torch.ops.aten.slice.Tensor(slice_scatter_3091, 1, 21, 22)
        clone_381 = torch.ops.aten.clone.default(slice_12809, memory_format = torch.contiguous_format)
        copy_1339 = torch.ops.aten.copy.default(slice_12809, full_default);  slice_12809 = None
        slice_scatter_3124 = torch.ops.aten.slice_scatter.default(slice_scatter_3091, copy_1339, 1, 21, 22);  slice_scatter_3091 = copy_1339 = None
        add_1395 = torch.ops.aten.add.Tensor(add_1379, clone_381);  add_1379 = clone_381 = None
        slice_12820 = torch.ops.aten.slice.Tensor(slice_scatter_3094, 1, 21, 22)
        clone_382 = torch.ops.aten.clone.default(slice_12820, memory_format = torch.contiguous_format)
        copy_1341 = torch.ops.aten.copy.default(slice_12820, full_default);  slice_12820 = None
        slice_scatter_3127 = torch.ops.aten.slice_scatter.default(slice_scatter_3094, copy_1341, 1, 21, 22);  slice_scatter_3094 = copy_1341 = None
        slice_12831 = torch.ops.aten.slice.Tensor(slice_scatter_3097, 1, 21, 22)
        clone_383 = torch.ops.aten.clone.default(slice_12831, memory_format = torch.contiguous_format)
        copy_1343 = torch.ops.aten.copy.default(slice_12831, full_default);  slice_12831 = None
        slice_scatter_3130 = torch.ops.aten.slice_scatter.default(slice_scatter_3097, copy_1343, 1, 21, 22);  slice_scatter_3097 = copy_1343 = None
        slice_12842 = torch.ops.aten.slice.Tensor(slice_scatter_3100, 1, 21, 22)
        clone_384 = torch.ops.aten.clone.default(slice_12842, memory_format = torch.contiguous_format)
        copy_1345 = torch.ops.aten.copy.default(slice_12842, full_default);  slice_12842 = None
        slice_scatter_3133 = torch.ops.aten.slice_scatter.default(slice_scatter_3100, copy_1345, 1, 21, 22);  slice_scatter_3100 = copy_1345 = None
        slice_12853 = torch.ops.aten.slice.Tensor(slice_scatter_3103, 1, 21, 22)
        clone_385 = torch.ops.aten.clone.default(slice_12853, memory_format = torch.contiguous_format)
        copy_1347 = torch.ops.aten.copy.default(slice_12853, full_default);  slice_12853 = None
        slice_scatter_3136 = torch.ops.aten.slice_scatter.default(slice_scatter_3103, copy_1347, 1, 21, 22);  slice_scatter_3103 = copy_1347 = None
        slice_12864 = torch.ops.aten.slice.Tensor(slice_scatter_3106, 1, 21, 22)
        clone_386 = torch.ops.aten.clone.default(slice_12864, memory_format = torch.contiguous_format)
        copy_1349 = torch.ops.aten.copy.default(slice_12864, full_default);  slice_12864 = None
        slice_scatter_3139 = torch.ops.aten.slice_scatter.default(slice_scatter_3106, copy_1349, 1, 21, 22);  slice_scatter_3106 = copy_1349 = None
        add_174 = torch.ops.aten.add.Tensor(add_173, clamp_min_105)
        clamp_min_107 = torch.ops.aten.clamp_min.default(add_174, 1e-06)
        div_43 = torch.ops.aten.div.Tensor(add_173, clamp_min_107)
        sub_87 = torch.ops.aten.sub.Tensor(1.0, div_43)
        mul_307 = torch.ops.aten.mul.Tensor(sub_87, add_173)
        ge_210 = torch.ops.aten.ge.Scalar(mul_307, 1e-06);  mul_307 = None
        where_210 = torch.ops.aten.where.self(ge_210, add_1395, full_default_9);  ge_210 = add_1395 = None
        mul_1862 = torch.ops.aten.mul.Tensor(where_210, sub_87);  sub_87 = None
        mul_1863 = torch.ops.aten.mul.Tensor(where_210, add_173);  where_210 = add_173 = None
        neg_126 = torch.ops.aten.neg.default(mul_1863);  mul_1863 = None
        add_1396 = torch.ops.aten.add.Tensor(clone_386, neg_126);  clone_386 = neg_126 = None
        mul_1864 = torch.ops.aten.mul.Tensor(clone_382, exp_43);  clone_382 = exp_43 = None
        add_1397 = torch.ops.aten.add.Tensor(add_1391, mul_1864);  add_1391 = mul_1864 = None
        where_211 = torch.ops.aten.where.self(logical_and_42, add_1397, full_default_9);  logical_and_42 = add_1397 = None
        mul_1865 = torch.ops.aten.mul.Tensor(where_211, 0.02)
        slice_2816 = torch.ops.aten.slice.Tensor(primals_4, 1, 21, 22)
        mul_304 = torch.ops.aten.mul.Tensor(add_168, slice_2816);  add_168 = None
        mul_1866 = torch.ops.aten.mul.Tensor(mul_1865, mul_304);  mul_304 = None
        sub_84 = torch.ops.aten.sub.Tensor(div_42, 1.0)
        mul_1867 = torch.ops.aten.mul.Tensor(mul_1865, sub_84);  mul_1865 = None
        mul_1868 = torch.ops.aten.mul.Tensor(mul_1867, slice_2816);  mul_1867 = slice_2816 = None
        add_1398 = torch.ops.aten.add.Tensor(add_1392, mul_1868);  add_1392 = mul_1868 = None
        div_381 = torch.ops.aten.div.Tensor(div_43, clamp_min_107);  div_43 = None
        neg_127 = torch.ops.aten.neg.default(add_1396)
        mul_1869 = torch.ops.aten.mul.Tensor(neg_127, div_381);  neg_127 = div_381 = None
        div_382 = torch.ops.aten.div.Tensor(add_1396, clamp_min_107);  add_1396 = clamp_min_107 = None
        add_1399 = torch.ops.aten.add.Tensor(mul_1862, div_382);  mul_1862 = div_382 = None
        ge_212 = torch.ops.aten.ge.Scalar(add_174, 1e-06);  add_174 = None
        where_212 = torch.ops.aten.where.self(ge_212, mul_1869, full_default_9);  ge_212 = mul_1869 = None
        add_1400 = torch.ops.aten.add.Tensor(add_1399, where_212);  add_1399 = None
        add_1401 = torch.ops.aten.add.Tensor(clone_383, where_212);  clone_383 = where_212 = None
        mul_1870 = torch.ops.aten.mul.Tensor(add_1400, 0.25)
        add_1402 = torch.ops.aten.add.Tensor(clone_384, mul_1870);  clone_384 = mul_1870 = None
        sub_298 = torch.ops.aten.sub.Tensor(1, sigmoid_21)
        mul_1871 = torch.ops.aten.mul.Tensor(sigmoid_21, sub_298);  sigmoid_21 = sub_298 = None
        mul_1872 = torch.ops.aten.mul.Tensor(add_1402, mul_1871);  add_1402 = mul_1871 = None
        mul_1873 = torch.ops.aten.mul.Tensor(mul_1872, 2.0)
        add_1403 = torch.ops.aten.add.Tensor(add_1393, mul_1873);  add_1393 = mul_1873 = None
        mul_1874 = torch.ops.aten.mul.Tensor(mul_1872, 4.0);  mul_1872 = None
        add_1404 = torch.ops.aten.add.Tensor(add_1394, mul_1874);  add_1394 = mul_1874 = None
        where_213 = torch.ops.aten.where.self(ge_213, add_1403, full_default_9);  ge_213 = add_1403 = None
        mul_1875 = torch.ops.aten.mul.Tensor(where_213, 0.05)
        mul_1876 = torch.ops.aten.mul.Tensor(mul_1875, sub_84);  mul_1875 = sub_84 = None
        add_1405 = torch.ops.aten.add.Tensor(mul_1866, mul_1876);  mul_1866 = None
        add_1406 = torch.ops.aten.add.Tensor(add_1405, mul_1876);  add_1405 = mul_1876 = None
        mul_1878 = torch.ops.aten.mul.Tensor(where_213, 0.95);  where_213 = None
        add_1407 = torch.ops.aten.add.Tensor(clone_385, add_1406);  clone_385 = add_1406 = None
        mul_1879 = torch.ops.aten.mul.Tensor(add_1404, 0.05)
        add_1408 = torch.ops.aten.add.Tensor(add_1407, mul_1879);  add_1407 = mul_1879 = None
        mul_1880 = torch.ops.aten.mul.Tensor(add_1404, 0.95);  add_1404 = None
        convert_element_type_42 = torch.ops.prims.convert_element_type.default(add_1398, torch.bfloat16)
        mul_1881 = torch.ops.aten.mul.Tensor(convert_element_type_42, 0.05);  convert_element_type_42 = None
        mul_1882 = torch.ops.aten.mul.Tensor(add_1398, 0.95);  add_1398 = None
        div_384 = torch.ops.aten.div.Tensor(div_42, clamp_min_105);  div_42 = None
        neg_128 = torch.ops.aten.neg.default(add_1408)
        mul_1883 = torch.ops.aten.mul.Tensor(neg_128, div_384);  neg_128 = div_384 = None
        div_385 = torch.ops.aten.div.Tensor(add_1408, clamp_min_105);  add_1408 = clamp_min_105 = None
        add_1409 = torch.ops.aten.add.Tensor(add_1401, mul_1883);  add_1401 = mul_1883 = None
        slice_scatter_3142 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1881, 1, 21, 22);  mul_1881 = None
        add_1410 = torch.ops.aten.add.Tensor(add_1389, slice_scatter_3142);  add_1389 = slice_scatter_3142 = None
        slice_scatter_3145 = torch.ops.aten.slice_scatter.default(full_default_17, div_385, 1, 21, 22);  div_385 = None
        add_1411 = torch.ops.aten.add.Tensor(add_1390, slice_scatter_3145);  add_1390 = slice_scatter_3145 = None
        ge_214 = torch.ops.aten.ge.Scalar(exp_41, 1e-06)
        where_214 = torch.ops.aten.where.self(ge_214, add_1409, full_default_9);  ge_214 = add_1409 = None
        mul_1884 = torch.ops.aten.mul.Tensor(where_214, exp_41);  where_214 = None
        add_1412 = torch.ops.aten.add.Tensor(where_211, mul_1884);  where_211 = mul_1884 = None
        slice_12875 = torch.ops.aten.slice.Tensor(slice_scatter_3115, 1, 20, 21)
        clone_387 = torch.ops.aten.clone.default(slice_12875, memory_format = torch.contiguous_format)
        copy_1351 = torch.ops.aten.copy.default(slice_12875, full_default);  slice_12875 = None
        slice_scatter_3148 = torch.ops.aten.slice_scatter.default(slice_scatter_3115, copy_1351, 1, 20, 21);  slice_scatter_3115 = copy_1351 = None
        add_1413 = torch.ops.aten.add.Tensor(mul_1882, clone_387);  mul_1882 = clone_387 = None
        slice_12886 = torch.ops.aten.slice.Tensor(slice_scatter_3118, 1, 20, 21)
        clone_388 = torch.ops.aten.clone.default(slice_12886, memory_format = torch.contiguous_format)
        copy_1353 = torch.ops.aten.copy.default(slice_12886, full_default);  slice_12886 = None
        slice_scatter_3151 = torch.ops.aten.slice_scatter.default(slice_scatter_3118, copy_1353, 1, 20, 21);  slice_scatter_3118 = copy_1353 = None
        add_1414 = torch.ops.aten.add.Tensor(mul_1878, clone_388);  mul_1878 = clone_388 = None
        slice_12897 = torch.ops.aten.slice.Tensor(slice_scatter_3121, 1, 20, 21)
        clone_389 = torch.ops.aten.clone.default(slice_12897, memory_format = torch.contiguous_format)
        copy_1355 = torch.ops.aten.copy.default(slice_12897, full_default);  slice_12897 = None
        slice_scatter_3154 = torch.ops.aten.slice_scatter.default(slice_scatter_3121, copy_1355, 1, 20, 21);  slice_scatter_3121 = copy_1355 = None
        add_1415 = torch.ops.aten.add.Tensor(mul_1880, clone_389);  mul_1880 = clone_389 = None
        slice_12908 = torch.ops.aten.slice.Tensor(slice_scatter_3124, 1, 20, 21)
        clone_390 = torch.ops.aten.clone.default(slice_12908, memory_format = torch.contiguous_format)
        copy_1357 = torch.ops.aten.copy.default(slice_12908, full_default);  slice_12908 = None
        slice_scatter_3157 = torch.ops.aten.slice_scatter.default(slice_scatter_3124, copy_1357, 1, 20, 21);  slice_scatter_3124 = copy_1357 = None
        add_1416 = torch.ops.aten.add.Tensor(add_1400, clone_390);  add_1400 = clone_390 = None
        slice_12919 = torch.ops.aten.slice.Tensor(slice_scatter_3127, 1, 20, 21)
        clone_391 = torch.ops.aten.clone.default(slice_12919, memory_format = torch.contiguous_format)
        copy_1359 = torch.ops.aten.copy.default(slice_12919, full_default);  slice_12919 = None
        slice_scatter_3160 = torch.ops.aten.slice_scatter.default(slice_scatter_3127, copy_1359, 1, 20, 21);  slice_scatter_3127 = copy_1359 = None
        slice_12930 = torch.ops.aten.slice.Tensor(slice_scatter_3130, 1, 20, 21)
        clone_392 = torch.ops.aten.clone.default(slice_12930, memory_format = torch.contiguous_format)
        copy_1361 = torch.ops.aten.copy.default(slice_12930, full_default);  slice_12930 = None
        slice_scatter_3163 = torch.ops.aten.slice_scatter.default(slice_scatter_3130, copy_1361, 1, 20, 21);  slice_scatter_3130 = copy_1361 = None
        slice_12941 = torch.ops.aten.slice.Tensor(slice_scatter_3133, 1, 20, 21)
        clone_393 = torch.ops.aten.clone.default(slice_12941, memory_format = torch.contiguous_format)
        copy_1363 = torch.ops.aten.copy.default(slice_12941, full_default);  slice_12941 = None
        slice_scatter_3166 = torch.ops.aten.slice_scatter.default(slice_scatter_3133, copy_1363, 1, 20, 21);  slice_scatter_3133 = copy_1363 = None
        slice_12952 = torch.ops.aten.slice.Tensor(slice_scatter_3136, 1, 20, 21)
        clone_394 = torch.ops.aten.clone.default(slice_12952, memory_format = torch.contiguous_format)
        copy_1365 = torch.ops.aten.copy.default(slice_12952, full_default);  slice_12952 = None
        slice_scatter_3169 = torch.ops.aten.slice_scatter.default(slice_scatter_3136, copy_1365, 1, 20, 21);  slice_scatter_3136 = copy_1365 = None
        slice_12963 = torch.ops.aten.slice.Tensor(slice_scatter_3139, 1, 20, 21)
        clone_395 = torch.ops.aten.clone.default(slice_12963, memory_format = torch.contiguous_format)
        copy_1367 = torch.ops.aten.copy.default(slice_12963, full_default);  slice_12963 = None
        slice_scatter_3172 = torch.ops.aten.slice_scatter.default(slice_scatter_3139, copy_1367, 1, 20, 21);  slice_scatter_3139 = copy_1367 = None
        add_166 = torch.ops.aten.add.Tensor(add_165, clamp_min_100)
        clamp_min_102 = torch.ops.aten.clamp_min.default(add_166, 1e-06)
        div_41 = torch.ops.aten.div.Tensor(add_165, clamp_min_102)
        sub_83 = torch.ops.aten.sub.Tensor(1.0, div_41)
        mul_293 = torch.ops.aten.mul.Tensor(sub_83, add_165)
        ge_215 = torch.ops.aten.ge.Scalar(mul_293, 1e-06);  mul_293 = None
        where_215 = torch.ops.aten.where.self(ge_215, add_1416, full_default_9);  ge_215 = add_1416 = None
        mul_1885 = torch.ops.aten.mul.Tensor(where_215, sub_83);  sub_83 = None
        mul_1886 = torch.ops.aten.mul.Tensor(where_215, add_165);  where_215 = add_165 = None
        neg_129 = torch.ops.aten.neg.default(mul_1886);  mul_1886 = None
        add_1417 = torch.ops.aten.add.Tensor(clone_395, neg_129);  clone_395 = neg_129 = None
        mul_1887 = torch.ops.aten.mul.Tensor(clone_391, exp_41);  clone_391 = exp_41 = None
        add_1418 = torch.ops.aten.add.Tensor(add_1412, mul_1887);  add_1412 = mul_1887 = None
        where_216 = torch.ops.aten.where.self(logical_and_43, add_1418, full_default_9);  logical_and_43 = add_1418 = None
        mul_1888 = torch.ops.aten.mul.Tensor(where_216, 0.02)
        slice_2681 = torch.ops.aten.slice.Tensor(primals_4, 1, 20, 21)
        mul_290 = torch.ops.aten.mul.Tensor(add_160, slice_2681);  add_160 = None
        mul_1889 = torch.ops.aten.mul.Tensor(mul_1888, mul_290);  mul_290 = None
        sub_80 = torch.ops.aten.sub.Tensor(div_40, 1.0)
        mul_1890 = torch.ops.aten.mul.Tensor(mul_1888, sub_80);  mul_1888 = None
        mul_1891 = torch.ops.aten.mul.Tensor(mul_1890, slice_2681);  mul_1890 = slice_2681 = None
        add_1419 = torch.ops.aten.add.Tensor(add_1413, mul_1891);  add_1413 = mul_1891 = None
        div_387 = torch.ops.aten.div.Tensor(div_41, clamp_min_102);  div_41 = None
        neg_130 = torch.ops.aten.neg.default(add_1417)
        mul_1892 = torch.ops.aten.mul.Tensor(neg_130, div_387);  neg_130 = div_387 = None
        div_388 = torch.ops.aten.div.Tensor(add_1417, clamp_min_102);  add_1417 = clamp_min_102 = None
        add_1420 = torch.ops.aten.add.Tensor(mul_1885, div_388);  mul_1885 = div_388 = None
        ge_217 = torch.ops.aten.ge.Scalar(add_166, 1e-06);  add_166 = None
        where_217 = torch.ops.aten.where.self(ge_217, mul_1892, full_default_9);  ge_217 = mul_1892 = None
        add_1421 = torch.ops.aten.add.Tensor(add_1420, where_217);  add_1420 = None
        add_1422 = torch.ops.aten.add.Tensor(clone_392, where_217);  clone_392 = where_217 = None
        mul_1893 = torch.ops.aten.mul.Tensor(add_1421, 0.25)
        add_1423 = torch.ops.aten.add.Tensor(clone_393, mul_1893);  clone_393 = mul_1893 = None
        sub_299 = torch.ops.aten.sub.Tensor(1, sigmoid_20)
        mul_1894 = torch.ops.aten.mul.Tensor(sigmoid_20, sub_299);  sigmoid_20 = sub_299 = None
        mul_1895 = torch.ops.aten.mul.Tensor(add_1423, mul_1894);  add_1423 = mul_1894 = None
        mul_1896 = torch.ops.aten.mul.Tensor(mul_1895, 2.0)
        add_1424 = torch.ops.aten.add.Tensor(add_1414, mul_1896);  add_1414 = mul_1896 = None
        mul_1897 = torch.ops.aten.mul.Tensor(mul_1895, 4.0);  mul_1895 = None
        add_1425 = torch.ops.aten.add.Tensor(add_1415, mul_1897);  add_1415 = mul_1897 = None
        where_218 = torch.ops.aten.where.self(ge_218, add_1424, full_default_9);  ge_218 = add_1424 = None
        mul_1898 = torch.ops.aten.mul.Tensor(where_218, 0.05)
        mul_1899 = torch.ops.aten.mul.Tensor(mul_1898, sub_80);  mul_1898 = sub_80 = None
        add_1426 = torch.ops.aten.add.Tensor(mul_1889, mul_1899);  mul_1889 = None
        add_1427 = torch.ops.aten.add.Tensor(add_1426, mul_1899);  add_1426 = mul_1899 = None
        mul_1901 = torch.ops.aten.mul.Tensor(where_218, 0.95);  where_218 = None
        add_1428 = torch.ops.aten.add.Tensor(clone_394, add_1427);  clone_394 = add_1427 = None
        mul_1902 = torch.ops.aten.mul.Tensor(add_1425, 0.05)
        add_1429 = torch.ops.aten.add.Tensor(add_1428, mul_1902);  add_1428 = mul_1902 = None
        mul_1903 = torch.ops.aten.mul.Tensor(add_1425, 0.95);  add_1425 = None
        convert_element_type_43 = torch.ops.prims.convert_element_type.default(add_1419, torch.bfloat16)
        mul_1904 = torch.ops.aten.mul.Tensor(convert_element_type_43, 0.05);  convert_element_type_43 = None
        mul_1905 = torch.ops.aten.mul.Tensor(add_1419, 0.95);  add_1419 = None
        div_390 = torch.ops.aten.div.Tensor(div_40, clamp_min_100);  div_40 = None
        neg_131 = torch.ops.aten.neg.default(add_1429)
        mul_1906 = torch.ops.aten.mul.Tensor(neg_131, div_390);  neg_131 = div_390 = None
        div_391 = torch.ops.aten.div.Tensor(add_1429, clamp_min_100);  add_1429 = clamp_min_100 = None
        add_1430 = torch.ops.aten.add.Tensor(add_1422, mul_1906);  add_1422 = mul_1906 = None
        slice_scatter_3175 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1904, 1, 20, 21);  mul_1904 = None
        add_1431 = torch.ops.aten.add.Tensor(add_1410, slice_scatter_3175);  add_1410 = slice_scatter_3175 = None
        slice_scatter_3178 = torch.ops.aten.slice_scatter.default(full_default_17, div_391, 1, 20, 21);  div_391 = None
        add_1432 = torch.ops.aten.add.Tensor(add_1411, slice_scatter_3178);  add_1411 = slice_scatter_3178 = None
        ge_219 = torch.ops.aten.ge.Scalar(exp_39, 1e-06)
        where_219 = torch.ops.aten.where.self(ge_219, add_1430, full_default_9);  ge_219 = add_1430 = None
        mul_1907 = torch.ops.aten.mul.Tensor(where_219, exp_39);  where_219 = None
        add_1433 = torch.ops.aten.add.Tensor(where_216, mul_1907);  where_216 = mul_1907 = None
        slice_12974 = torch.ops.aten.slice.Tensor(slice_scatter_3148, 1, 19, 20)
        clone_396 = torch.ops.aten.clone.default(slice_12974, memory_format = torch.contiguous_format)
        copy_1369 = torch.ops.aten.copy.default(slice_12974, full_default);  slice_12974 = None
        slice_scatter_3181 = torch.ops.aten.slice_scatter.default(slice_scatter_3148, copy_1369, 1, 19, 20);  slice_scatter_3148 = copy_1369 = None
        add_1434 = torch.ops.aten.add.Tensor(mul_1905, clone_396);  mul_1905 = clone_396 = None
        slice_12985 = torch.ops.aten.slice.Tensor(slice_scatter_3151, 1, 19, 20)
        clone_397 = torch.ops.aten.clone.default(slice_12985, memory_format = torch.contiguous_format)
        copy_1371 = torch.ops.aten.copy.default(slice_12985, full_default);  slice_12985 = None
        slice_scatter_3184 = torch.ops.aten.slice_scatter.default(slice_scatter_3151, copy_1371, 1, 19, 20);  slice_scatter_3151 = copy_1371 = None
        add_1435 = torch.ops.aten.add.Tensor(mul_1901, clone_397);  mul_1901 = clone_397 = None
        slice_12996 = torch.ops.aten.slice.Tensor(slice_scatter_3154, 1, 19, 20)
        clone_398 = torch.ops.aten.clone.default(slice_12996, memory_format = torch.contiguous_format)
        copy_1373 = torch.ops.aten.copy.default(slice_12996, full_default);  slice_12996 = None
        slice_scatter_3187 = torch.ops.aten.slice_scatter.default(slice_scatter_3154, copy_1373, 1, 19, 20);  slice_scatter_3154 = copy_1373 = None
        add_1436 = torch.ops.aten.add.Tensor(mul_1903, clone_398);  mul_1903 = clone_398 = None
        slice_13007 = torch.ops.aten.slice.Tensor(slice_scatter_3157, 1, 19, 20)
        clone_399 = torch.ops.aten.clone.default(slice_13007, memory_format = torch.contiguous_format)
        copy_1375 = torch.ops.aten.copy.default(slice_13007, full_default);  slice_13007 = None
        slice_scatter_3190 = torch.ops.aten.slice_scatter.default(slice_scatter_3157, copy_1375, 1, 19, 20);  slice_scatter_3157 = copy_1375 = None
        add_1437 = torch.ops.aten.add.Tensor(add_1421, clone_399);  add_1421 = clone_399 = None
        slice_13018 = torch.ops.aten.slice.Tensor(slice_scatter_3160, 1, 19, 20)
        clone_400 = torch.ops.aten.clone.default(slice_13018, memory_format = torch.contiguous_format)
        copy_1377 = torch.ops.aten.copy.default(slice_13018, full_default);  slice_13018 = None
        slice_scatter_3193 = torch.ops.aten.slice_scatter.default(slice_scatter_3160, copy_1377, 1, 19, 20);  slice_scatter_3160 = copy_1377 = None
        slice_13029 = torch.ops.aten.slice.Tensor(slice_scatter_3163, 1, 19, 20)
        clone_401 = torch.ops.aten.clone.default(slice_13029, memory_format = torch.contiguous_format)
        copy_1379 = torch.ops.aten.copy.default(slice_13029, full_default);  slice_13029 = None
        slice_scatter_3196 = torch.ops.aten.slice_scatter.default(slice_scatter_3163, copy_1379, 1, 19, 20);  slice_scatter_3163 = copy_1379 = None
        slice_13040 = torch.ops.aten.slice.Tensor(slice_scatter_3166, 1, 19, 20)
        clone_402 = torch.ops.aten.clone.default(slice_13040, memory_format = torch.contiguous_format)
        copy_1381 = torch.ops.aten.copy.default(slice_13040, full_default);  slice_13040 = None
        slice_scatter_3199 = torch.ops.aten.slice_scatter.default(slice_scatter_3166, copy_1381, 1, 19, 20);  slice_scatter_3166 = copy_1381 = None
        slice_13051 = torch.ops.aten.slice.Tensor(slice_scatter_3169, 1, 19, 20)
        clone_403 = torch.ops.aten.clone.default(slice_13051, memory_format = torch.contiguous_format)
        copy_1383 = torch.ops.aten.copy.default(slice_13051, full_default);  slice_13051 = None
        slice_scatter_3202 = torch.ops.aten.slice_scatter.default(slice_scatter_3169, copy_1383, 1, 19, 20);  slice_scatter_3169 = copy_1383 = None
        slice_13062 = torch.ops.aten.slice.Tensor(slice_scatter_3172, 1, 19, 20)
        clone_404 = torch.ops.aten.clone.default(slice_13062, memory_format = torch.contiguous_format)
        copy_1385 = torch.ops.aten.copy.default(slice_13062, full_default);  slice_13062 = None
        slice_scatter_3205 = torch.ops.aten.slice_scatter.default(slice_scatter_3172, copy_1385, 1, 19, 20);  slice_scatter_3172 = copy_1385 = None
        add_158 = torch.ops.aten.add.Tensor(add_157, clamp_min_95)
        clamp_min_97 = torch.ops.aten.clamp_min.default(add_158, 1e-06)
        div_39 = torch.ops.aten.div.Tensor(add_157, clamp_min_97)
        sub_79 = torch.ops.aten.sub.Tensor(1.0, div_39)
        mul_279 = torch.ops.aten.mul.Tensor(sub_79, add_157)
        ge_220 = torch.ops.aten.ge.Scalar(mul_279, 1e-06);  mul_279 = None
        where_220 = torch.ops.aten.where.self(ge_220, add_1437, full_default_9);  ge_220 = add_1437 = None
        mul_1908 = torch.ops.aten.mul.Tensor(where_220, sub_79);  sub_79 = None
        mul_1909 = torch.ops.aten.mul.Tensor(where_220, add_157);  where_220 = add_157 = None
        neg_132 = torch.ops.aten.neg.default(mul_1909);  mul_1909 = None
        add_1438 = torch.ops.aten.add.Tensor(clone_404, neg_132);  clone_404 = neg_132 = None
        mul_1910 = torch.ops.aten.mul.Tensor(clone_400, exp_39);  clone_400 = exp_39 = None
        add_1439 = torch.ops.aten.add.Tensor(add_1433, mul_1910);  add_1433 = mul_1910 = None
        where_221 = torch.ops.aten.where.self(logical_and_44, add_1439, full_default_9);  logical_and_44 = add_1439 = None
        mul_1911 = torch.ops.aten.mul.Tensor(where_221, 0.02)
        slice_2546 = torch.ops.aten.slice.Tensor(primals_4, 1, 19, 20)
        mul_276 = torch.ops.aten.mul.Tensor(add_152, slice_2546);  add_152 = None
        mul_1912 = torch.ops.aten.mul.Tensor(mul_1911, mul_276);  mul_276 = None
        sub_76 = torch.ops.aten.sub.Tensor(div_38, 1.0)
        mul_1913 = torch.ops.aten.mul.Tensor(mul_1911, sub_76);  mul_1911 = None
        mul_1914 = torch.ops.aten.mul.Tensor(mul_1913, slice_2546);  mul_1913 = slice_2546 = None
        add_1440 = torch.ops.aten.add.Tensor(add_1434, mul_1914);  add_1434 = mul_1914 = None
        div_393 = torch.ops.aten.div.Tensor(div_39, clamp_min_97);  div_39 = None
        neg_133 = torch.ops.aten.neg.default(add_1438)
        mul_1915 = torch.ops.aten.mul.Tensor(neg_133, div_393);  neg_133 = div_393 = None
        div_394 = torch.ops.aten.div.Tensor(add_1438, clamp_min_97);  add_1438 = clamp_min_97 = None
        add_1441 = torch.ops.aten.add.Tensor(mul_1908, div_394);  mul_1908 = div_394 = None
        ge_222 = torch.ops.aten.ge.Scalar(add_158, 1e-06);  add_158 = None
        where_222 = torch.ops.aten.where.self(ge_222, mul_1915, full_default_9);  ge_222 = mul_1915 = None
        add_1442 = torch.ops.aten.add.Tensor(add_1441, where_222);  add_1441 = None
        add_1443 = torch.ops.aten.add.Tensor(clone_401, where_222);  clone_401 = where_222 = None
        mul_1916 = torch.ops.aten.mul.Tensor(add_1442, 0.25)
        add_1444 = torch.ops.aten.add.Tensor(clone_402, mul_1916);  clone_402 = mul_1916 = None
        sub_300 = torch.ops.aten.sub.Tensor(1, sigmoid_19)
        mul_1917 = torch.ops.aten.mul.Tensor(sigmoid_19, sub_300);  sigmoid_19 = sub_300 = None
        mul_1918 = torch.ops.aten.mul.Tensor(add_1444, mul_1917);  add_1444 = mul_1917 = None
        mul_1919 = torch.ops.aten.mul.Tensor(mul_1918, 2.0)
        add_1445 = torch.ops.aten.add.Tensor(add_1435, mul_1919);  add_1435 = mul_1919 = None
        mul_1920 = torch.ops.aten.mul.Tensor(mul_1918, 4.0);  mul_1918 = None
        add_1446 = torch.ops.aten.add.Tensor(add_1436, mul_1920);  add_1436 = mul_1920 = None
        where_223 = torch.ops.aten.where.self(ge_223, add_1445, full_default_9);  ge_223 = add_1445 = None
        mul_1921 = torch.ops.aten.mul.Tensor(where_223, 0.05)
        mul_1922 = torch.ops.aten.mul.Tensor(mul_1921, sub_76);  mul_1921 = sub_76 = None
        add_1447 = torch.ops.aten.add.Tensor(mul_1912, mul_1922);  mul_1912 = None
        add_1448 = torch.ops.aten.add.Tensor(add_1447, mul_1922);  add_1447 = mul_1922 = None
        mul_1924 = torch.ops.aten.mul.Tensor(where_223, 0.95);  where_223 = None
        add_1449 = torch.ops.aten.add.Tensor(clone_403, add_1448);  clone_403 = add_1448 = None
        mul_1925 = torch.ops.aten.mul.Tensor(add_1446, 0.05)
        add_1450 = torch.ops.aten.add.Tensor(add_1449, mul_1925);  add_1449 = mul_1925 = None
        mul_1926 = torch.ops.aten.mul.Tensor(add_1446, 0.95);  add_1446 = None
        convert_element_type_44 = torch.ops.prims.convert_element_type.default(add_1440, torch.bfloat16)
        mul_1927 = torch.ops.aten.mul.Tensor(convert_element_type_44, 0.05);  convert_element_type_44 = None
        mul_1928 = torch.ops.aten.mul.Tensor(add_1440, 0.95);  add_1440 = None
        div_396 = torch.ops.aten.div.Tensor(div_38, clamp_min_95);  div_38 = None
        neg_134 = torch.ops.aten.neg.default(add_1450)
        mul_1929 = torch.ops.aten.mul.Tensor(neg_134, div_396);  neg_134 = div_396 = None
        div_397 = torch.ops.aten.div.Tensor(add_1450, clamp_min_95);  add_1450 = clamp_min_95 = None
        add_1451 = torch.ops.aten.add.Tensor(add_1443, mul_1929);  add_1443 = mul_1929 = None
        slice_scatter_3208 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1927, 1, 19, 20);  mul_1927 = None
        add_1452 = torch.ops.aten.add.Tensor(add_1431, slice_scatter_3208);  add_1431 = slice_scatter_3208 = None
        slice_scatter_3211 = torch.ops.aten.slice_scatter.default(full_default_17, div_397, 1, 19, 20);  div_397 = None
        add_1453 = torch.ops.aten.add.Tensor(add_1432, slice_scatter_3211);  add_1432 = slice_scatter_3211 = None
        ge_224 = torch.ops.aten.ge.Scalar(exp_37, 1e-06)
        where_224 = torch.ops.aten.where.self(ge_224, add_1451, full_default_9);  ge_224 = add_1451 = None
        mul_1930 = torch.ops.aten.mul.Tensor(where_224, exp_37);  where_224 = None
        add_1454 = torch.ops.aten.add.Tensor(where_221, mul_1930);  where_221 = mul_1930 = None
        slice_13073 = torch.ops.aten.slice.Tensor(slice_scatter_3181, 1, 18, 19)
        clone_405 = torch.ops.aten.clone.default(slice_13073, memory_format = torch.contiguous_format)
        copy_1387 = torch.ops.aten.copy.default(slice_13073, full_default);  slice_13073 = None
        slice_scatter_3214 = torch.ops.aten.slice_scatter.default(slice_scatter_3181, copy_1387, 1, 18, 19);  slice_scatter_3181 = copy_1387 = None
        add_1455 = torch.ops.aten.add.Tensor(mul_1928, clone_405);  mul_1928 = clone_405 = None
        slice_13084 = torch.ops.aten.slice.Tensor(slice_scatter_3184, 1, 18, 19)
        clone_406 = torch.ops.aten.clone.default(slice_13084, memory_format = torch.contiguous_format)
        copy_1389 = torch.ops.aten.copy.default(slice_13084, full_default);  slice_13084 = None
        slice_scatter_3217 = torch.ops.aten.slice_scatter.default(slice_scatter_3184, copy_1389, 1, 18, 19);  slice_scatter_3184 = copy_1389 = None
        add_1456 = torch.ops.aten.add.Tensor(mul_1924, clone_406);  mul_1924 = clone_406 = None
        slice_13095 = torch.ops.aten.slice.Tensor(slice_scatter_3187, 1, 18, 19)
        clone_407 = torch.ops.aten.clone.default(slice_13095, memory_format = torch.contiguous_format)
        copy_1391 = torch.ops.aten.copy.default(slice_13095, full_default);  slice_13095 = None
        slice_scatter_3220 = torch.ops.aten.slice_scatter.default(slice_scatter_3187, copy_1391, 1, 18, 19);  slice_scatter_3187 = copy_1391 = None
        add_1457 = torch.ops.aten.add.Tensor(mul_1926, clone_407);  mul_1926 = clone_407 = None
        slice_13106 = torch.ops.aten.slice.Tensor(slice_scatter_3190, 1, 18, 19)
        clone_408 = torch.ops.aten.clone.default(slice_13106, memory_format = torch.contiguous_format)
        copy_1393 = torch.ops.aten.copy.default(slice_13106, full_default);  slice_13106 = None
        slice_scatter_3223 = torch.ops.aten.slice_scatter.default(slice_scatter_3190, copy_1393, 1, 18, 19);  slice_scatter_3190 = copy_1393 = None
        add_1458 = torch.ops.aten.add.Tensor(add_1442, clone_408);  add_1442 = clone_408 = None
        slice_13117 = torch.ops.aten.slice.Tensor(slice_scatter_3193, 1, 18, 19)
        clone_409 = torch.ops.aten.clone.default(slice_13117, memory_format = torch.contiguous_format)
        copy_1395 = torch.ops.aten.copy.default(slice_13117, full_default);  slice_13117 = None
        slice_scatter_3226 = torch.ops.aten.slice_scatter.default(slice_scatter_3193, copy_1395, 1, 18, 19);  slice_scatter_3193 = copy_1395 = None
        slice_13128 = torch.ops.aten.slice.Tensor(slice_scatter_3196, 1, 18, 19)
        clone_410 = torch.ops.aten.clone.default(slice_13128, memory_format = torch.contiguous_format)
        copy_1397 = torch.ops.aten.copy.default(slice_13128, full_default);  slice_13128 = None
        slice_scatter_3229 = torch.ops.aten.slice_scatter.default(slice_scatter_3196, copy_1397, 1, 18, 19);  slice_scatter_3196 = copy_1397 = None
        slice_13139 = torch.ops.aten.slice.Tensor(slice_scatter_3199, 1, 18, 19)
        clone_411 = torch.ops.aten.clone.default(slice_13139, memory_format = torch.contiguous_format)
        copy_1399 = torch.ops.aten.copy.default(slice_13139, full_default);  slice_13139 = None
        slice_scatter_3232 = torch.ops.aten.slice_scatter.default(slice_scatter_3199, copy_1399, 1, 18, 19);  slice_scatter_3199 = copy_1399 = None
        slice_13150 = torch.ops.aten.slice.Tensor(slice_scatter_3202, 1, 18, 19)
        clone_412 = torch.ops.aten.clone.default(slice_13150, memory_format = torch.contiguous_format)
        copy_1401 = torch.ops.aten.copy.default(slice_13150, full_default);  slice_13150 = None
        slice_scatter_3235 = torch.ops.aten.slice_scatter.default(slice_scatter_3202, copy_1401, 1, 18, 19);  slice_scatter_3202 = copy_1401 = None
        slice_13161 = torch.ops.aten.slice.Tensor(slice_scatter_3205, 1, 18, 19)
        clone_413 = torch.ops.aten.clone.default(slice_13161, memory_format = torch.contiguous_format)
        copy_1403 = torch.ops.aten.copy.default(slice_13161, full_default);  slice_13161 = None
        slice_scatter_3238 = torch.ops.aten.slice_scatter.default(slice_scatter_3205, copy_1403, 1, 18, 19);  slice_scatter_3205 = copy_1403 = None
        add_150 = torch.ops.aten.add.Tensor(add_149, clamp_min_90)
        clamp_min_92 = torch.ops.aten.clamp_min.default(add_150, 1e-06)
        div_37 = torch.ops.aten.div.Tensor(add_149, clamp_min_92)
        sub_75 = torch.ops.aten.sub.Tensor(1.0, div_37)
        mul_265 = torch.ops.aten.mul.Tensor(sub_75, add_149)
        ge_225 = torch.ops.aten.ge.Scalar(mul_265, 1e-06);  mul_265 = None
        where_225 = torch.ops.aten.where.self(ge_225, add_1458, full_default_9);  ge_225 = add_1458 = None
        mul_1931 = torch.ops.aten.mul.Tensor(where_225, sub_75);  sub_75 = None
        mul_1932 = torch.ops.aten.mul.Tensor(where_225, add_149);  where_225 = add_149 = None
        neg_135 = torch.ops.aten.neg.default(mul_1932);  mul_1932 = None
        add_1459 = torch.ops.aten.add.Tensor(clone_413, neg_135);  clone_413 = neg_135 = None
        mul_1933 = torch.ops.aten.mul.Tensor(clone_409, exp_37);  clone_409 = exp_37 = None
        add_1460 = torch.ops.aten.add.Tensor(add_1454, mul_1933);  add_1454 = mul_1933 = None
        where_226 = torch.ops.aten.where.self(logical_and_45, add_1460, full_default_9);  logical_and_45 = add_1460 = None
        mul_1934 = torch.ops.aten.mul.Tensor(where_226, 0.02)
        slice_2411 = torch.ops.aten.slice.Tensor(primals_4, 1, 18, 19)
        mul_262 = torch.ops.aten.mul.Tensor(add_144, slice_2411);  add_144 = None
        mul_1935 = torch.ops.aten.mul.Tensor(mul_1934, mul_262);  mul_262 = None
        sub_72 = torch.ops.aten.sub.Tensor(div_36, 1.0)
        mul_1936 = torch.ops.aten.mul.Tensor(mul_1934, sub_72);  mul_1934 = None
        mul_1937 = torch.ops.aten.mul.Tensor(mul_1936, slice_2411);  mul_1936 = slice_2411 = None
        add_1461 = torch.ops.aten.add.Tensor(add_1455, mul_1937);  add_1455 = mul_1937 = None
        div_399 = torch.ops.aten.div.Tensor(div_37, clamp_min_92);  div_37 = None
        neg_136 = torch.ops.aten.neg.default(add_1459)
        mul_1938 = torch.ops.aten.mul.Tensor(neg_136, div_399);  neg_136 = div_399 = None
        div_400 = torch.ops.aten.div.Tensor(add_1459, clamp_min_92);  add_1459 = clamp_min_92 = None
        add_1462 = torch.ops.aten.add.Tensor(mul_1931, div_400);  mul_1931 = div_400 = None
        ge_227 = torch.ops.aten.ge.Scalar(add_150, 1e-06);  add_150 = None
        where_227 = torch.ops.aten.where.self(ge_227, mul_1938, full_default_9);  ge_227 = mul_1938 = None
        add_1463 = torch.ops.aten.add.Tensor(add_1462, where_227);  add_1462 = None
        add_1464 = torch.ops.aten.add.Tensor(clone_410, where_227);  clone_410 = where_227 = None
        mul_1939 = torch.ops.aten.mul.Tensor(add_1463, 0.25)
        add_1465 = torch.ops.aten.add.Tensor(clone_411, mul_1939);  clone_411 = mul_1939 = None
        sub_301 = torch.ops.aten.sub.Tensor(1, sigmoid_18)
        mul_1940 = torch.ops.aten.mul.Tensor(sigmoid_18, sub_301);  sigmoid_18 = sub_301 = None
        mul_1941 = torch.ops.aten.mul.Tensor(add_1465, mul_1940);  add_1465 = mul_1940 = None
        mul_1942 = torch.ops.aten.mul.Tensor(mul_1941, 2.0)
        add_1466 = torch.ops.aten.add.Tensor(add_1456, mul_1942);  add_1456 = mul_1942 = None
        mul_1943 = torch.ops.aten.mul.Tensor(mul_1941, 4.0);  mul_1941 = None
        add_1467 = torch.ops.aten.add.Tensor(add_1457, mul_1943);  add_1457 = mul_1943 = None
        where_228 = torch.ops.aten.where.self(ge_228, add_1466, full_default_9);  ge_228 = add_1466 = None
        mul_1944 = torch.ops.aten.mul.Tensor(where_228, 0.05)
        mul_1945 = torch.ops.aten.mul.Tensor(mul_1944, sub_72);  mul_1944 = sub_72 = None
        add_1468 = torch.ops.aten.add.Tensor(mul_1935, mul_1945);  mul_1935 = None
        add_1469 = torch.ops.aten.add.Tensor(add_1468, mul_1945);  add_1468 = mul_1945 = None
        mul_1947 = torch.ops.aten.mul.Tensor(where_228, 0.95);  where_228 = None
        add_1470 = torch.ops.aten.add.Tensor(clone_412, add_1469);  clone_412 = add_1469 = None
        mul_1948 = torch.ops.aten.mul.Tensor(add_1467, 0.05)
        add_1471 = torch.ops.aten.add.Tensor(add_1470, mul_1948);  add_1470 = mul_1948 = None
        mul_1949 = torch.ops.aten.mul.Tensor(add_1467, 0.95);  add_1467 = None
        convert_element_type_45 = torch.ops.prims.convert_element_type.default(add_1461, torch.bfloat16)
        mul_1950 = torch.ops.aten.mul.Tensor(convert_element_type_45, 0.05);  convert_element_type_45 = None
        mul_1951 = torch.ops.aten.mul.Tensor(add_1461, 0.95);  add_1461 = None
        div_402 = torch.ops.aten.div.Tensor(div_36, clamp_min_90);  div_36 = None
        neg_137 = torch.ops.aten.neg.default(add_1471)
        mul_1952 = torch.ops.aten.mul.Tensor(neg_137, div_402);  neg_137 = div_402 = None
        div_403 = torch.ops.aten.div.Tensor(add_1471, clamp_min_90);  add_1471 = clamp_min_90 = None
        add_1472 = torch.ops.aten.add.Tensor(add_1464, mul_1952);  add_1464 = mul_1952 = None
        slice_scatter_3241 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1950, 1, 18, 19);  mul_1950 = None
        add_1473 = torch.ops.aten.add.Tensor(add_1452, slice_scatter_3241);  add_1452 = slice_scatter_3241 = None
        slice_scatter_3244 = torch.ops.aten.slice_scatter.default(full_default_17, div_403, 1, 18, 19);  div_403 = None
        add_1474 = torch.ops.aten.add.Tensor(add_1453, slice_scatter_3244);  add_1453 = slice_scatter_3244 = None
        ge_229 = torch.ops.aten.ge.Scalar(exp_35, 1e-06)
        where_229 = torch.ops.aten.where.self(ge_229, add_1472, full_default_9);  ge_229 = add_1472 = None
        mul_1953 = torch.ops.aten.mul.Tensor(where_229, exp_35);  where_229 = None
        add_1475 = torch.ops.aten.add.Tensor(where_226, mul_1953);  where_226 = mul_1953 = None
        slice_13172 = torch.ops.aten.slice.Tensor(slice_scatter_3214, 1, 17, 18)
        clone_414 = torch.ops.aten.clone.default(slice_13172, memory_format = torch.contiguous_format)
        copy_1405 = torch.ops.aten.copy.default(slice_13172, full_default);  slice_13172 = None
        slice_scatter_3247 = torch.ops.aten.slice_scatter.default(slice_scatter_3214, copy_1405, 1, 17, 18);  slice_scatter_3214 = copy_1405 = None
        add_1476 = torch.ops.aten.add.Tensor(mul_1951, clone_414);  mul_1951 = clone_414 = None
        slice_13183 = torch.ops.aten.slice.Tensor(slice_scatter_3217, 1, 17, 18)
        clone_415 = torch.ops.aten.clone.default(slice_13183, memory_format = torch.contiguous_format)
        copy_1407 = torch.ops.aten.copy.default(slice_13183, full_default);  slice_13183 = None
        slice_scatter_3250 = torch.ops.aten.slice_scatter.default(slice_scatter_3217, copy_1407, 1, 17, 18);  slice_scatter_3217 = copy_1407 = None
        add_1477 = torch.ops.aten.add.Tensor(mul_1947, clone_415);  mul_1947 = clone_415 = None
        slice_13194 = torch.ops.aten.slice.Tensor(slice_scatter_3220, 1, 17, 18)
        clone_416 = torch.ops.aten.clone.default(slice_13194, memory_format = torch.contiguous_format)
        copy_1409 = torch.ops.aten.copy.default(slice_13194, full_default);  slice_13194 = None
        slice_scatter_3253 = torch.ops.aten.slice_scatter.default(slice_scatter_3220, copy_1409, 1, 17, 18);  slice_scatter_3220 = copy_1409 = None
        add_1478 = torch.ops.aten.add.Tensor(mul_1949, clone_416);  mul_1949 = clone_416 = None
        slice_13205 = torch.ops.aten.slice.Tensor(slice_scatter_3223, 1, 17, 18)
        clone_417 = torch.ops.aten.clone.default(slice_13205, memory_format = torch.contiguous_format)
        copy_1411 = torch.ops.aten.copy.default(slice_13205, full_default);  slice_13205 = None
        slice_scatter_3256 = torch.ops.aten.slice_scatter.default(slice_scatter_3223, copy_1411, 1, 17, 18);  slice_scatter_3223 = copy_1411 = None
        add_1479 = torch.ops.aten.add.Tensor(add_1463, clone_417);  add_1463 = clone_417 = None
        slice_13216 = torch.ops.aten.slice.Tensor(slice_scatter_3226, 1, 17, 18)
        clone_418 = torch.ops.aten.clone.default(slice_13216, memory_format = torch.contiguous_format)
        copy_1413 = torch.ops.aten.copy.default(slice_13216, full_default);  slice_13216 = None
        slice_scatter_3259 = torch.ops.aten.slice_scatter.default(slice_scatter_3226, copy_1413, 1, 17, 18);  slice_scatter_3226 = copy_1413 = None
        slice_13227 = torch.ops.aten.slice.Tensor(slice_scatter_3229, 1, 17, 18)
        clone_419 = torch.ops.aten.clone.default(slice_13227, memory_format = torch.contiguous_format)
        copy_1415 = torch.ops.aten.copy.default(slice_13227, full_default);  slice_13227 = None
        slice_scatter_3262 = torch.ops.aten.slice_scatter.default(slice_scatter_3229, copy_1415, 1, 17, 18);  slice_scatter_3229 = copy_1415 = None
        slice_13238 = torch.ops.aten.slice.Tensor(slice_scatter_3232, 1, 17, 18)
        clone_420 = torch.ops.aten.clone.default(slice_13238, memory_format = torch.contiguous_format)
        copy_1417 = torch.ops.aten.copy.default(slice_13238, full_default);  slice_13238 = None
        slice_scatter_3265 = torch.ops.aten.slice_scatter.default(slice_scatter_3232, copy_1417, 1, 17, 18);  slice_scatter_3232 = copy_1417 = None
        slice_13249 = torch.ops.aten.slice.Tensor(slice_scatter_3235, 1, 17, 18)
        clone_421 = torch.ops.aten.clone.default(slice_13249, memory_format = torch.contiguous_format)
        copy_1419 = torch.ops.aten.copy.default(slice_13249, full_default);  slice_13249 = None
        slice_scatter_3268 = torch.ops.aten.slice_scatter.default(slice_scatter_3235, copy_1419, 1, 17, 18);  slice_scatter_3235 = copy_1419 = None
        slice_13260 = torch.ops.aten.slice.Tensor(slice_scatter_3238, 1, 17, 18)
        clone_422 = torch.ops.aten.clone.default(slice_13260, memory_format = torch.contiguous_format)
        copy_1421 = torch.ops.aten.copy.default(slice_13260, full_default);  slice_13260 = None
        slice_scatter_3271 = torch.ops.aten.slice_scatter.default(slice_scatter_3238, copy_1421, 1, 17, 18);  slice_scatter_3238 = copy_1421 = None
        add_142 = torch.ops.aten.add.Tensor(add_141, clamp_min_85)
        clamp_min_87 = torch.ops.aten.clamp_min.default(add_142, 1e-06)
        div_35 = torch.ops.aten.div.Tensor(add_141, clamp_min_87)
        sub_71 = torch.ops.aten.sub.Tensor(1.0, div_35)
        mul_251 = torch.ops.aten.mul.Tensor(sub_71, add_141)
        ge_230 = torch.ops.aten.ge.Scalar(mul_251, 1e-06);  mul_251 = None
        where_230 = torch.ops.aten.where.self(ge_230, add_1479, full_default_9);  ge_230 = add_1479 = None
        mul_1954 = torch.ops.aten.mul.Tensor(where_230, sub_71);  sub_71 = None
        mul_1955 = torch.ops.aten.mul.Tensor(where_230, add_141);  where_230 = add_141 = None
        neg_138 = torch.ops.aten.neg.default(mul_1955);  mul_1955 = None
        add_1480 = torch.ops.aten.add.Tensor(clone_422, neg_138);  clone_422 = neg_138 = None
        mul_1956 = torch.ops.aten.mul.Tensor(clone_418, exp_35);  clone_418 = exp_35 = None
        add_1481 = torch.ops.aten.add.Tensor(add_1475, mul_1956);  add_1475 = mul_1956 = None
        where_231 = torch.ops.aten.where.self(logical_and_46, add_1481, full_default_9);  logical_and_46 = add_1481 = None
        mul_1957 = torch.ops.aten.mul.Tensor(where_231, 0.02)
        slice_2276 = torch.ops.aten.slice.Tensor(primals_4, 1, 17, 18)
        mul_248 = torch.ops.aten.mul.Tensor(add_136, slice_2276);  add_136 = None
        mul_1958 = torch.ops.aten.mul.Tensor(mul_1957, mul_248);  mul_248 = None
        sub_68 = torch.ops.aten.sub.Tensor(div_34, 1.0)
        mul_1959 = torch.ops.aten.mul.Tensor(mul_1957, sub_68);  mul_1957 = None
        mul_1960 = torch.ops.aten.mul.Tensor(mul_1959, slice_2276);  mul_1959 = slice_2276 = None
        add_1482 = torch.ops.aten.add.Tensor(add_1476, mul_1960);  add_1476 = mul_1960 = None
        div_405 = torch.ops.aten.div.Tensor(div_35, clamp_min_87);  div_35 = None
        neg_139 = torch.ops.aten.neg.default(add_1480)
        mul_1961 = torch.ops.aten.mul.Tensor(neg_139, div_405);  neg_139 = div_405 = None
        div_406 = torch.ops.aten.div.Tensor(add_1480, clamp_min_87);  add_1480 = clamp_min_87 = None
        add_1483 = torch.ops.aten.add.Tensor(mul_1954, div_406);  mul_1954 = div_406 = None
        ge_232 = torch.ops.aten.ge.Scalar(add_142, 1e-06);  add_142 = None
        where_232 = torch.ops.aten.where.self(ge_232, mul_1961, full_default_9);  ge_232 = mul_1961 = None
        add_1484 = torch.ops.aten.add.Tensor(add_1483, where_232);  add_1483 = None
        add_1485 = torch.ops.aten.add.Tensor(clone_419, where_232);  clone_419 = where_232 = None
        mul_1962 = torch.ops.aten.mul.Tensor(add_1484, 0.25)
        add_1486 = torch.ops.aten.add.Tensor(clone_420, mul_1962);  clone_420 = mul_1962 = None
        sub_302 = torch.ops.aten.sub.Tensor(1, sigmoid_17)
        mul_1963 = torch.ops.aten.mul.Tensor(sigmoid_17, sub_302);  sigmoid_17 = sub_302 = None
        mul_1964 = torch.ops.aten.mul.Tensor(add_1486, mul_1963);  add_1486 = mul_1963 = None
        mul_1965 = torch.ops.aten.mul.Tensor(mul_1964, 2.0)
        add_1487 = torch.ops.aten.add.Tensor(add_1477, mul_1965);  add_1477 = mul_1965 = None
        mul_1966 = torch.ops.aten.mul.Tensor(mul_1964, 4.0);  mul_1964 = None
        add_1488 = torch.ops.aten.add.Tensor(add_1478, mul_1966);  add_1478 = mul_1966 = None
        where_233 = torch.ops.aten.where.self(ge_233, add_1487, full_default_9);  ge_233 = add_1487 = None
        mul_1967 = torch.ops.aten.mul.Tensor(where_233, 0.05)
        mul_1968 = torch.ops.aten.mul.Tensor(mul_1967, sub_68);  mul_1967 = sub_68 = None
        add_1489 = torch.ops.aten.add.Tensor(mul_1958, mul_1968);  mul_1958 = None
        add_1490 = torch.ops.aten.add.Tensor(add_1489, mul_1968);  add_1489 = mul_1968 = None
        mul_1970 = torch.ops.aten.mul.Tensor(where_233, 0.95);  where_233 = None
        add_1491 = torch.ops.aten.add.Tensor(clone_421, add_1490);  clone_421 = add_1490 = None
        mul_1971 = torch.ops.aten.mul.Tensor(add_1488, 0.05)
        add_1492 = torch.ops.aten.add.Tensor(add_1491, mul_1971);  add_1491 = mul_1971 = None
        mul_1972 = torch.ops.aten.mul.Tensor(add_1488, 0.95);  add_1488 = None
        convert_element_type_46 = torch.ops.prims.convert_element_type.default(add_1482, torch.bfloat16)
        mul_1973 = torch.ops.aten.mul.Tensor(convert_element_type_46, 0.05);  convert_element_type_46 = None
        mul_1974 = torch.ops.aten.mul.Tensor(add_1482, 0.95);  add_1482 = None
        div_408 = torch.ops.aten.div.Tensor(div_34, clamp_min_85);  div_34 = None
        neg_140 = torch.ops.aten.neg.default(add_1492)
        mul_1975 = torch.ops.aten.mul.Tensor(neg_140, div_408);  neg_140 = div_408 = None
        div_409 = torch.ops.aten.div.Tensor(add_1492, clamp_min_85);  add_1492 = clamp_min_85 = None
        add_1493 = torch.ops.aten.add.Tensor(add_1485, mul_1975);  add_1485 = mul_1975 = None
        slice_scatter_3274 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1973, 1, 17, 18);  mul_1973 = None
        add_1494 = torch.ops.aten.add.Tensor(add_1473, slice_scatter_3274);  add_1473 = slice_scatter_3274 = None
        slice_scatter_3277 = torch.ops.aten.slice_scatter.default(full_default_17, div_409, 1, 17, 18);  div_409 = None
        add_1495 = torch.ops.aten.add.Tensor(add_1474, slice_scatter_3277);  add_1474 = slice_scatter_3277 = None
        ge_234 = torch.ops.aten.ge.Scalar(exp_33, 1e-06)
        where_234 = torch.ops.aten.where.self(ge_234, add_1493, full_default_9);  ge_234 = add_1493 = None
        mul_1976 = torch.ops.aten.mul.Tensor(where_234, exp_33);  where_234 = None
        add_1496 = torch.ops.aten.add.Tensor(where_231, mul_1976);  where_231 = mul_1976 = None
        slice_13271 = torch.ops.aten.slice.Tensor(slice_scatter_3247, 1, 16, 17)
        clone_423 = torch.ops.aten.clone.default(slice_13271, memory_format = torch.contiguous_format)
        copy_1423 = torch.ops.aten.copy.default(slice_13271, full_default);  slice_13271 = None
        slice_scatter_3280 = torch.ops.aten.slice_scatter.default(slice_scatter_3247, copy_1423, 1, 16, 17);  slice_scatter_3247 = copy_1423 = None
        add_1497 = torch.ops.aten.add.Tensor(mul_1974, clone_423);  mul_1974 = clone_423 = None
        slice_13282 = torch.ops.aten.slice.Tensor(slice_scatter_3250, 1, 16, 17)
        clone_424 = torch.ops.aten.clone.default(slice_13282, memory_format = torch.contiguous_format)
        copy_1425 = torch.ops.aten.copy.default(slice_13282, full_default);  slice_13282 = None
        slice_scatter_3283 = torch.ops.aten.slice_scatter.default(slice_scatter_3250, copy_1425, 1, 16, 17);  slice_scatter_3250 = copy_1425 = None
        add_1498 = torch.ops.aten.add.Tensor(mul_1970, clone_424);  mul_1970 = clone_424 = None
        slice_13293 = torch.ops.aten.slice.Tensor(slice_scatter_3253, 1, 16, 17)
        clone_425 = torch.ops.aten.clone.default(slice_13293, memory_format = torch.contiguous_format)
        copy_1427 = torch.ops.aten.copy.default(slice_13293, full_default);  slice_13293 = None
        slice_scatter_3286 = torch.ops.aten.slice_scatter.default(slice_scatter_3253, copy_1427, 1, 16, 17);  slice_scatter_3253 = copy_1427 = None
        add_1499 = torch.ops.aten.add.Tensor(mul_1972, clone_425);  mul_1972 = clone_425 = None
        slice_13304 = torch.ops.aten.slice.Tensor(slice_scatter_3256, 1, 16, 17)
        clone_426 = torch.ops.aten.clone.default(slice_13304, memory_format = torch.contiguous_format)
        copy_1429 = torch.ops.aten.copy.default(slice_13304, full_default);  slice_13304 = None
        slice_scatter_3289 = torch.ops.aten.slice_scatter.default(slice_scatter_3256, copy_1429, 1, 16, 17);  slice_scatter_3256 = copy_1429 = None
        add_1500 = torch.ops.aten.add.Tensor(add_1484, clone_426);  add_1484 = clone_426 = None
        slice_13315 = torch.ops.aten.slice.Tensor(slice_scatter_3259, 1, 16, 17)
        clone_427 = torch.ops.aten.clone.default(slice_13315, memory_format = torch.contiguous_format)
        copy_1431 = torch.ops.aten.copy.default(slice_13315, full_default);  slice_13315 = None
        slice_scatter_3292 = torch.ops.aten.slice_scatter.default(slice_scatter_3259, copy_1431, 1, 16, 17);  slice_scatter_3259 = copy_1431 = None
        slice_13326 = torch.ops.aten.slice.Tensor(slice_scatter_3262, 1, 16, 17)
        clone_428 = torch.ops.aten.clone.default(slice_13326, memory_format = torch.contiguous_format)
        copy_1433 = torch.ops.aten.copy.default(slice_13326, full_default);  slice_13326 = None
        slice_scatter_3295 = torch.ops.aten.slice_scatter.default(slice_scatter_3262, copy_1433, 1, 16, 17);  slice_scatter_3262 = copy_1433 = None
        slice_13337 = torch.ops.aten.slice.Tensor(slice_scatter_3265, 1, 16, 17)
        clone_429 = torch.ops.aten.clone.default(slice_13337, memory_format = torch.contiguous_format)
        copy_1435 = torch.ops.aten.copy.default(slice_13337, full_default);  slice_13337 = None
        slice_scatter_3298 = torch.ops.aten.slice_scatter.default(slice_scatter_3265, copy_1435, 1, 16, 17);  slice_scatter_3265 = copy_1435 = None
        slice_13348 = torch.ops.aten.slice.Tensor(slice_scatter_3268, 1, 16, 17)
        clone_430 = torch.ops.aten.clone.default(slice_13348, memory_format = torch.contiguous_format)
        copy_1437 = torch.ops.aten.copy.default(slice_13348, full_default);  slice_13348 = None
        slice_scatter_3301 = torch.ops.aten.slice_scatter.default(slice_scatter_3268, copy_1437, 1, 16, 17);  slice_scatter_3268 = copy_1437 = None
        slice_13359 = torch.ops.aten.slice.Tensor(slice_scatter_3271, 1, 16, 17)
        clone_431 = torch.ops.aten.clone.default(slice_13359, memory_format = torch.contiguous_format)
        copy_1439 = torch.ops.aten.copy.default(slice_13359, full_default);  slice_13359 = None
        slice_scatter_3304 = torch.ops.aten.slice_scatter.default(slice_scatter_3271, copy_1439, 1, 16, 17);  slice_scatter_3271 = copy_1439 = None
        add_134 = torch.ops.aten.add.Tensor(add_133, clamp_min_80)
        clamp_min_82 = torch.ops.aten.clamp_min.default(add_134, 1e-06)
        div_33 = torch.ops.aten.div.Tensor(add_133, clamp_min_82)
        sub_67 = torch.ops.aten.sub.Tensor(1.0, div_33)
        mul_237 = torch.ops.aten.mul.Tensor(sub_67, add_133)
        ge_235 = torch.ops.aten.ge.Scalar(mul_237, 1e-06);  mul_237 = None
        where_235 = torch.ops.aten.where.self(ge_235, add_1500, full_default_9);  ge_235 = add_1500 = None
        mul_1977 = torch.ops.aten.mul.Tensor(where_235, sub_67);  sub_67 = None
        mul_1978 = torch.ops.aten.mul.Tensor(where_235, add_133);  where_235 = add_133 = None
        neg_141 = torch.ops.aten.neg.default(mul_1978);  mul_1978 = None
        add_1501 = torch.ops.aten.add.Tensor(clone_431, neg_141);  clone_431 = neg_141 = None
        mul_1979 = torch.ops.aten.mul.Tensor(clone_427, exp_33);  clone_427 = exp_33 = None
        add_1502 = torch.ops.aten.add.Tensor(add_1496, mul_1979);  add_1496 = mul_1979 = None
        where_236 = torch.ops.aten.where.self(logical_and_47, add_1502, full_default_9);  logical_and_47 = add_1502 = None
        mul_1980 = torch.ops.aten.mul.Tensor(where_236, 0.02)
        slice_2141 = torch.ops.aten.slice.Tensor(primals_4, 1, 16, 17)
        mul_234 = torch.ops.aten.mul.Tensor(add_128, slice_2141);  add_128 = None
        mul_1981 = torch.ops.aten.mul.Tensor(mul_1980, mul_234);  mul_234 = None
        sub_64 = torch.ops.aten.sub.Tensor(div_32, 1.0)
        mul_1982 = torch.ops.aten.mul.Tensor(mul_1980, sub_64);  mul_1980 = None
        mul_1983 = torch.ops.aten.mul.Tensor(mul_1982, slice_2141);  mul_1982 = slice_2141 = None
        add_1503 = torch.ops.aten.add.Tensor(add_1497, mul_1983);  add_1497 = mul_1983 = None
        div_411 = torch.ops.aten.div.Tensor(div_33, clamp_min_82);  div_33 = None
        neg_142 = torch.ops.aten.neg.default(add_1501)
        mul_1984 = torch.ops.aten.mul.Tensor(neg_142, div_411);  neg_142 = div_411 = None
        div_412 = torch.ops.aten.div.Tensor(add_1501, clamp_min_82);  add_1501 = clamp_min_82 = None
        add_1504 = torch.ops.aten.add.Tensor(mul_1977, div_412);  mul_1977 = div_412 = None
        ge_237 = torch.ops.aten.ge.Scalar(add_134, 1e-06);  add_134 = None
        where_237 = torch.ops.aten.where.self(ge_237, mul_1984, full_default_9);  ge_237 = mul_1984 = None
        add_1505 = torch.ops.aten.add.Tensor(add_1504, where_237);  add_1504 = None
        add_1506 = torch.ops.aten.add.Tensor(clone_428, where_237);  clone_428 = where_237 = None
        mul_1985 = torch.ops.aten.mul.Tensor(add_1505, 0.25)
        add_1507 = torch.ops.aten.add.Tensor(clone_429, mul_1985);  clone_429 = mul_1985 = None
        sub_303 = torch.ops.aten.sub.Tensor(1, sigmoid_16)
        mul_1986 = torch.ops.aten.mul.Tensor(sigmoid_16, sub_303);  sigmoid_16 = sub_303 = None
        mul_1987 = torch.ops.aten.mul.Tensor(add_1507, mul_1986);  add_1507 = mul_1986 = None
        mul_1988 = torch.ops.aten.mul.Tensor(mul_1987, 2.0)
        add_1508 = torch.ops.aten.add.Tensor(add_1498, mul_1988);  add_1498 = mul_1988 = None
        mul_1989 = torch.ops.aten.mul.Tensor(mul_1987, 4.0);  mul_1987 = None
        add_1509 = torch.ops.aten.add.Tensor(add_1499, mul_1989);  add_1499 = mul_1989 = None
        where_238 = torch.ops.aten.where.self(ge_238, add_1508, full_default_9);  ge_238 = add_1508 = None
        mul_1990 = torch.ops.aten.mul.Tensor(where_238, 0.05)
        mul_1991 = torch.ops.aten.mul.Tensor(mul_1990, sub_64);  mul_1990 = sub_64 = None
        add_1510 = torch.ops.aten.add.Tensor(mul_1981, mul_1991);  mul_1981 = None
        add_1511 = torch.ops.aten.add.Tensor(add_1510, mul_1991);  add_1510 = mul_1991 = None
        mul_1993 = torch.ops.aten.mul.Tensor(where_238, 0.95);  where_238 = None
        add_1512 = torch.ops.aten.add.Tensor(clone_430, add_1511);  clone_430 = add_1511 = None
        mul_1994 = torch.ops.aten.mul.Tensor(add_1509, 0.05)
        add_1513 = torch.ops.aten.add.Tensor(add_1512, mul_1994);  add_1512 = mul_1994 = None
        mul_1995 = torch.ops.aten.mul.Tensor(add_1509, 0.95);  add_1509 = None
        convert_element_type_47 = torch.ops.prims.convert_element_type.default(add_1503, torch.bfloat16)
        mul_1996 = torch.ops.aten.mul.Tensor(convert_element_type_47, 0.05);  convert_element_type_47 = None
        mul_1997 = torch.ops.aten.mul.Tensor(add_1503, 0.95);  add_1503 = None
        div_414 = torch.ops.aten.div.Tensor(div_32, clamp_min_80);  div_32 = None
        neg_143 = torch.ops.aten.neg.default(add_1513)
        mul_1998 = torch.ops.aten.mul.Tensor(neg_143, div_414);  neg_143 = div_414 = None
        div_415 = torch.ops.aten.div.Tensor(add_1513, clamp_min_80);  add_1513 = clamp_min_80 = None
        add_1514 = torch.ops.aten.add.Tensor(add_1506, mul_1998);  add_1506 = mul_1998 = None
        slice_scatter_3307 = torch.ops.aten.slice_scatter.default(full_default_14, mul_1996, 1, 16, 17);  mul_1996 = None
        add_1515 = torch.ops.aten.add.Tensor(add_1494, slice_scatter_3307);  add_1494 = slice_scatter_3307 = None
        slice_scatter_3310 = torch.ops.aten.slice_scatter.default(full_default_17, div_415, 1, 16, 17);  div_415 = None
        add_1516 = torch.ops.aten.add.Tensor(add_1495, slice_scatter_3310);  add_1495 = slice_scatter_3310 = None
        ge_239 = torch.ops.aten.ge.Scalar(exp_31, 1e-06)
        where_239 = torch.ops.aten.where.self(ge_239, add_1514, full_default_9);  ge_239 = add_1514 = None
        mul_1999 = torch.ops.aten.mul.Tensor(where_239, exp_31);  where_239 = None
        add_1517 = torch.ops.aten.add.Tensor(where_236, mul_1999);  where_236 = mul_1999 = None
        slice_13370 = torch.ops.aten.slice.Tensor(slice_scatter_3280, 1, 15, 16)
        clone_432 = torch.ops.aten.clone.default(slice_13370, memory_format = torch.contiguous_format)
        copy_1441 = torch.ops.aten.copy.default(slice_13370, full_default);  slice_13370 = None
        slice_scatter_3313 = torch.ops.aten.slice_scatter.default(slice_scatter_3280, copy_1441, 1, 15, 16);  slice_scatter_3280 = copy_1441 = None
        add_1518 = torch.ops.aten.add.Tensor(mul_1997, clone_432);  mul_1997 = clone_432 = None
        slice_13381 = torch.ops.aten.slice.Tensor(slice_scatter_3283, 1, 15, 16)
        clone_433 = torch.ops.aten.clone.default(slice_13381, memory_format = torch.contiguous_format)
        copy_1443 = torch.ops.aten.copy.default(slice_13381, full_default);  slice_13381 = None
        slice_scatter_3316 = torch.ops.aten.slice_scatter.default(slice_scatter_3283, copy_1443, 1, 15, 16);  slice_scatter_3283 = copy_1443 = None
        add_1519 = torch.ops.aten.add.Tensor(mul_1993, clone_433);  mul_1993 = clone_433 = None
        slice_13392 = torch.ops.aten.slice.Tensor(slice_scatter_3286, 1, 15, 16)
        clone_434 = torch.ops.aten.clone.default(slice_13392, memory_format = torch.contiguous_format)
        copy_1445 = torch.ops.aten.copy.default(slice_13392, full_default);  slice_13392 = None
        slice_scatter_3319 = torch.ops.aten.slice_scatter.default(slice_scatter_3286, copy_1445, 1, 15, 16);  slice_scatter_3286 = copy_1445 = None
        add_1520 = torch.ops.aten.add.Tensor(mul_1995, clone_434);  mul_1995 = clone_434 = None
        slice_13403 = torch.ops.aten.slice.Tensor(slice_scatter_3289, 1, 15, 16)
        clone_435 = torch.ops.aten.clone.default(slice_13403, memory_format = torch.contiguous_format)
        copy_1447 = torch.ops.aten.copy.default(slice_13403, full_default);  slice_13403 = None
        slice_scatter_3322 = torch.ops.aten.slice_scatter.default(slice_scatter_3289, copy_1447, 1, 15, 16);  slice_scatter_3289 = copy_1447 = None
        add_1521 = torch.ops.aten.add.Tensor(add_1505, clone_435);  add_1505 = clone_435 = None
        slice_13414 = torch.ops.aten.slice.Tensor(slice_scatter_3292, 1, 15, 16)
        clone_436 = torch.ops.aten.clone.default(slice_13414, memory_format = torch.contiguous_format)
        copy_1449 = torch.ops.aten.copy.default(slice_13414, full_default);  slice_13414 = None
        slice_scatter_3325 = torch.ops.aten.slice_scatter.default(slice_scatter_3292, copy_1449, 1, 15, 16);  slice_scatter_3292 = copy_1449 = None
        slice_13425 = torch.ops.aten.slice.Tensor(slice_scatter_3295, 1, 15, 16)
        clone_437 = torch.ops.aten.clone.default(slice_13425, memory_format = torch.contiguous_format)
        copy_1451 = torch.ops.aten.copy.default(slice_13425, full_default);  slice_13425 = None
        slice_scatter_3328 = torch.ops.aten.slice_scatter.default(slice_scatter_3295, copy_1451, 1, 15, 16);  slice_scatter_3295 = copy_1451 = None
        slice_13436 = torch.ops.aten.slice.Tensor(slice_scatter_3298, 1, 15, 16)
        clone_438 = torch.ops.aten.clone.default(slice_13436, memory_format = torch.contiguous_format)
        copy_1453 = torch.ops.aten.copy.default(slice_13436, full_default);  slice_13436 = None
        slice_scatter_3331 = torch.ops.aten.slice_scatter.default(slice_scatter_3298, copy_1453, 1, 15, 16);  slice_scatter_3298 = copy_1453 = None
        slice_13447 = torch.ops.aten.slice.Tensor(slice_scatter_3301, 1, 15, 16)
        clone_439 = torch.ops.aten.clone.default(slice_13447, memory_format = torch.contiguous_format)
        copy_1455 = torch.ops.aten.copy.default(slice_13447, full_default);  slice_13447 = None
        slice_scatter_3334 = torch.ops.aten.slice_scatter.default(slice_scatter_3301, copy_1455, 1, 15, 16);  slice_scatter_3301 = copy_1455 = None
        slice_13458 = torch.ops.aten.slice.Tensor(slice_scatter_3304, 1, 15, 16)
        clone_440 = torch.ops.aten.clone.default(slice_13458, memory_format = torch.contiguous_format)
        copy_1457 = torch.ops.aten.copy.default(slice_13458, full_default);  slice_13458 = None
        slice_scatter_3337 = torch.ops.aten.slice_scatter.default(slice_scatter_3304, copy_1457, 1, 15, 16);  slice_scatter_3304 = copy_1457 = None
        add_126 = torch.ops.aten.add.Tensor(add_125, clamp_min_75)
        clamp_min_77 = torch.ops.aten.clamp_min.default(add_126, 1e-06)
        div_31 = torch.ops.aten.div.Tensor(add_125, clamp_min_77)
        sub_63 = torch.ops.aten.sub.Tensor(1.0, div_31)
        mul_223 = torch.ops.aten.mul.Tensor(sub_63, add_125)
        ge_240 = torch.ops.aten.ge.Scalar(mul_223, 1e-06);  mul_223 = None
        where_240 = torch.ops.aten.where.self(ge_240, add_1521, full_default_9);  ge_240 = add_1521 = None
        mul_2000 = torch.ops.aten.mul.Tensor(where_240, sub_63);  sub_63 = None
        mul_2001 = torch.ops.aten.mul.Tensor(where_240, add_125);  where_240 = add_125 = None
        neg_144 = torch.ops.aten.neg.default(mul_2001);  mul_2001 = None
        add_1522 = torch.ops.aten.add.Tensor(clone_440, neg_144);  clone_440 = neg_144 = None
        mul_2002 = torch.ops.aten.mul.Tensor(clone_436, exp_31);  clone_436 = exp_31 = None
        add_1523 = torch.ops.aten.add.Tensor(add_1517, mul_2002);  add_1517 = mul_2002 = None
        where_241 = torch.ops.aten.where.self(logical_and_48, add_1523, full_default_9);  logical_and_48 = add_1523 = None
        mul_2003 = torch.ops.aten.mul.Tensor(where_241, 0.02)
        slice_2006 = torch.ops.aten.slice.Tensor(primals_4, 1, 15, 16)
        mul_220 = torch.ops.aten.mul.Tensor(add_120, slice_2006);  add_120 = None
        mul_2004 = torch.ops.aten.mul.Tensor(mul_2003, mul_220);  mul_220 = None
        sub_60 = torch.ops.aten.sub.Tensor(div_30, 1.0)
        mul_2005 = torch.ops.aten.mul.Tensor(mul_2003, sub_60);  mul_2003 = None
        mul_2006 = torch.ops.aten.mul.Tensor(mul_2005, slice_2006);  mul_2005 = slice_2006 = None
        add_1524 = torch.ops.aten.add.Tensor(add_1518, mul_2006);  add_1518 = mul_2006 = None
        div_417 = torch.ops.aten.div.Tensor(div_31, clamp_min_77);  div_31 = None
        neg_145 = torch.ops.aten.neg.default(add_1522)
        mul_2007 = torch.ops.aten.mul.Tensor(neg_145, div_417);  neg_145 = div_417 = None
        div_418 = torch.ops.aten.div.Tensor(add_1522, clamp_min_77);  add_1522 = clamp_min_77 = None
        add_1525 = torch.ops.aten.add.Tensor(mul_2000, div_418);  mul_2000 = div_418 = None
        ge_242 = torch.ops.aten.ge.Scalar(add_126, 1e-06);  add_126 = None
        where_242 = torch.ops.aten.where.self(ge_242, mul_2007, full_default_9);  ge_242 = mul_2007 = None
        add_1526 = torch.ops.aten.add.Tensor(add_1525, where_242);  add_1525 = None
        add_1527 = torch.ops.aten.add.Tensor(clone_437, where_242);  clone_437 = where_242 = None
        mul_2008 = torch.ops.aten.mul.Tensor(add_1526, 0.25)
        add_1528 = torch.ops.aten.add.Tensor(clone_438, mul_2008);  clone_438 = mul_2008 = None
        sub_304 = torch.ops.aten.sub.Tensor(1, sigmoid_15)
        mul_2009 = torch.ops.aten.mul.Tensor(sigmoid_15, sub_304);  sigmoid_15 = sub_304 = None
        mul_2010 = torch.ops.aten.mul.Tensor(add_1528, mul_2009);  add_1528 = mul_2009 = None
        mul_2011 = torch.ops.aten.mul.Tensor(mul_2010, 2.0)
        add_1529 = torch.ops.aten.add.Tensor(add_1519, mul_2011);  add_1519 = mul_2011 = None
        mul_2012 = torch.ops.aten.mul.Tensor(mul_2010, 4.0);  mul_2010 = None
        add_1530 = torch.ops.aten.add.Tensor(add_1520, mul_2012);  add_1520 = mul_2012 = None
        where_243 = torch.ops.aten.where.self(ge_243, add_1529, full_default_9);  ge_243 = add_1529 = None
        mul_2013 = torch.ops.aten.mul.Tensor(where_243, 0.05)
        mul_2014 = torch.ops.aten.mul.Tensor(mul_2013, sub_60);  mul_2013 = sub_60 = None
        add_1531 = torch.ops.aten.add.Tensor(mul_2004, mul_2014);  mul_2004 = None
        add_1532 = torch.ops.aten.add.Tensor(add_1531, mul_2014);  add_1531 = mul_2014 = None
        mul_2016 = torch.ops.aten.mul.Tensor(where_243, 0.95);  where_243 = None
        add_1533 = torch.ops.aten.add.Tensor(clone_439, add_1532);  clone_439 = add_1532 = None
        mul_2017 = torch.ops.aten.mul.Tensor(add_1530, 0.05)
        add_1534 = torch.ops.aten.add.Tensor(add_1533, mul_2017);  add_1533 = mul_2017 = None
        mul_2018 = torch.ops.aten.mul.Tensor(add_1530, 0.95);  add_1530 = None
        convert_element_type_48 = torch.ops.prims.convert_element_type.default(add_1524, torch.bfloat16)
        mul_2019 = torch.ops.aten.mul.Tensor(convert_element_type_48, 0.05);  convert_element_type_48 = None
        mul_2020 = torch.ops.aten.mul.Tensor(add_1524, 0.95);  add_1524 = None
        div_420 = torch.ops.aten.div.Tensor(div_30, clamp_min_75);  div_30 = None
        neg_146 = torch.ops.aten.neg.default(add_1534)
        mul_2021 = torch.ops.aten.mul.Tensor(neg_146, div_420);  neg_146 = div_420 = None
        div_421 = torch.ops.aten.div.Tensor(add_1534, clamp_min_75);  add_1534 = clamp_min_75 = None
        add_1535 = torch.ops.aten.add.Tensor(add_1527, mul_2021);  add_1527 = mul_2021 = None
        slice_scatter_3340 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2019, 1, 15, 16);  mul_2019 = None
        add_1536 = torch.ops.aten.add.Tensor(add_1515, slice_scatter_3340);  add_1515 = slice_scatter_3340 = None
        slice_scatter_3343 = torch.ops.aten.slice_scatter.default(full_default_17, div_421, 1, 15, 16);  div_421 = None
        add_1537 = torch.ops.aten.add.Tensor(add_1516, slice_scatter_3343);  add_1516 = slice_scatter_3343 = None
        ge_244 = torch.ops.aten.ge.Scalar(exp_29, 1e-06)
        where_244 = torch.ops.aten.where.self(ge_244, add_1535, full_default_9);  ge_244 = add_1535 = None
        mul_2022 = torch.ops.aten.mul.Tensor(where_244, exp_29);  where_244 = None
        add_1538 = torch.ops.aten.add.Tensor(where_241, mul_2022);  where_241 = mul_2022 = None
        slice_13469 = torch.ops.aten.slice.Tensor(slice_scatter_3313, 1, 14, 15)
        clone_441 = torch.ops.aten.clone.default(slice_13469, memory_format = torch.contiguous_format)
        copy_1459 = torch.ops.aten.copy.default(slice_13469, full_default);  slice_13469 = None
        slice_scatter_3346 = torch.ops.aten.slice_scatter.default(slice_scatter_3313, copy_1459, 1, 14, 15);  slice_scatter_3313 = copy_1459 = None
        add_1539 = torch.ops.aten.add.Tensor(mul_2020, clone_441);  mul_2020 = clone_441 = None
        slice_13480 = torch.ops.aten.slice.Tensor(slice_scatter_3316, 1, 14, 15)
        clone_442 = torch.ops.aten.clone.default(slice_13480, memory_format = torch.contiguous_format)
        copy_1461 = torch.ops.aten.copy.default(slice_13480, full_default);  slice_13480 = None
        slice_scatter_3349 = torch.ops.aten.slice_scatter.default(slice_scatter_3316, copy_1461, 1, 14, 15);  slice_scatter_3316 = copy_1461 = None
        add_1540 = torch.ops.aten.add.Tensor(mul_2016, clone_442);  mul_2016 = clone_442 = None
        slice_13491 = torch.ops.aten.slice.Tensor(slice_scatter_3319, 1, 14, 15)
        clone_443 = torch.ops.aten.clone.default(slice_13491, memory_format = torch.contiguous_format)
        copy_1463 = torch.ops.aten.copy.default(slice_13491, full_default);  slice_13491 = None
        slice_scatter_3352 = torch.ops.aten.slice_scatter.default(slice_scatter_3319, copy_1463, 1, 14, 15);  slice_scatter_3319 = copy_1463 = None
        add_1541 = torch.ops.aten.add.Tensor(mul_2018, clone_443);  mul_2018 = clone_443 = None
        slice_13502 = torch.ops.aten.slice.Tensor(slice_scatter_3322, 1, 14, 15)
        clone_444 = torch.ops.aten.clone.default(slice_13502, memory_format = torch.contiguous_format)
        copy_1465 = torch.ops.aten.copy.default(slice_13502, full_default);  slice_13502 = None
        slice_scatter_3355 = torch.ops.aten.slice_scatter.default(slice_scatter_3322, copy_1465, 1, 14, 15);  slice_scatter_3322 = copy_1465 = None
        add_1542 = torch.ops.aten.add.Tensor(add_1526, clone_444);  add_1526 = clone_444 = None
        slice_13513 = torch.ops.aten.slice.Tensor(slice_scatter_3325, 1, 14, 15)
        clone_445 = torch.ops.aten.clone.default(slice_13513, memory_format = torch.contiguous_format)
        copy_1467 = torch.ops.aten.copy.default(slice_13513, full_default);  slice_13513 = None
        slice_scatter_3358 = torch.ops.aten.slice_scatter.default(slice_scatter_3325, copy_1467, 1, 14, 15);  slice_scatter_3325 = copy_1467 = None
        slice_13524 = torch.ops.aten.slice.Tensor(slice_scatter_3328, 1, 14, 15)
        clone_446 = torch.ops.aten.clone.default(slice_13524, memory_format = torch.contiguous_format)
        copy_1469 = torch.ops.aten.copy.default(slice_13524, full_default);  slice_13524 = None
        slice_scatter_3361 = torch.ops.aten.slice_scatter.default(slice_scatter_3328, copy_1469, 1, 14, 15);  slice_scatter_3328 = copy_1469 = None
        slice_13535 = torch.ops.aten.slice.Tensor(slice_scatter_3331, 1, 14, 15)
        clone_447 = torch.ops.aten.clone.default(slice_13535, memory_format = torch.contiguous_format)
        copy_1471 = torch.ops.aten.copy.default(slice_13535, full_default);  slice_13535 = None
        slice_scatter_3364 = torch.ops.aten.slice_scatter.default(slice_scatter_3331, copy_1471, 1, 14, 15);  slice_scatter_3331 = copy_1471 = None
        slice_13546 = torch.ops.aten.slice.Tensor(slice_scatter_3334, 1, 14, 15)
        clone_448 = torch.ops.aten.clone.default(slice_13546, memory_format = torch.contiguous_format)
        copy_1473 = torch.ops.aten.copy.default(slice_13546, full_default);  slice_13546 = None
        slice_scatter_3367 = torch.ops.aten.slice_scatter.default(slice_scatter_3334, copy_1473, 1, 14, 15);  slice_scatter_3334 = copy_1473 = None
        slice_13557 = torch.ops.aten.slice.Tensor(slice_scatter_3337, 1, 14, 15)
        clone_449 = torch.ops.aten.clone.default(slice_13557, memory_format = torch.contiguous_format)
        copy_1475 = torch.ops.aten.copy.default(slice_13557, full_default);  slice_13557 = None
        slice_scatter_3370 = torch.ops.aten.slice_scatter.default(slice_scatter_3337, copy_1475, 1, 14, 15);  slice_scatter_3337 = copy_1475 = None
        add_118 = torch.ops.aten.add.Tensor(add_117, clamp_min_70)
        clamp_min_72 = torch.ops.aten.clamp_min.default(add_118, 1e-06)
        div_29 = torch.ops.aten.div.Tensor(add_117, clamp_min_72)
        sub_59 = torch.ops.aten.sub.Tensor(1.0, div_29)
        mul_209 = torch.ops.aten.mul.Tensor(sub_59, add_117)
        ge_245 = torch.ops.aten.ge.Scalar(mul_209, 1e-06);  mul_209 = None
        where_245 = torch.ops.aten.where.self(ge_245, add_1542, full_default_9);  ge_245 = add_1542 = None
        mul_2023 = torch.ops.aten.mul.Tensor(where_245, sub_59);  sub_59 = None
        mul_2024 = torch.ops.aten.mul.Tensor(where_245, add_117);  where_245 = add_117 = None
        neg_147 = torch.ops.aten.neg.default(mul_2024);  mul_2024 = None
        add_1543 = torch.ops.aten.add.Tensor(clone_449, neg_147);  clone_449 = neg_147 = None
        mul_2025 = torch.ops.aten.mul.Tensor(clone_445, exp_29);  clone_445 = exp_29 = None
        add_1544 = torch.ops.aten.add.Tensor(add_1538, mul_2025);  add_1538 = mul_2025 = None
        where_246 = torch.ops.aten.where.self(logical_and_49, add_1544, full_default_9);  logical_and_49 = add_1544 = None
        mul_2026 = torch.ops.aten.mul.Tensor(where_246, 0.02)
        slice_1871 = torch.ops.aten.slice.Tensor(primals_4, 1, 14, 15)
        mul_206 = torch.ops.aten.mul.Tensor(add_112, slice_1871);  add_112 = None
        mul_2027 = torch.ops.aten.mul.Tensor(mul_2026, mul_206);  mul_206 = None
        sub_56 = torch.ops.aten.sub.Tensor(div_28, 1.0)
        mul_2028 = torch.ops.aten.mul.Tensor(mul_2026, sub_56);  mul_2026 = None
        mul_2029 = torch.ops.aten.mul.Tensor(mul_2028, slice_1871);  mul_2028 = slice_1871 = None
        add_1545 = torch.ops.aten.add.Tensor(add_1539, mul_2029);  add_1539 = mul_2029 = None
        div_423 = torch.ops.aten.div.Tensor(div_29, clamp_min_72);  div_29 = None
        neg_148 = torch.ops.aten.neg.default(add_1543)
        mul_2030 = torch.ops.aten.mul.Tensor(neg_148, div_423);  neg_148 = div_423 = None
        div_424 = torch.ops.aten.div.Tensor(add_1543, clamp_min_72);  add_1543 = clamp_min_72 = None
        add_1546 = torch.ops.aten.add.Tensor(mul_2023, div_424);  mul_2023 = div_424 = None
        ge_247 = torch.ops.aten.ge.Scalar(add_118, 1e-06);  add_118 = None
        where_247 = torch.ops.aten.where.self(ge_247, mul_2030, full_default_9);  ge_247 = mul_2030 = None
        add_1547 = torch.ops.aten.add.Tensor(add_1546, where_247);  add_1546 = None
        add_1548 = torch.ops.aten.add.Tensor(clone_446, where_247);  clone_446 = where_247 = None
        mul_2031 = torch.ops.aten.mul.Tensor(add_1547, 0.25)
        add_1549 = torch.ops.aten.add.Tensor(clone_447, mul_2031);  clone_447 = mul_2031 = None
        sub_305 = torch.ops.aten.sub.Tensor(1, sigmoid_14)
        mul_2032 = torch.ops.aten.mul.Tensor(sigmoid_14, sub_305);  sigmoid_14 = sub_305 = None
        mul_2033 = torch.ops.aten.mul.Tensor(add_1549, mul_2032);  add_1549 = mul_2032 = None
        mul_2034 = torch.ops.aten.mul.Tensor(mul_2033, 2.0)
        add_1550 = torch.ops.aten.add.Tensor(add_1540, mul_2034);  add_1540 = mul_2034 = None
        mul_2035 = torch.ops.aten.mul.Tensor(mul_2033, 4.0);  mul_2033 = None
        add_1551 = torch.ops.aten.add.Tensor(add_1541, mul_2035);  add_1541 = mul_2035 = None
        where_248 = torch.ops.aten.where.self(ge_248, add_1550, full_default_9);  ge_248 = add_1550 = None
        mul_2036 = torch.ops.aten.mul.Tensor(where_248, 0.05)
        mul_2037 = torch.ops.aten.mul.Tensor(mul_2036, sub_56);  mul_2036 = sub_56 = None
        add_1552 = torch.ops.aten.add.Tensor(mul_2027, mul_2037);  mul_2027 = None
        add_1553 = torch.ops.aten.add.Tensor(add_1552, mul_2037);  add_1552 = mul_2037 = None
        mul_2039 = torch.ops.aten.mul.Tensor(where_248, 0.95);  where_248 = None
        add_1554 = torch.ops.aten.add.Tensor(clone_448, add_1553);  clone_448 = add_1553 = None
        mul_2040 = torch.ops.aten.mul.Tensor(add_1551, 0.05)
        add_1555 = torch.ops.aten.add.Tensor(add_1554, mul_2040);  add_1554 = mul_2040 = None
        mul_2041 = torch.ops.aten.mul.Tensor(add_1551, 0.95);  add_1551 = None
        convert_element_type_49 = torch.ops.prims.convert_element_type.default(add_1545, torch.bfloat16)
        mul_2042 = torch.ops.aten.mul.Tensor(convert_element_type_49, 0.05);  convert_element_type_49 = None
        mul_2043 = torch.ops.aten.mul.Tensor(add_1545, 0.95);  add_1545 = None
        div_426 = torch.ops.aten.div.Tensor(div_28, clamp_min_70);  div_28 = None
        neg_149 = torch.ops.aten.neg.default(add_1555)
        mul_2044 = torch.ops.aten.mul.Tensor(neg_149, div_426);  neg_149 = div_426 = None
        div_427 = torch.ops.aten.div.Tensor(add_1555, clamp_min_70);  add_1555 = clamp_min_70 = None
        add_1556 = torch.ops.aten.add.Tensor(add_1548, mul_2044);  add_1548 = mul_2044 = None
        slice_scatter_3373 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2042, 1, 14, 15);  mul_2042 = None
        add_1557 = torch.ops.aten.add.Tensor(add_1536, slice_scatter_3373);  add_1536 = slice_scatter_3373 = None
        slice_scatter_3376 = torch.ops.aten.slice_scatter.default(full_default_17, div_427, 1, 14, 15);  div_427 = None
        add_1558 = torch.ops.aten.add.Tensor(add_1537, slice_scatter_3376);  add_1537 = slice_scatter_3376 = None
        ge_249 = torch.ops.aten.ge.Scalar(exp_27, 1e-06)
        where_249 = torch.ops.aten.where.self(ge_249, add_1556, full_default_9);  ge_249 = add_1556 = None
        mul_2045 = torch.ops.aten.mul.Tensor(where_249, exp_27);  where_249 = None
        add_1559 = torch.ops.aten.add.Tensor(where_246, mul_2045);  where_246 = mul_2045 = None
        slice_13568 = torch.ops.aten.slice.Tensor(slice_scatter_3346, 1, 13, 14)
        clone_450 = torch.ops.aten.clone.default(slice_13568, memory_format = torch.contiguous_format)
        copy_1477 = torch.ops.aten.copy.default(slice_13568, full_default);  slice_13568 = None
        slice_scatter_3379 = torch.ops.aten.slice_scatter.default(slice_scatter_3346, copy_1477, 1, 13, 14);  slice_scatter_3346 = copy_1477 = None
        add_1560 = torch.ops.aten.add.Tensor(mul_2043, clone_450);  mul_2043 = clone_450 = None
        slice_13579 = torch.ops.aten.slice.Tensor(slice_scatter_3349, 1, 13, 14)
        clone_451 = torch.ops.aten.clone.default(slice_13579, memory_format = torch.contiguous_format)
        copy_1479 = torch.ops.aten.copy.default(slice_13579, full_default);  slice_13579 = None
        slice_scatter_3382 = torch.ops.aten.slice_scatter.default(slice_scatter_3349, copy_1479, 1, 13, 14);  slice_scatter_3349 = copy_1479 = None
        add_1561 = torch.ops.aten.add.Tensor(mul_2039, clone_451);  mul_2039 = clone_451 = None
        slice_13590 = torch.ops.aten.slice.Tensor(slice_scatter_3352, 1, 13, 14)
        clone_452 = torch.ops.aten.clone.default(slice_13590, memory_format = torch.contiguous_format)
        copy_1481 = torch.ops.aten.copy.default(slice_13590, full_default);  slice_13590 = None
        slice_scatter_3385 = torch.ops.aten.slice_scatter.default(slice_scatter_3352, copy_1481, 1, 13, 14);  slice_scatter_3352 = copy_1481 = None
        add_1562 = torch.ops.aten.add.Tensor(mul_2041, clone_452);  mul_2041 = clone_452 = None
        slice_13601 = torch.ops.aten.slice.Tensor(slice_scatter_3355, 1, 13, 14)
        clone_453 = torch.ops.aten.clone.default(slice_13601, memory_format = torch.contiguous_format)
        copy_1483 = torch.ops.aten.copy.default(slice_13601, full_default);  slice_13601 = None
        slice_scatter_3388 = torch.ops.aten.slice_scatter.default(slice_scatter_3355, copy_1483, 1, 13, 14);  slice_scatter_3355 = copy_1483 = None
        add_1563 = torch.ops.aten.add.Tensor(add_1547, clone_453);  add_1547 = clone_453 = None
        slice_13612 = torch.ops.aten.slice.Tensor(slice_scatter_3358, 1, 13, 14)
        clone_454 = torch.ops.aten.clone.default(slice_13612, memory_format = torch.contiguous_format)
        copy_1485 = torch.ops.aten.copy.default(slice_13612, full_default);  slice_13612 = None
        slice_scatter_3391 = torch.ops.aten.slice_scatter.default(slice_scatter_3358, copy_1485, 1, 13, 14);  slice_scatter_3358 = copy_1485 = None
        slice_13623 = torch.ops.aten.slice.Tensor(slice_scatter_3361, 1, 13, 14)
        clone_455 = torch.ops.aten.clone.default(slice_13623, memory_format = torch.contiguous_format)
        copy_1487 = torch.ops.aten.copy.default(slice_13623, full_default);  slice_13623 = None
        slice_scatter_3394 = torch.ops.aten.slice_scatter.default(slice_scatter_3361, copy_1487, 1, 13, 14);  slice_scatter_3361 = copy_1487 = None
        slice_13634 = torch.ops.aten.slice.Tensor(slice_scatter_3364, 1, 13, 14)
        clone_456 = torch.ops.aten.clone.default(slice_13634, memory_format = torch.contiguous_format)
        copy_1489 = torch.ops.aten.copy.default(slice_13634, full_default);  slice_13634 = None
        slice_scatter_3397 = torch.ops.aten.slice_scatter.default(slice_scatter_3364, copy_1489, 1, 13, 14);  slice_scatter_3364 = copy_1489 = None
        slice_13645 = torch.ops.aten.slice.Tensor(slice_scatter_3367, 1, 13, 14)
        clone_457 = torch.ops.aten.clone.default(slice_13645, memory_format = torch.contiguous_format)
        copy_1491 = torch.ops.aten.copy.default(slice_13645, full_default);  slice_13645 = None
        slice_scatter_3400 = torch.ops.aten.slice_scatter.default(slice_scatter_3367, copy_1491, 1, 13, 14);  slice_scatter_3367 = copy_1491 = None
        slice_13656 = torch.ops.aten.slice.Tensor(slice_scatter_3370, 1, 13, 14)
        clone_458 = torch.ops.aten.clone.default(slice_13656, memory_format = torch.contiguous_format)
        copy_1493 = torch.ops.aten.copy.default(slice_13656, full_default);  slice_13656 = None
        slice_scatter_3403 = torch.ops.aten.slice_scatter.default(slice_scatter_3370, copy_1493, 1, 13, 14);  slice_scatter_3370 = copy_1493 = None
        add_110 = torch.ops.aten.add.Tensor(add_109, clamp_min_65)
        clamp_min_67 = torch.ops.aten.clamp_min.default(add_110, 1e-06)
        div_27 = torch.ops.aten.div.Tensor(add_109, clamp_min_67)
        sub_55 = torch.ops.aten.sub.Tensor(1.0, div_27)
        mul_195 = torch.ops.aten.mul.Tensor(sub_55, add_109)
        ge_250 = torch.ops.aten.ge.Scalar(mul_195, 1e-06);  mul_195 = None
        where_250 = torch.ops.aten.where.self(ge_250, add_1563, full_default_9);  ge_250 = add_1563 = None
        mul_2046 = torch.ops.aten.mul.Tensor(where_250, sub_55);  sub_55 = None
        mul_2047 = torch.ops.aten.mul.Tensor(where_250, add_109);  where_250 = add_109 = None
        neg_150 = torch.ops.aten.neg.default(mul_2047);  mul_2047 = None
        add_1564 = torch.ops.aten.add.Tensor(clone_458, neg_150);  clone_458 = neg_150 = None
        mul_2048 = torch.ops.aten.mul.Tensor(clone_454, exp_27);  clone_454 = exp_27 = None
        add_1565 = torch.ops.aten.add.Tensor(add_1559, mul_2048);  add_1559 = mul_2048 = None
        where_251 = torch.ops.aten.where.self(logical_and_50, add_1565, full_default_9);  logical_and_50 = add_1565 = None
        mul_2049 = torch.ops.aten.mul.Tensor(where_251, 0.02)
        slice_1736 = torch.ops.aten.slice.Tensor(primals_4, 1, 13, 14)
        mul_192 = torch.ops.aten.mul.Tensor(add_104, slice_1736);  add_104 = None
        mul_2050 = torch.ops.aten.mul.Tensor(mul_2049, mul_192);  mul_192 = None
        sub_52 = torch.ops.aten.sub.Tensor(div_26, 1.0)
        mul_2051 = torch.ops.aten.mul.Tensor(mul_2049, sub_52);  mul_2049 = None
        mul_2052 = torch.ops.aten.mul.Tensor(mul_2051, slice_1736);  mul_2051 = slice_1736 = None
        add_1566 = torch.ops.aten.add.Tensor(add_1560, mul_2052);  add_1560 = mul_2052 = None
        div_429 = torch.ops.aten.div.Tensor(div_27, clamp_min_67);  div_27 = None
        neg_151 = torch.ops.aten.neg.default(add_1564)
        mul_2053 = torch.ops.aten.mul.Tensor(neg_151, div_429);  neg_151 = div_429 = None
        div_430 = torch.ops.aten.div.Tensor(add_1564, clamp_min_67);  add_1564 = clamp_min_67 = None
        add_1567 = torch.ops.aten.add.Tensor(mul_2046, div_430);  mul_2046 = div_430 = None
        ge_252 = torch.ops.aten.ge.Scalar(add_110, 1e-06);  add_110 = None
        where_252 = torch.ops.aten.where.self(ge_252, mul_2053, full_default_9);  ge_252 = mul_2053 = None
        add_1568 = torch.ops.aten.add.Tensor(add_1567, where_252);  add_1567 = None
        add_1569 = torch.ops.aten.add.Tensor(clone_455, where_252);  clone_455 = where_252 = None
        mul_2054 = torch.ops.aten.mul.Tensor(add_1568, 0.25)
        add_1570 = torch.ops.aten.add.Tensor(clone_456, mul_2054);  clone_456 = mul_2054 = None
        sub_306 = torch.ops.aten.sub.Tensor(1, sigmoid_13)
        mul_2055 = torch.ops.aten.mul.Tensor(sigmoid_13, sub_306);  sigmoid_13 = sub_306 = None
        mul_2056 = torch.ops.aten.mul.Tensor(add_1570, mul_2055);  add_1570 = mul_2055 = None
        mul_2057 = torch.ops.aten.mul.Tensor(mul_2056, 2.0)
        add_1571 = torch.ops.aten.add.Tensor(add_1561, mul_2057);  add_1561 = mul_2057 = None
        mul_2058 = torch.ops.aten.mul.Tensor(mul_2056, 4.0);  mul_2056 = None
        add_1572 = torch.ops.aten.add.Tensor(add_1562, mul_2058);  add_1562 = mul_2058 = None
        where_253 = torch.ops.aten.where.self(ge_253, add_1571, full_default_9);  ge_253 = add_1571 = None
        mul_2059 = torch.ops.aten.mul.Tensor(where_253, 0.05)
        mul_2060 = torch.ops.aten.mul.Tensor(mul_2059, sub_52);  mul_2059 = sub_52 = None
        add_1573 = torch.ops.aten.add.Tensor(mul_2050, mul_2060);  mul_2050 = None
        add_1574 = torch.ops.aten.add.Tensor(add_1573, mul_2060);  add_1573 = mul_2060 = None
        mul_2062 = torch.ops.aten.mul.Tensor(where_253, 0.95);  where_253 = None
        add_1575 = torch.ops.aten.add.Tensor(clone_457, add_1574);  clone_457 = add_1574 = None
        mul_2063 = torch.ops.aten.mul.Tensor(add_1572, 0.05)
        add_1576 = torch.ops.aten.add.Tensor(add_1575, mul_2063);  add_1575 = mul_2063 = None
        mul_2064 = torch.ops.aten.mul.Tensor(add_1572, 0.95);  add_1572 = None
        convert_element_type_50 = torch.ops.prims.convert_element_type.default(add_1566, torch.bfloat16)
        mul_2065 = torch.ops.aten.mul.Tensor(convert_element_type_50, 0.05);  convert_element_type_50 = None
        mul_2066 = torch.ops.aten.mul.Tensor(add_1566, 0.95);  add_1566 = None
        div_432 = torch.ops.aten.div.Tensor(div_26, clamp_min_65);  div_26 = None
        neg_152 = torch.ops.aten.neg.default(add_1576)
        mul_2067 = torch.ops.aten.mul.Tensor(neg_152, div_432);  neg_152 = div_432 = None
        div_433 = torch.ops.aten.div.Tensor(add_1576, clamp_min_65);  add_1576 = clamp_min_65 = None
        add_1577 = torch.ops.aten.add.Tensor(add_1569, mul_2067);  add_1569 = mul_2067 = None
        slice_scatter_3406 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2065, 1, 13, 14);  mul_2065 = None
        add_1578 = torch.ops.aten.add.Tensor(add_1557, slice_scatter_3406);  add_1557 = slice_scatter_3406 = None
        slice_scatter_3409 = torch.ops.aten.slice_scatter.default(full_default_17, div_433, 1, 13, 14);  div_433 = None
        add_1579 = torch.ops.aten.add.Tensor(add_1558, slice_scatter_3409);  add_1558 = slice_scatter_3409 = None
        ge_254 = torch.ops.aten.ge.Scalar(exp_25, 1e-06)
        where_254 = torch.ops.aten.where.self(ge_254, add_1577, full_default_9);  ge_254 = add_1577 = None
        mul_2068 = torch.ops.aten.mul.Tensor(where_254, exp_25);  where_254 = None
        add_1580 = torch.ops.aten.add.Tensor(where_251, mul_2068);  where_251 = mul_2068 = None
        slice_13667 = torch.ops.aten.slice.Tensor(slice_scatter_3379, 1, 12, 13)
        clone_459 = torch.ops.aten.clone.default(slice_13667, memory_format = torch.contiguous_format)
        copy_1495 = torch.ops.aten.copy.default(slice_13667, full_default);  slice_13667 = None
        slice_scatter_3412 = torch.ops.aten.slice_scatter.default(slice_scatter_3379, copy_1495, 1, 12, 13);  slice_scatter_3379 = copy_1495 = None
        add_1581 = torch.ops.aten.add.Tensor(mul_2066, clone_459);  mul_2066 = clone_459 = None
        slice_13678 = torch.ops.aten.slice.Tensor(slice_scatter_3382, 1, 12, 13)
        clone_460 = torch.ops.aten.clone.default(slice_13678, memory_format = torch.contiguous_format)
        copy_1497 = torch.ops.aten.copy.default(slice_13678, full_default);  slice_13678 = None
        slice_scatter_3415 = torch.ops.aten.slice_scatter.default(slice_scatter_3382, copy_1497, 1, 12, 13);  slice_scatter_3382 = copy_1497 = None
        add_1582 = torch.ops.aten.add.Tensor(mul_2062, clone_460);  mul_2062 = clone_460 = None
        slice_13689 = torch.ops.aten.slice.Tensor(slice_scatter_3385, 1, 12, 13)
        clone_461 = torch.ops.aten.clone.default(slice_13689, memory_format = torch.contiguous_format)
        copy_1499 = torch.ops.aten.copy.default(slice_13689, full_default);  slice_13689 = None
        slice_scatter_3418 = torch.ops.aten.slice_scatter.default(slice_scatter_3385, copy_1499, 1, 12, 13);  slice_scatter_3385 = copy_1499 = None
        add_1583 = torch.ops.aten.add.Tensor(mul_2064, clone_461);  mul_2064 = clone_461 = None
        slice_13700 = torch.ops.aten.slice.Tensor(slice_scatter_3388, 1, 12, 13)
        clone_462 = torch.ops.aten.clone.default(slice_13700, memory_format = torch.contiguous_format)
        copy_1501 = torch.ops.aten.copy.default(slice_13700, full_default);  slice_13700 = None
        slice_scatter_3421 = torch.ops.aten.slice_scatter.default(slice_scatter_3388, copy_1501, 1, 12, 13);  slice_scatter_3388 = copy_1501 = None
        add_1584 = torch.ops.aten.add.Tensor(add_1568, clone_462);  add_1568 = clone_462 = None
        slice_13711 = torch.ops.aten.slice.Tensor(slice_scatter_3391, 1, 12, 13)
        clone_463 = torch.ops.aten.clone.default(slice_13711, memory_format = torch.contiguous_format)
        copy_1503 = torch.ops.aten.copy.default(slice_13711, full_default);  slice_13711 = None
        slice_scatter_3424 = torch.ops.aten.slice_scatter.default(slice_scatter_3391, copy_1503, 1, 12, 13);  slice_scatter_3391 = copy_1503 = None
        slice_13722 = torch.ops.aten.slice.Tensor(slice_scatter_3394, 1, 12, 13)
        clone_464 = torch.ops.aten.clone.default(slice_13722, memory_format = torch.contiguous_format)
        copy_1505 = torch.ops.aten.copy.default(slice_13722, full_default);  slice_13722 = None
        slice_scatter_3427 = torch.ops.aten.slice_scatter.default(slice_scatter_3394, copy_1505, 1, 12, 13);  slice_scatter_3394 = copy_1505 = None
        slice_13733 = torch.ops.aten.slice.Tensor(slice_scatter_3397, 1, 12, 13)
        clone_465 = torch.ops.aten.clone.default(slice_13733, memory_format = torch.contiguous_format)
        copy_1507 = torch.ops.aten.copy.default(slice_13733, full_default);  slice_13733 = None
        slice_scatter_3430 = torch.ops.aten.slice_scatter.default(slice_scatter_3397, copy_1507, 1, 12, 13);  slice_scatter_3397 = copy_1507 = None
        slice_13744 = torch.ops.aten.slice.Tensor(slice_scatter_3400, 1, 12, 13)
        clone_466 = torch.ops.aten.clone.default(slice_13744, memory_format = torch.contiguous_format)
        copy_1509 = torch.ops.aten.copy.default(slice_13744, full_default);  slice_13744 = None
        slice_scatter_3433 = torch.ops.aten.slice_scatter.default(slice_scatter_3400, copy_1509, 1, 12, 13);  slice_scatter_3400 = copy_1509 = None
        slice_13755 = torch.ops.aten.slice.Tensor(slice_scatter_3403, 1, 12, 13)
        clone_467 = torch.ops.aten.clone.default(slice_13755, memory_format = torch.contiguous_format)
        copy_1511 = torch.ops.aten.copy.default(slice_13755, full_default);  slice_13755 = None
        slice_scatter_3436 = torch.ops.aten.slice_scatter.default(slice_scatter_3403, copy_1511, 1, 12, 13);  slice_scatter_3403 = copy_1511 = None
        add_102 = torch.ops.aten.add.Tensor(add_101, clamp_min_60)
        clamp_min_62 = torch.ops.aten.clamp_min.default(add_102, 1e-06)
        div_25 = torch.ops.aten.div.Tensor(add_101, clamp_min_62)
        sub_51 = torch.ops.aten.sub.Tensor(1.0, div_25)
        mul_181 = torch.ops.aten.mul.Tensor(sub_51, add_101)
        ge_255 = torch.ops.aten.ge.Scalar(mul_181, 1e-06);  mul_181 = None
        where_255 = torch.ops.aten.where.self(ge_255, add_1584, full_default_9);  ge_255 = add_1584 = None
        mul_2069 = torch.ops.aten.mul.Tensor(where_255, sub_51);  sub_51 = None
        mul_2070 = torch.ops.aten.mul.Tensor(where_255, add_101);  where_255 = add_101 = None
        neg_153 = torch.ops.aten.neg.default(mul_2070);  mul_2070 = None
        add_1585 = torch.ops.aten.add.Tensor(clone_467, neg_153);  clone_467 = neg_153 = None
        mul_2071 = torch.ops.aten.mul.Tensor(clone_463, exp_25);  clone_463 = exp_25 = None
        add_1586 = torch.ops.aten.add.Tensor(add_1580, mul_2071);  add_1580 = mul_2071 = None
        where_256 = torch.ops.aten.where.self(logical_and_51, add_1586, full_default_9);  logical_and_51 = add_1586 = None
        mul_2072 = torch.ops.aten.mul.Tensor(where_256, 0.02)
        slice_1601 = torch.ops.aten.slice.Tensor(primals_4, 1, 12, 13)
        mul_178 = torch.ops.aten.mul.Tensor(add_96, slice_1601);  add_96 = None
        mul_2073 = torch.ops.aten.mul.Tensor(mul_2072, mul_178);  mul_178 = None
        sub_48 = torch.ops.aten.sub.Tensor(div_24, 1.0)
        mul_2074 = torch.ops.aten.mul.Tensor(mul_2072, sub_48);  mul_2072 = None
        mul_2075 = torch.ops.aten.mul.Tensor(mul_2074, slice_1601);  mul_2074 = slice_1601 = None
        add_1587 = torch.ops.aten.add.Tensor(add_1581, mul_2075);  add_1581 = mul_2075 = None
        div_435 = torch.ops.aten.div.Tensor(div_25, clamp_min_62);  div_25 = None
        neg_154 = torch.ops.aten.neg.default(add_1585)
        mul_2076 = torch.ops.aten.mul.Tensor(neg_154, div_435);  neg_154 = div_435 = None
        div_436 = torch.ops.aten.div.Tensor(add_1585, clamp_min_62);  add_1585 = clamp_min_62 = None
        add_1588 = torch.ops.aten.add.Tensor(mul_2069, div_436);  mul_2069 = div_436 = None
        ge_257 = torch.ops.aten.ge.Scalar(add_102, 1e-06);  add_102 = None
        where_257 = torch.ops.aten.where.self(ge_257, mul_2076, full_default_9);  ge_257 = mul_2076 = None
        add_1589 = torch.ops.aten.add.Tensor(add_1588, where_257);  add_1588 = None
        add_1590 = torch.ops.aten.add.Tensor(clone_464, where_257);  clone_464 = where_257 = None
        mul_2077 = torch.ops.aten.mul.Tensor(add_1589, 0.25)
        add_1591 = torch.ops.aten.add.Tensor(clone_465, mul_2077);  clone_465 = mul_2077 = None
        sub_307 = torch.ops.aten.sub.Tensor(1, sigmoid_12)
        mul_2078 = torch.ops.aten.mul.Tensor(sigmoid_12, sub_307);  sigmoid_12 = sub_307 = None
        mul_2079 = torch.ops.aten.mul.Tensor(add_1591, mul_2078);  add_1591 = mul_2078 = None
        mul_2080 = torch.ops.aten.mul.Tensor(mul_2079, 2.0)
        add_1592 = torch.ops.aten.add.Tensor(add_1582, mul_2080);  add_1582 = mul_2080 = None
        mul_2081 = torch.ops.aten.mul.Tensor(mul_2079, 4.0);  mul_2079 = None
        add_1593 = torch.ops.aten.add.Tensor(add_1583, mul_2081);  add_1583 = mul_2081 = None
        where_258 = torch.ops.aten.where.self(ge_258, add_1592, full_default_9);  ge_258 = add_1592 = None
        mul_2082 = torch.ops.aten.mul.Tensor(where_258, 0.05)
        mul_2083 = torch.ops.aten.mul.Tensor(mul_2082, sub_48);  mul_2082 = sub_48 = None
        add_1594 = torch.ops.aten.add.Tensor(mul_2073, mul_2083);  mul_2073 = None
        add_1595 = torch.ops.aten.add.Tensor(add_1594, mul_2083);  add_1594 = mul_2083 = None
        mul_2085 = torch.ops.aten.mul.Tensor(where_258, 0.95);  where_258 = None
        add_1596 = torch.ops.aten.add.Tensor(clone_466, add_1595);  clone_466 = add_1595 = None
        mul_2086 = torch.ops.aten.mul.Tensor(add_1593, 0.05)
        add_1597 = torch.ops.aten.add.Tensor(add_1596, mul_2086);  add_1596 = mul_2086 = None
        mul_2087 = torch.ops.aten.mul.Tensor(add_1593, 0.95);  add_1593 = None
        convert_element_type_51 = torch.ops.prims.convert_element_type.default(add_1587, torch.bfloat16)
        mul_2088 = torch.ops.aten.mul.Tensor(convert_element_type_51, 0.05);  convert_element_type_51 = None
        mul_2089 = torch.ops.aten.mul.Tensor(add_1587, 0.95);  add_1587 = None
        div_438 = torch.ops.aten.div.Tensor(div_24, clamp_min_60);  div_24 = None
        neg_155 = torch.ops.aten.neg.default(add_1597)
        mul_2090 = torch.ops.aten.mul.Tensor(neg_155, div_438);  neg_155 = div_438 = None
        div_439 = torch.ops.aten.div.Tensor(add_1597, clamp_min_60);  add_1597 = clamp_min_60 = None
        add_1598 = torch.ops.aten.add.Tensor(add_1590, mul_2090);  add_1590 = mul_2090 = None
        slice_scatter_3439 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2088, 1, 12, 13);  mul_2088 = None
        add_1599 = torch.ops.aten.add.Tensor(add_1578, slice_scatter_3439);  add_1578 = slice_scatter_3439 = None
        slice_scatter_3442 = torch.ops.aten.slice_scatter.default(full_default_17, div_439, 1, 12, 13);  div_439 = None
        add_1600 = torch.ops.aten.add.Tensor(add_1579, slice_scatter_3442);  add_1579 = slice_scatter_3442 = None
        ge_259 = torch.ops.aten.ge.Scalar(exp_23, 1e-06)
        where_259 = torch.ops.aten.where.self(ge_259, add_1598, full_default_9);  ge_259 = add_1598 = None
        mul_2091 = torch.ops.aten.mul.Tensor(where_259, exp_23);  where_259 = None
        add_1601 = torch.ops.aten.add.Tensor(where_256, mul_2091);  where_256 = mul_2091 = None
        slice_13766 = torch.ops.aten.slice.Tensor(slice_scatter_3412, 1, 11, 12)
        clone_468 = torch.ops.aten.clone.default(slice_13766, memory_format = torch.contiguous_format)
        copy_1513 = torch.ops.aten.copy.default(slice_13766, full_default);  slice_13766 = None
        slice_scatter_3445 = torch.ops.aten.slice_scatter.default(slice_scatter_3412, copy_1513, 1, 11, 12);  slice_scatter_3412 = copy_1513 = None
        add_1602 = torch.ops.aten.add.Tensor(mul_2089, clone_468);  mul_2089 = clone_468 = None
        slice_13777 = torch.ops.aten.slice.Tensor(slice_scatter_3415, 1, 11, 12)
        clone_469 = torch.ops.aten.clone.default(slice_13777, memory_format = torch.contiguous_format)
        copy_1515 = torch.ops.aten.copy.default(slice_13777, full_default);  slice_13777 = None
        slice_scatter_3448 = torch.ops.aten.slice_scatter.default(slice_scatter_3415, copy_1515, 1, 11, 12);  slice_scatter_3415 = copy_1515 = None
        add_1603 = torch.ops.aten.add.Tensor(mul_2085, clone_469);  mul_2085 = clone_469 = None
        slice_13788 = torch.ops.aten.slice.Tensor(slice_scatter_3418, 1, 11, 12)
        clone_470 = torch.ops.aten.clone.default(slice_13788, memory_format = torch.contiguous_format)
        copy_1517 = torch.ops.aten.copy.default(slice_13788, full_default);  slice_13788 = None
        slice_scatter_3451 = torch.ops.aten.slice_scatter.default(slice_scatter_3418, copy_1517, 1, 11, 12);  slice_scatter_3418 = copy_1517 = None
        add_1604 = torch.ops.aten.add.Tensor(mul_2087, clone_470);  mul_2087 = clone_470 = None
        slice_13799 = torch.ops.aten.slice.Tensor(slice_scatter_3421, 1, 11, 12)
        clone_471 = torch.ops.aten.clone.default(slice_13799, memory_format = torch.contiguous_format)
        copy_1519 = torch.ops.aten.copy.default(slice_13799, full_default);  slice_13799 = None
        slice_scatter_3454 = torch.ops.aten.slice_scatter.default(slice_scatter_3421, copy_1519, 1, 11, 12);  slice_scatter_3421 = copy_1519 = None
        add_1605 = torch.ops.aten.add.Tensor(add_1589, clone_471);  add_1589 = clone_471 = None
        slice_13810 = torch.ops.aten.slice.Tensor(slice_scatter_3424, 1, 11, 12)
        clone_472 = torch.ops.aten.clone.default(slice_13810, memory_format = torch.contiguous_format)
        copy_1521 = torch.ops.aten.copy.default(slice_13810, full_default);  slice_13810 = None
        slice_scatter_3457 = torch.ops.aten.slice_scatter.default(slice_scatter_3424, copy_1521, 1, 11, 12);  slice_scatter_3424 = copy_1521 = None
        slice_13821 = torch.ops.aten.slice.Tensor(slice_scatter_3427, 1, 11, 12)
        clone_473 = torch.ops.aten.clone.default(slice_13821, memory_format = torch.contiguous_format)
        copy_1523 = torch.ops.aten.copy.default(slice_13821, full_default);  slice_13821 = None
        slice_scatter_3460 = torch.ops.aten.slice_scatter.default(slice_scatter_3427, copy_1523, 1, 11, 12);  slice_scatter_3427 = copy_1523 = None
        slice_13832 = torch.ops.aten.slice.Tensor(slice_scatter_3430, 1, 11, 12)
        clone_474 = torch.ops.aten.clone.default(slice_13832, memory_format = torch.contiguous_format)
        copy_1525 = torch.ops.aten.copy.default(slice_13832, full_default);  slice_13832 = None
        slice_scatter_3463 = torch.ops.aten.slice_scatter.default(slice_scatter_3430, copy_1525, 1, 11, 12);  slice_scatter_3430 = copy_1525 = None
        slice_13843 = torch.ops.aten.slice.Tensor(slice_scatter_3433, 1, 11, 12)
        clone_475 = torch.ops.aten.clone.default(slice_13843, memory_format = torch.contiguous_format)
        copy_1527 = torch.ops.aten.copy.default(slice_13843, full_default);  slice_13843 = None
        slice_scatter_3466 = torch.ops.aten.slice_scatter.default(slice_scatter_3433, copy_1527, 1, 11, 12);  slice_scatter_3433 = copy_1527 = None
        slice_13854 = torch.ops.aten.slice.Tensor(slice_scatter_3436, 1, 11, 12)
        clone_476 = torch.ops.aten.clone.default(slice_13854, memory_format = torch.contiguous_format)
        copy_1529 = torch.ops.aten.copy.default(slice_13854, full_default);  slice_13854 = None
        slice_scatter_3469 = torch.ops.aten.slice_scatter.default(slice_scatter_3436, copy_1529, 1, 11, 12);  slice_scatter_3436 = copy_1529 = None
        add_94 = torch.ops.aten.add.Tensor(add_93, clamp_min_55)
        clamp_min_57 = torch.ops.aten.clamp_min.default(add_94, 1e-06)
        div_23 = torch.ops.aten.div.Tensor(add_93, clamp_min_57)
        sub_47 = torch.ops.aten.sub.Tensor(1.0, div_23)
        mul_167 = torch.ops.aten.mul.Tensor(sub_47, add_93)
        ge_260 = torch.ops.aten.ge.Scalar(mul_167, 1e-06);  mul_167 = None
        where_260 = torch.ops.aten.where.self(ge_260, add_1605, full_default_9);  ge_260 = add_1605 = None
        mul_2092 = torch.ops.aten.mul.Tensor(where_260, sub_47);  sub_47 = None
        mul_2093 = torch.ops.aten.mul.Tensor(where_260, add_93);  where_260 = add_93 = None
        neg_156 = torch.ops.aten.neg.default(mul_2093);  mul_2093 = None
        add_1606 = torch.ops.aten.add.Tensor(clone_476, neg_156);  clone_476 = neg_156 = None
        mul_2094 = torch.ops.aten.mul.Tensor(clone_472, exp_23);  clone_472 = exp_23 = None
        add_1607 = torch.ops.aten.add.Tensor(add_1601, mul_2094);  add_1601 = mul_2094 = None
        where_261 = torch.ops.aten.where.self(logical_and_52, add_1607, full_default_9);  logical_and_52 = add_1607 = None
        mul_2095 = torch.ops.aten.mul.Tensor(where_261, 0.02)
        slice_1466 = torch.ops.aten.slice.Tensor(primals_4, 1, 11, 12)
        mul_164 = torch.ops.aten.mul.Tensor(add_88, slice_1466);  add_88 = None
        mul_2096 = torch.ops.aten.mul.Tensor(mul_2095, mul_164);  mul_164 = None
        sub_44 = torch.ops.aten.sub.Tensor(div_22, 1.0)
        mul_2097 = torch.ops.aten.mul.Tensor(mul_2095, sub_44);  mul_2095 = None
        mul_2098 = torch.ops.aten.mul.Tensor(mul_2097, slice_1466);  mul_2097 = slice_1466 = None
        add_1608 = torch.ops.aten.add.Tensor(add_1602, mul_2098);  add_1602 = mul_2098 = None
        div_441 = torch.ops.aten.div.Tensor(div_23, clamp_min_57);  div_23 = None
        neg_157 = torch.ops.aten.neg.default(add_1606)
        mul_2099 = torch.ops.aten.mul.Tensor(neg_157, div_441);  neg_157 = div_441 = None
        div_442 = torch.ops.aten.div.Tensor(add_1606, clamp_min_57);  add_1606 = clamp_min_57 = None
        add_1609 = torch.ops.aten.add.Tensor(mul_2092, div_442);  mul_2092 = div_442 = None
        ge_262 = torch.ops.aten.ge.Scalar(add_94, 1e-06);  add_94 = None
        where_262 = torch.ops.aten.where.self(ge_262, mul_2099, full_default_9);  ge_262 = mul_2099 = None
        add_1610 = torch.ops.aten.add.Tensor(add_1609, where_262);  add_1609 = None
        add_1611 = torch.ops.aten.add.Tensor(clone_473, where_262);  clone_473 = where_262 = None
        mul_2100 = torch.ops.aten.mul.Tensor(add_1610, 0.25)
        add_1612 = torch.ops.aten.add.Tensor(clone_474, mul_2100);  clone_474 = mul_2100 = None
        sub_308 = torch.ops.aten.sub.Tensor(1, sigmoid_11)
        mul_2101 = torch.ops.aten.mul.Tensor(sigmoid_11, sub_308);  sigmoid_11 = sub_308 = None
        mul_2102 = torch.ops.aten.mul.Tensor(add_1612, mul_2101);  add_1612 = mul_2101 = None
        mul_2103 = torch.ops.aten.mul.Tensor(mul_2102, 2.0)
        add_1613 = torch.ops.aten.add.Tensor(add_1603, mul_2103);  add_1603 = mul_2103 = None
        mul_2104 = torch.ops.aten.mul.Tensor(mul_2102, 4.0);  mul_2102 = None
        add_1614 = torch.ops.aten.add.Tensor(add_1604, mul_2104);  add_1604 = mul_2104 = None
        where_263 = torch.ops.aten.where.self(ge_263, add_1613, full_default_9);  ge_263 = add_1613 = None
        mul_2105 = torch.ops.aten.mul.Tensor(where_263, 0.05)
        mul_2106 = torch.ops.aten.mul.Tensor(mul_2105, sub_44);  mul_2105 = sub_44 = None
        add_1615 = torch.ops.aten.add.Tensor(mul_2096, mul_2106);  mul_2096 = None
        add_1616 = torch.ops.aten.add.Tensor(add_1615, mul_2106);  add_1615 = mul_2106 = None
        mul_2108 = torch.ops.aten.mul.Tensor(where_263, 0.95);  where_263 = None
        add_1617 = torch.ops.aten.add.Tensor(clone_475, add_1616);  clone_475 = add_1616 = None
        mul_2109 = torch.ops.aten.mul.Tensor(add_1614, 0.05)
        add_1618 = torch.ops.aten.add.Tensor(add_1617, mul_2109);  add_1617 = mul_2109 = None
        mul_2110 = torch.ops.aten.mul.Tensor(add_1614, 0.95);  add_1614 = None
        convert_element_type_52 = torch.ops.prims.convert_element_type.default(add_1608, torch.bfloat16)
        mul_2111 = torch.ops.aten.mul.Tensor(convert_element_type_52, 0.05);  convert_element_type_52 = None
        mul_2112 = torch.ops.aten.mul.Tensor(add_1608, 0.95);  add_1608 = None
        div_444 = torch.ops.aten.div.Tensor(div_22, clamp_min_55);  div_22 = None
        neg_158 = torch.ops.aten.neg.default(add_1618)
        mul_2113 = torch.ops.aten.mul.Tensor(neg_158, div_444);  neg_158 = div_444 = None
        div_445 = torch.ops.aten.div.Tensor(add_1618, clamp_min_55);  add_1618 = clamp_min_55 = None
        add_1619 = torch.ops.aten.add.Tensor(add_1611, mul_2113);  add_1611 = mul_2113 = None
        slice_scatter_3472 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2111, 1, 11, 12);  mul_2111 = None
        add_1620 = torch.ops.aten.add.Tensor(add_1599, slice_scatter_3472);  add_1599 = slice_scatter_3472 = None
        slice_scatter_3475 = torch.ops.aten.slice_scatter.default(full_default_17, div_445, 1, 11, 12);  div_445 = None
        add_1621 = torch.ops.aten.add.Tensor(add_1600, slice_scatter_3475);  add_1600 = slice_scatter_3475 = None
        ge_264 = torch.ops.aten.ge.Scalar(exp_21, 1e-06)
        where_264 = torch.ops.aten.where.self(ge_264, add_1619, full_default_9);  ge_264 = add_1619 = None
        mul_2114 = torch.ops.aten.mul.Tensor(where_264, exp_21);  where_264 = None
        add_1622 = torch.ops.aten.add.Tensor(where_261, mul_2114);  where_261 = mul_2114 = None
        slice_13865 = torch.ops.aten.slice.Tensor(slice_scatter_3445, 1, 10, 11)
        clone_477 = torch.ops.aten.clone.default(slice_13865, memory_format = torch.contiguous_format)
        copy_1531 = torch.ops.aten.copy.default(slice_13865, full_default);  slice_13865 = None
        slice_scatter_3478 = torch.ops.aten.slice_scatter.default(slice_scatter_3445, copy_1531, 1, 10, 11);  slice_scatter_3445 = copy_1531 = None
        add_1623 = torch.ops.aten.add.Tensor(mul_2112, clone_477);  mul_2112 = clone_477 = None
        slice_13876 = torch.ops.aten.slice.Tensor(slice_scatter_3448, 1, 10, 11)
        clone_478 = torch.ops.aten.clone.default(slice_13876, memory_format = torch.contiguous_format)
        copy_1533 = torch.ops.aten.copy.default(slice_13876, full_default);  slice_13876 = None
        slice_scatter_3481 = torch.ops.aten.slice_scatter.default(slice_scatter_3448, copy_1533, 1, 10, 11);  slice_scatter_3448 = copy_1533 = None
        add_1624 = torch.ops.aten.add.Tensor(mul_2108, clone_478);  mul_2108 = clone_478 = None
        slice_13887 = torch.ops.aten.slice.Tensor(slice_scatter_3451, 1, 10, 11)
        clone_479 = torch.ops.aten.clone.default(slice_13887, memory_format = torch.contiguous_format)
        copy_1535 = torch.ops.aten.copy.default(slice_13887, full_default);  slice_13887 = None
        slice_scatter_3484 = torch.ops.aten.slice_scatter.default(slice_scatter_3451, copy_1535, 1, 10, 11);  slice_scatter_3451 = copy_1535 = None
        add_1625 = torch.ops.aten.add.Tensor(mul_2110, clone_479);  mul_2110 = clone_479 = None
        slice_13898 = torch.ops.aten.slice.Tensor(slice_scatter_3454, 1, 10, 11)
        clone_480 = torch.ops.aten.clone.default(slice_13898, memory_format = torch.contiguous_format)
        copy_1537 = torch.ops.aten.copy.default(slice_13898, full_default);  slice_13898 = None
        slice_scatter_3487 = torch.ops.aten.slice_scatter.default(slice_scatter_3454, copy_1537, 1, 10, 11);  slice_scatter_3454 = copy_1537 = None
        add_1626 = torch.ops.aten.add.Tensor(add_1610, clone_480);  add_1610 = clone_480 = None
        slice_13909 = torch.ops.aten.slice.Tensor(slice_scatter_3457, 1, 10, 11)
        clone_481 = torch.ops.aten.clone.default(slice_13909, memory_format = torch.contiguous_format)
        copy_1539 = torch.ops.aten.copy.default(slice_13909, full_default);  slice_13909 = None
        slice_scatter_3490 = torch.ops.aten.slice_scatter.default(slice_scatter_3457, copy_1539, 1, 10, 11);  slice_scatter_3457 = copy_1539 = None
        slice_13920 = torch.ops.aten.slice.Tensor(slice_scatter_3460, 1, 10, 11)
        clone_482 = torch.ops.aten.clone.default(slice_13920, memory_format = torch.contiguous_format)
        copy_1541 = torch.ops.aten.copy.default(slice_13920, full_default);  slice_13920 = None
        slice_scatter_3493 = torch.ops.aten.slice_scatter.default(slice_scatter_3460, copy_1541, 1, 10, 11);  slice_scatter_3460 = copy_1541 = None
        slice_13931 = torch.ops.aten.slice.Tensor(slice_scatter_3463, 1, 10, 11)
        clone_483 = torch.ops.aten.clone.default(slice_13931, memory_format = torch.contiguous_format)
        copy_1543 = torch.ops.aten.copy.default(slice_13931, full_default);  slice_13931 = None
        slice_scatter_3496 = torch.ops.aten.slice_scatter.default(slice_scatter_3463, copy_1543, 1, 10, 11);  slice_scatter_3463 = copy_1543 = None
        slice_13942 = torch.ops.aten.slice.Tensor(slice_scatter_3466, 1, 10, 11)
        clone_484 = torch.ops.aten.clone.default(slice_13942, memory_format = torch.contiguous_format)
        copy_1545 = torch.ops.aten.copy.default(slice_13942, full_default);  slice_13942 = None
        slice_scatter_3499 = torch.ops.aten.slice_scatter.default(slice_scatter_3466, copy_1545, 1, 10, 11);  slice_scatter_3466 = copy_1545 = None
        slice_13953 = torch.ops.aten.slice.Tensor(slice_scatter_3469, 1, 10, 11)
        clone_485 = torch.ops.aten.clone.default(slice_13953, memory_format = torch.contiguous_format)
        copy_1547 = torch.ops.aten.copy.default(slice_13953, full_default);  slice_13953 = None
        slice_scatter_3502 = torch.ops.aten.slice_scatter.default(slice_scatter_3469, copy_1547, 1, 10, 11);  slice_scatter_3469 = copy_1547 = None
        add_86 = torch.ops.aten.add.Tensor(add_85, clamp_min_50)
        clamp_min_52 = torch.ops.aten.clamp_min.default(add_86, 1e-06)
        div_21 = torch.ops.aten.div.Tensor(add_85, clamp_min_52)
        sub_43 = torch.ops.aten.sub.Tensor(1.0, div_21)
        mul_153 = torch.ops.aten.mul.Tensor(sub_43, add_85)
        ge_265 = torch.ops.aten.ge.Scalar(mul_153, 1e-06);  mul_153 = None
        where_265 = torch.ops.aten.where.self(ge_265, add_1626, full_default_9);  ge_265 = add_1626 = None
        mul_2115 = torch.ops.aten.mul.Tensor(where_265, sub_43);  sub_43 = None
        mul_2116 = torch.ops.aten.mul.Tensor(where_265, add_85);  where_265 = add_85 = None
        neg_159 = torch.ops.aten.neg.default(mul_2116);  mul_2116 = None
        add_1627 = torch.ops.aten.add.Tensor(clone_485, neg_159);  clone_485 = neg_159 = None
        mul_2117 = torch.ops.aten.mul.Tensor(clone_481, exp_21);  clone_481 = exp_21 = None
        add_1628 = torch.ops.aten.add.Tensor(add_1622, mul_2117);  add_1622 = mul_2117 = None
        where_266 = torch.ops.aten.where.self(logical_and_53, add_1628, full_default_9);  logical_and_53 = add_1628 = None
        mul_2118 = torch.ops.aten.mul.Tensor(where_266, 0.02)
        slice_1331 = torch.ops.aten.slice.Tensor(primals_4, 1, 10, 11)
        mul_150 = torch.ops.aten.mul.Tensor(add_80, slice_1331);  add_80 = None
        mul_2119 = torch.ops.aten.mul.Tensor(mul_2118, mul_150);  mul_150 = None
        sub_40 = torch.ops.aten.sub.Tensor(div_20, 1.0)
        mul_2120 = torch.ops.aten.mul.Tensor(mul_2118, sub_40);  mul_2118 = None
        mul_2121 = torch.ops.aten.mul.Tensor(mul_2120, slice_1331);  mul_2120 = slice_1331 = None
        add_1629 = torch.ops.aten.add.Tensor(add_1623, mul_2121);  add_1623 = mul_2121 = None
        div_447 = torch.ops.aten.div.Tensor(div_21, clamp_min_52);  div_21 = None
        neg_160 = torch.ops.aten.neg.default(add_1627)
        mul_2122 = torch.ops.aten.mul.Tensor(neg_160, div_447);  neg_160 = div_447 = None
        div_448 = torch.ops.aten.div.Tensor(add_1627, clamp_min_52);  add_1627 = clamp_min_52 = None
        add_1630 = torch.ops.aten.add.Tensor(mul_2115, div_448);  mul_2115 = div_448 = None
        ge_267 = torch.ops.aten.ge.Scalar(add_86, 1e-06);  add_86 = None
        where_267 = torch.ops.aten.where.self(ge_267, mul_2122, full_default_9);  ge_267 = mul_2122 = None
        add_1631 = torch.ops.aten.add.Tensor(add_1630, where_267);  add_1630 = None
        add_1632 = torch.ops.aten.add.Tensor(clone_482, where_267);  clone_482 = where_267 = None
        mul_2123 = torch.ops.aten.mul.Tensor(add_1631, 0.25)
        add_1633 = torch.ops.aten.add.Tensor(clone_483, mul_2123);  clone_483 = mul_2123 = None
        sub_309 = torch.ops.aten.sub.Tensor(1, sigmoid_10)
        mul_2124 = torch.ops.aten.mul.Tensor(sigmoid_10, sub_309);  sigmoid_10 = sub_309 = None
        mul_2125 = torch.ops.aten.mul.Tensor(add_1633, mul_2124);  add_1633 = mul_2124 = None
        mul_2126 = torch.ops.aten.mul.Tensor(mul_2125, 2.0)
        add_1634 = torch.ops.aten.add.Tensor(add_1624, mul_2126);  add_1624 = mul_2126 = None
        mul_2127 = torch.ops.aten.mul.Tensor(mul_2125, 4.0);  mul_2125 = None
        add_1635 = torch.ops.aten.add.Tensor(add_1625, mul_2127);  add_1625 = mul_2127 = None
        where_268 = torch.ops.aten.where.self(ge_268, add_1634, full_default_9);  ge_268 = add_1634 = None
        mul_2128 = torch.ops.aten.mul.Tensor(where_268, 0.05)
        mul_2129 = torch.ops.aten.mul.Tensor(mul_2128, sub_40);  mul_2128 = sub_40 = None
        add_1636 = torch.ops.aten.add.Tensor(mul_2119, mul_2129);  mul_2119 = None
        add_1637 = torch.ops.aten.add.Tensor(add_1636, mul_2129);  add_1636 = mul_2129 = None
        mul_2131 = torch.ops.aten.mul.Tensor(where_268, 0.95);  where_268 = None
        add_1638 = torch.ops.aten.add.Tensor(clone_484, add_1637);  clone_484 = add_1637 = None
        mul_2132 = torch.ops.aten.mul.Tensor(add_1635, 0.05)
        add_1639 = torch.ops.aten.add.Tensor(add_1638, mul_2132);  add_1638 = mul_2132 = None
        mul_2133 = torch.ops.aten.mul.Tensor(add_1635, 0.95);  add_1635 = None
        convert_element_type_53 = torch.ops.prims.convert_element_type.default(add_1629, torch.bfloat16)
        mul_2134 = torch.ops.aten.mul.Tensor(convert_element_type_53, 0.05);  convert_element_type_53 = None
        mul_2135 = torch.ops.aten.mul.Tensor(add_1629, 0.95);  add_1629 = None
        div_450 = torch.ops.aten.div.Tensor(div_20, clamp_min_50);  div_20 = None
        neg_161 = torch.ops.aten.neg.default(add_1639)
        mul_2136 = torch.ops.aten.mul.Tensor(neg_161, div_450);  neg_161 = div_450 = None
        div_451 = torch.ops.aten.div.Tensor(add_1639, clamp_min_50);  add_1639 = clamp_min_50 = None
        add_1640 = torch.ops.aten.add.Tensor(add_1632, mul_2136);  add_1632 = mul_2136 = None
        slice_scatter_3505 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2134, 1, 10, 11);  mul_2134 = None
        add_1641 = torch.ops.aten.add.Tensor(add_1620, slice_scatter_3505);  add_1620 = slice_scatter_3505 = None
        slice_scatter_3508 = torch.ops.aten.slice_scatter.default(full_default_17, div_451, 1, 10, 11);  div_451 = None
        add_1642 = torch.ops.aten.add.Tensor(add_1621, slice_scatter_3508);  add_1621 = slice_scatter_3508 = None
        ge_269 = torch.ops.aten.ge.Scalar(exp_19, 1e-06)
        where_269 = torch.ops.aten.where.self(ge_269, add_1640, full_default_9);  ge_269 = add_1640 = None
        mul_2137 = torch.ops.aten.mul.Tensor(where_269, exp_19);  where_269 = None
        add_1643 = torch.ops.aten.add.Tensor(where_266, mul_2137);  where_266 = mul_2137 = None
        slice_13964 = torch.ops.aten.slice.Tensor(slice_scatter_3478, 1, 9, 10)
        clone_486 = torch.ops.aten.clone.default(slice_13964, memory_format = torch.contiguous_format)
        copy_1549 = torch.ops.aten.copy.default(slice_13964, full_default);  slice_13964 = None
        slice_scatter_3511 = torch.ops.aten.slice_scatter.default(slice_scatter_3478, copy_1549, 1, 9, 10);  slice_scatter_3478 = copy_1549 = None
        add_1644 = torch.ops.aten.add.Tensor(mul_2135, clone_486);  mul_2135 = clone_486 = None
        slice_13975 = torch.ops.aten.slice.Tensor(slice_scatter_3481, 1, 9, 10)
        clone_487 = torch.ops.aten.clone.default(slice_13975, memory_format = torch.contiguous_format)
        copy_1551 = torch.ops.aten.copy.default(slice_13975, full_default);  slice_13975 = None
        slice_scatter_3514 = torch.ops.aten.slice_scatter.default(slice_scatter_3481, copy_1551, 1, 9, 10);  slice_scatter_3481 = copy_1551 = None
        add_1645 = torch.ops.aten.add.Tensor(mul_2131, clone_487);  mul_2131 = clone_487 = None
        slice_13986 = torch.ops.aten.slice.Tensor(slice_scatter_3484, 1, 9, 10)
        clone_488 = torch.ops.aten.clone.default(slice_13986, memory_format = torch.contiguous_format)
        copy_1553 = torch.ops.aten.copy.default(slice_13986, full_default);  slice_13986 = None
        slice_scatter_3517 = torch.ops.aten.slice_scatter.default(slice_scatter_3484, copy_1553, 1, 9, 10);  slice_scatter_3484 = copy_1553 = None
        add_1646 = torch.ops.aten.add.Tensor(mul_2133, clone_488);  mul_2133 = clone_488 = None
        slice_13997 = torch.ops.aten.slice.Tensor(slice_scatter_3487, 1, 9, 10)
        clone_489 = torch.ops.aten.clone.default(slice_13997, memory_format = torch.contiguous_format)
        copy_1555 = torch.ops.aten.copy.default(slice_13997, full_default);  slice_13997 = None
        slice_scatter_3520 = torch.ops.aten.slice_scatter.default(slice_scatter_3487, copy_1555, 1, 9, 10);  slice_scatter_3487 = copy_1555 = None
        add_1647 = torch.ops.aten.add.Tensor(add_1631, clone_489);  add_1631 = clone_489 = None
        slice_14008 = torch.ops.aten.slice.Tensor(slice_scatter_3490, 1, 9, 10)
        clone_490 = torch.ops.aten.clone.default(slice_14008, memory_format = torch.contiguous_format)
        copy_1557 = torch.ops.aten.copy.default(slice_14008, full_default);  slice_14008 = None
        slice_scatter_3523 = torch.ops.aten.slice_scatter.default(slice_scatter_3490, copy_1557, 1, 9, 10);  slice_scatter_3490 = copy_1557 = None
        slice_14019 = torch.ops.aten.slice.Tensor(slice_scatter_3493, 1, 9, 10)
        clone_491 = torch.ops.aten.clone.default(slice_14019, memory_format = torch.contiguous_format)
        copy_1559 = torch.ops.aten.copy.default(slice_14019, full_default);  slice_14019 = None
        slice_scatter_3526 = torch.ops.aten.slice_scatter.default(slice_scatter_3493, copy_1559, 1, 9, 10);  slice_scatter_3493 = copy_1559 = None
        slice_14030 = torch.ops.aten.slice.Tensor(slice_scatter_3496, 1, 9, 10)
        clone_492 = torch.ops.aten.clone.default(slice_14030, memory_format = torch.contiguous_format)
        copy_1561 = torch.ops.aten.copy.default(slice_14030, full_default);  slice_14030 = None
        slice_scatter_3529 = torch.ops.aten.slice_scatter.default(slice_scatter_3496, copy_1561, 1, 9, 10);  slice_scatter_3496 = copy_1561 = None
        slice_14041 = torch.ops.aten.slice.Tensor(slice_scatter_3499, 1, 9, 10)
        clone_493 = torch.ops.aten.clone.default(slice_14041, memory_format = torch.contiguous_format)
        copy_1563 = torch.ops.aten.copy.default(slice_14041, full_default);  slice_14041 = None
        slice_scatter_3532 = torch.ops.aten.slice_scatter.default(slice_scatter_3499, copy_1563, 1, 9, 10);  slice_scatter_3499 = copy_1563 = None
        slice_14052 = torch.ops.aten.slice.Tensor(slice_scatter_3502, 1, 9, 10)
        clone_494 = torch.ops.aten.clone.default(slice_14052, memory_format = torch.contiguous_format)
        copy_1565 = torch.ops.aten.copy.default(slice_14052, full_default);  slice_14052 = None
        slice_scatter_3535 = torch.ops.aten.slice_scatter.default(slice_scatter_3502, copy_1565, 1, 9, 10);  slice_scatter_3502 = copy_1565 = None
        add_78 = torch.ops.aten.add.Tensor(add_77, clamp_min_45)
        clamp_min_47 = torch.ops.aten.clamp_min.default(add_78, 1e-06)
        div_19 = torch.ops.aten.div.Tensor(add_77, clamp_min_47)
        sub_39 = torch.ops.aten.sub.Tensor(1.0, div_19)
        mul_139 = torch.ops.aten.mul.Tensor(sub_39, add_77)
        ge_270 = torch.ops.aten.ge.Scalar(mul_139, 1e-06);  mul_139 = None
        where_270 = torch.ops.aten.where.self(ge_270, add_1647, full_default_9);  ge_270 = add_1647 = None
        mul_2138 = torch.ops.aten.mul.Tensor(where_270, sub_39);  sub_39 = None
        mul_2139 = torch.ops.aten.mul.Tensor(where_270, add_77);  where_270 = add_77 = None
        neg_162 = torch.ops.aten.neg.default(mul_2139);  mul_2139 = None
        add_1648 = torch.ops.aten.add.Tensor(clone_494, neg_162);  clone_494 = neg_162 = None
        mul_2140 = torch.ops.aten.mul.Tensor(clone_490, exp_19);  clone_490 = exp_19 = None
        add_1649 = torch.ops.aten.add.Tensor(add_1643, mul_2140);  add_1643 = mul_2140 = None
        where_271 = torch.ops.aten.where.self(logical_and_54, add_1649, full_default_9);  logical_and_54 = add_1649 = None
        mul_2141 = torch.ops.aten.mul.Tensor(where_271, 0.02)
        slice_1196 = torch.ops.aten.slice.Tensor(primals_4, 1, 9, 10)
        mul_136 = torch.ops.aten.mul.Tensor(add_72, slice_1196);  add_72 = None
        mul_2142 = torch.ops.aten.mul.Tensor(mul_2141, mul_136);  mul_136 = None
        sub_36 = torch.ops.aten.sub.Tensor(div_18, 1.0)
        mul_2143 = torch.ops.aten.mul.Tensor(mul_2141, sub_36);  mul_2141 = None
        mul_2144 = torch.ops.aten.mul.Tensor(mul_2143, slice_1196);  mul_2143 = slice_1196 = None
        add_1650 = torch.ops.aten.add.Tensor(add_1644, mul_2144);  add_1644 = mul_2144 = None
        div_453 = torch.ops.aten.div.Tensor(div_19, clamp_min_47);  div_19 = None
        neg_163 = torch.ops.aten.neg.default(add_1648)
        mul_2145 = torch.ops.aten.mul.Tensor(neg_163, div_453);  neg_163 = div_453 = None
        div_454 = torch.ops.aten.div.Tensor(add_1648, clamp_min_47);  add_1648 = clamp_min_47 = None
        add_1651 = torch.ops.aten.add.Tensor(mul_2138, div_454);  mul_2138 = div_454 = None
        ge_272 = torch.ops.aten.ge.Scalar(add_78, 1e-06);  add_78 = None
        where_272 = torch.ops.aten.where.self(ge_272, mul_2145, full_default_9);  ge_272 = mul_2145 = None
        add_1652 = torch.ops.aten.add.Tensor(add_1651, where_272);  add_1651 = None
        add_1653 = torch.ops.aten.add.Tensor(clone_491, where_272);  clone_491 = where_272 = None
        mul_2146 = torch.ops.aten.mul.Tensor(add_1652, 0.25)
        add_1654 = torch.ops.aten.add.Tensor(clone_492, mul_2146);  clone_492 = mul_2146 = None
        sub_310 = torch.ops.aten.sub.Tensor(1, sigmoid_9)
        mul_2147 = torch.ops.aten.mul.Tensor(sigmoid_9, sub_310);  sigmoid_9 = sub_310 = None
        mul_2148 = torch.ops.aten.mul.Tensor(add_1654, mul_2147);  add_1654 = mul_2147 = None
        mul_2149 = torch.ops.aten.mul.Tensor(mul_2148, 2.0)
        add_1655 = torch.ops.aten.add.Tensor(add_1645, mul_2149);  add_1645 = mul_2149 = None
        mul_2150 = torch.ops.aten.mul.Tensor(mul_2148, 4.0);  mul_2148 = None
        add_1656 = torch.ops.aten.add.Tensor(add_1646, mul_2150);  add_1646 = mul_2150 = None
        where_273 = torch.ops.aten.where.self(ge_273, add_1655, full_default_9);  ge_273 = add_1655 = None
        mul_2151 = torch.ops.aten.mul.Tensor(where_273, 0.05)
        mul_2152 = torch.ops.aten.mul.Tensor(mul_2151, sub_36);  mul_2151 = sub_36 = None
        add_1657 = torch.ops.aten.add.Tensor(mul_2142, mul_2152);  mul_2142 = None
        add_1658 = torch.ops.aten.add.Tensor(add_1657, mul_2152);  add_1657 = mul_2152 = None
        mul_2154 = torch.ops.aten.mul.Tensor(where_273, 0.95);  where_273 = None
        add_1659 = torch.ops.aten.add.Tensor(clone_493, add_1658);  clone_493 = add_1658 = None
        mul_2155 = torch.ops.aten.mul.Tensor(add_1656, 0.05)
        add_1660 = torch.ops.aten.add.Tensor(add_1659, mul_2155);  add_1659 = mul_2155 = None
        mul_2156 = torch.ops.aten.mul.Tensor(add_1656, 0.95);  add_1656 = None
        convert_element_type_54 = torch.ops.prims.convert_element_type.default(add_1650, torch.bfloat16)
        mul_2157 = torch.ops.aten.mul.Tensor(convert_element_type_54, 0.05);  convert_element_type_54 = None
        mul_2158 = torch.ops.aten.mul.Tensor(add_1650, 0.95);  add_1650 = None
        div_456 = torch.ops.aten.div.Tensor(div_18, clamp_min_45);  div_18 = None
        neg_164 = torch.ops.aten.neg.default(add_1660)
        mul_2159 = torch.ops.aten.mul.Tensor(neg_164, div_456);  neg_164 = div_456 = None
        div_457 = torch.ops.aten.div.Tensor(add_1660, clamp_min_45);  add_1660 = clamp_min_45 = None
        add_1661 = torch.ops.aten.add.Tensor(add_1653, mul_2159);  add_1653 = mul_2159 = None
        slice_scatter_3538 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2157, 1, 9, 10);  mul_2157 = None
        add_1662 = torch.ops.aten.add.Tensor(add_1641, slice_scatter_3538);  add_1641 = slice_scatter_3538 = None
        slice_scatter_3541 = torch.ops.aten.slice_scatter.default(full_default_17, div_457, 1, 9, 10);  div_457 = None
        add_1663 = torch.ops.aten.add.Tensor(add_1642, slice_scatter_3541);  add_1642 = slice_scatter_3541 = None
        ge_274 = torch.ops.aten.ge.Scalar(exp_17, 1e-06)
        where_274 = torch.ops.aten.where.self(ge_274, add_1661, full_default_9);  ge_274 = add_1661 = None
        mul_2160 = torch.ops.aten.mul.Tensor(where_274, exp_17);  where_274 = None
        add_1664 = torch.ops.aten.add.Tensor(where_271, mul_2160);  where_271 = mul_2160 = None
        slice_14063 = torch.ops.aten.slice.Tensor(slice_scatter_3511, 1, 8, 9)
        clone_495 = torch.ops.aten.clone.default(slice_14063, memory_format = torch.contiguous_format)
        copy_1567 = torch.ops.aten.copy.default(slice_14063, full_default);  slice_14063 = None
        slice_scatter_3544 = torch.ops.aten.slice_scatter.default(slice_scatter_3511, copy_1567, 1, 8, 9);  slice_scatter_3511 = copy_1567 = None
        add_1665 = torch.ops.aten.add.Tensor(mul_2158, clone_495);  mul_2158 = clone_495 = None
        slice_14074 = torch.ops.aten.slice.Tensor(slice_scatter_3514, 1, 8, 9)
        clone_496 = torch.ops.aten.clone.default(slice_14074, memory_format = torch.contiguous_format)
        copy_1569 = torch.ops.aten.copy.default(slice_14074, full_default);  slice_14074 = None
        slice_scatter_3547 = torch.ops.aten.slice_scatter.default(slice_scatter_3514, copy_1569, 1, 8, 9);  slice_scatter_3514 = copy_1569 = None
        add_1666 = torch.ops.aten.add.Tensor(mul_2154, clone_496);  mul_2154 = clone_496 = None
        slice_14085 = torch.ops.aten.slice.Tensor(slice_scatter_3517, 1, 8, 9)
        clone_497 = torch.ops.aten.clone.default(slice_14085, memory_format = torch.contiguous_format)
        copy_1571 = torch.ops.aten.copy.default(slice_14085, full_default);  slice_14085 = None
        slice_scatter_3550 = torch.ops.aten.slice_scatter.default(slice_scatter_3517, copy_1571, 1, 8, 9);  slice_scatter_3517 = copy_1571 = None
        add_1667 = torch.ops.aten.add.Tensor(mul_2156, clone_497);  mul_2156 = clone_497 = None
        slice_14096 = torch.ops.aten.slice.Tensor(slice_scatter_3520, 1, 8, 9)
        clone_498 = torch.ops.aten.clone.default(slice_14096, memory_format = torch.contiguous_format)
        copy_1573 = torch.ops.aten.copy.default(slice_14096, full_default);  slice_14096 = None
        slice_scatter_3553 = torch.ops.aten.slice_scatter.default(slice_scatter_3520, copy_1573, 1, 8, 9);  slice_scatter_3520 = copy_1573 = None
        add_1668 = torch.ops.aten.add.Tensor(add_1652, clone_498);  add_1652 = clone_498 = None
        slice_14107 = torch.ops.aten.slice.Tensor(slice_scatter_3523, 1, 8, 9)
        clone_499 = torch.ops.aten.clone.default(slice_14107, memory_format = torch.contiguous_format)
        copy_1575 = torch.ops.aten.copy.default(slice_14107, full_default);  slice_14107 = None
        slice_scatter_3556 = torch.ops.aten.slice_scatter.default(slice_scatter_3523, copy_1575, 1, 8, 9);  slice_scatter_3523 = copy_1575 = None
        slice_14118 = torch.ops.aten.slice.Tensor(slice_scatter_3526, 1, 8, 9)
        clone_500 = torch.ops.aten.clone.default(slice_14118, memory_format = torch.contiguous_format)
        copy_1577 = torch.ops.aten.copy.default(slice_14118, full_default);  slice_14118 = None
        slice_scatter_3559 = torch.ops.aten.slice_scatter.default(slice_scatter_3526, copy_1577, 1, 8, 9);  slice_scatter_3526 = copy_1577 = None
        slice_14129 = torch.ops.aten.slice.Tensor(slice_scatter_3529, 1, 8, 9)
        clone_501 = torch.ops.aten.clone.default(slice_14129, memory_format = torch.contiguous_format)
        copy_1579 = torch.ops.aten.copy.default(slice_14129, full_default);  slice_14129 = None
        slice_scatter_3562 = torch.ops.aten.slice_scatter.default(slice_scatter_3529, copy_1579, 1, 8, 9);  slice_scatter_3529 = copy_1579 = None
        slice_14140 = torch.ops.aten.slice.Tensor(slice_scatter_3532, 1, 8, 9)
        clone_502 = torch.ops.aten.clone.default(slice_14140, memory_format = torch.contiguous_format)
        copy_1581 = torch.ops.aten.copy.default(slice_14140, full_default);  slice_14140 = None
        slice_scatter_3565 = torch.ops.aten.slice_scatter.default(slice_scatter_3532, copy_1581, 1, 8, 9);  slice_scatter_3532 = copy_1581 = None
        slice_14151 = torch.ops.aten.slice.Tensor(slice_scatter_3535, 1, 8, 9)
        clone_503 = torch.ops.aten.clone.default(slice_14151, memory_format = torch.contiguous_format)
        copy_1583 = torch.ops.aten.copy.default(slice_14151, full_default);  slice_14151 = None
        slice_scatter_3568 = torch.ops.aten.slice_scatter.default(slice_scatter_3535, copy_1583, 1, 8, 9);  slice_scatter_3535 = copy_1583 = None
        add_70 = torch.ops.aten.add.Tensor(add_69, clamp_min_40)
        clamp_min_42 = torch.ops.aten.clamp_min.default(add_70, 1e-06)
        div_17 = torch.ops.aten.div.Tensor(add_69, clamp_min_42)
        sub_35 = torch.ops.aten.sub.Tensor(1.0, div_17)
        mul_125 = torch.ops.aten.mul.Tensor(sub_35, add_69)
        ge_275 = torch.ops.aten.ge.Scalar(mul_125, 1e-06);  mul_125 = None
        where_275 = torch.ops.aten.where.self(ge_275, add_1668, full_default_9);  ge_275 = add_1668 = None
        mul_2161 = torch.ops.aten.mul.Tensor(where_275, sub_35);  sub_35 = None
        mul_2162 = torch.ops.aten.mul.Tensor(where_275, add_69);  where_275 = add_69 = None
        neg_165 = torch.ops.aten.neg.default(mul_2162);  mul_2162 = None
        add_1669 = torch.ops.aten.add.Tensor(clone_503, neg_165);  clone_503 = neg_165 = None
        mul_2163 = torch.ops.aten.mul.Tensor(clone_499, exp_17);  clone_499 = exp_17 = None
        add_1670 = torch.ops.aten.add.Tensor(add_1664, mul_2163);  add_1664 = mul_2163 = None
        where_276 = torch.ops.aten.where.self(logical_and_55, add_1670, full_default_9);  logical_and_55 = add_1670 = None
        mul_2164 = torch.ops.aten.mul.Tensor(where_276, 0.02)
        slice_1061 = torch.ops.aten.slice.Tensor(primals_4, 1, 8, 9)
        mul_122 = torch.ops.aten.mul.Tensor(add_64, slice_1061);  add_64 = None
        mul_2165 = torch.ops.aten.mul.Tensor(mul_2164, mul_122);  mul_122 = None
        sub_32 = torch.ops.aten.sub.Tensor(div_16, 1.0)
        mul_2166 = torch.ops.aten.mul.Tensor(mul_2164, sub_32);  mul_2164 = None
        mul_2167 = torch.ops.aten.mul.Tensor(mul_2166, slice_1061);  mul_2166 = slice_1061 = None
        add_1671 = torch.ops.aten.add.Tensor(add_1665, mul_2167);  add_1665 = mul_2167 = None
        div_459 = torch.ops.aten.div.Tensor(div_17, clamp_min_42);  div_17 = None
        neg_166 = torch.ops.aten.neg.default(add_1669)
        mul_2168 = torch.ops.aten.mul.Tensor(neg_166, div_459);  neg_166 = div_459 = None
        div_460 = torch.ops.aten.div.Tensor(add_1669, clamp_min_42);  add_1669 = clamp_min_42 = None
        add_1672 = torch.ops.aten.add.Tensor(mul_2161, div_460);  mul_2161 = div_460 = None
        ge_277 = torch.ops.aten.ge.Scalar(add_70, 1e-06);  add_70 = None
        where_277 = torch.ops.aten.where.self(ge_277, mul_2168, full_default_9);  ge_277 = mul_2168 = None
        add_1673 = torch.ops.aten.add.Tensor(add_1672, where_277);  add_1672 = None
        add_1674 = torch.ops.aten.add.Tensor(clone_500, where_277);  clone_500 = where_277 = None
        mul_2169 = torch.ops.aten.mul.Tensor(add_1673, 0.25)
        add_1675 = torch.ops.aten.add.Tensor(clone_501, mul_2169);  clone_501 = mul_2169 = None
        sub_311 = torch.ops.aten.sub.Tensor(1, sigmoid_8)
        mul_2170 = torch.ops.aten.mul.Tensor(sigmoid_8, sub_311);  sigmoid_8 = sub_311 = None
        mul_2171 = torch.ops.aten.mul.Tensor(add_1675, mul_2170);  add_1675 = mul_2170 = None
        mul_2172 = torch.ops.aten.mul.Tensor(mul_2171, 2.0)
        add_1676 = torch.ops.aten.add.Tensor(add_1666, mul_2172);  add_1666 = mul_2172 = None
        mul_2173 = torch.ops.aten.mul.Tensor(mul_2171, 4.0);  mul_2171 = None
        add_1677 = torch.ops.aten.add.Tensor(add_1667, mul_2173);  add_1667 = mul_2173 = None
        where_278 = torch.ops.aten.where.self(ge_278, add_1676, full_default_9);  ge_278 = add_1676 = None
        mul_2174 = torch.ops.aten.mul.Tensor(where_278, 0.05)
        mul_2175 = torch.ops.aten.mul.Tensor(mul_2174, sub_32);  mul_2174 = sub_32 = None
        add_1678 = torch.ops.aten.add.Tensor(mul_2165, mul_2175);  mul_2165 = None
        add_1679 = torch.ops.aten.add.Tensor(add_1678, mul_2175);  add_1678 = mul_2175 = None
        mul_2177 = torch.ops.aten.mul.Tensor(where_278, 0.95);  where_278 = None
        add_1680 = torch.ops.aten.add.Tensor(clone_502, add_1679);  clone_502 = add_1679 = None
        mul_2178 = torch.ops.aten.mul.Tensor(add_1677, 0.05)
        add_1681 = torch.ops.aten.add.Tensor(add_1680, mul_2178);  add_1680 = mul_2178 = None
        mul_2179 = torch.ops.aten.mul.Tensor(add_1677, 0.95);  add_1677 = None
        convert_element_type_55 = torch.ops.prims.convert_element_type.default(add_1671, torch.bfloat16)
        mul_2180 = torch.ops.aten.mul.Tensor(convert_element_type_55, 0.05);  convert_element_type_55 = None
        mul_2181 = torch.ops.aten.mul.Tensor(add_1671, 0.95);  add_1671 = None
        div_462 = torch.ops.aten.div.Tensor(div_16, clamp_min_40);  div_16 = None
        neg_167 = torch.ops.aten.neg.default(add_1681)
        mul_2182 = torch.ops.aten.mul.Tensor(neg_167, div_462);  neg_167 = div_462 = None
        div_463 = torch.ops.aten.div.Tensor(add_1681, clamp_min_40);  add_1681 = clamp_min_40 = None
        add_1682 = torch.ops.aten.add.Tensor(add_1674, mul_2182);  add_1674 = mul_2182 = None
        slice_scatter_3571 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2180, 1, 8, 9);  mul_2180 = None
        add_1683 = torch.ops.aten.add.Tensor(add_1662, slice_scatter_3571);  add_1662 = slice_scatter_3571 = None
        slice_scatter_3574 = torch.ops.aten.slice_scatter.default(full_default_17, div_463, 1, 8, 9);  div_463 = None
        add_1684 = torch.ops.aten.add.Tensor(add_1663, slice_scatter_3574);  add_1663 = slice_scatter_3574 = None
        ge_279 = torch.ops.aten.ge.Scalar(exp_15, 1e-06)
        where_279 = torch.ops.aten.where.self(ge_279, add_1682, full_default_9);  ge_279 = add_1682 = None
        mul_2183 = torch.ops.aten.mul.Tensor(where_279, exp_15);  where_279 = None
        add_1685 = torch.ops.aten.add.Tensor(where_276, mul_2183);  where_276 = mul_2183 = None
        slice_14162 = torch.ops.aten.slice.Tensor(slice_scatter_3544, 1, 7, 8)
        clone_504 = torch.ops.aten.clone.default(slice_14162, memory_format = torch.contiguous_format)
        copy_1585 = torch.ops.aten.copy.default(slice_14162, full_default);  slice_14162 = None
        slice_scatter_3577 = torch.ops.aten.slice_scatter.default(slice_scatter_3544, copy_1585, 1, 7, 8);  slice_scatter_3544 = copy_1585 = None
        add_1686 = torch.ops.aten.add.Tensor(mul_2181, clone_504);  mul_2181 = clone_504 = None
        slice_14173 = torch.ops.aten.slice.Tensor(slice_scatter_3547, 1, 7, 8)
        clone_505 = torch.ops.aten.clone.default(slice_14173, memory_format = torch.contiguous_format)
        copy_1587 = torch.ops.aten.copy.default(slice_14173, full_default);  slice_14173 = None
        slice_scatter_3580 = torch.ops.aten.slice_scatter.default(slice_scatter_3547, copy_1587, 1, 7, 8);  slice_scatter_3547 = copy_1587 = None
        add_1687 = torch.ops.aten.add.Tensor(mul_2177, clone_505);  mul_2177 = clone_505 = None
        slice_14184 = torch.ops.aten.slice.Tensor(slice_scatter_3550, 1, 7, 8)
        clone_506 = torch.ops.aten.clone.default(slice_14184, memory_format = torch.contiguous_format)
        copy_1589 = torch.ops.aten.copy.default(slice_14184, full_default);  slice_14184 = None
        slice_scatter_3583 = torch.ops.aten.slice_scatter.default(slice_scatter_3550, copy_1589, 1, 7, 8);  slice_scatter_3550 = copy_1589 = None
        add_1688 = torch.ops.aten.add.Tensor(mul_2179, clone_506);  mul_2179 = clone_506 = None
        slice_14195 = torch.ops.aten.slice.Tensor(slice_scatter_3553, 1, 7, 8)
        clone_507 = torch.ops.aten.clone.default(slice_14195, memory_format = torch.contiguous_format)
        copy_1591 = torch.ops.aten.copy.default(slice_14195, full_default);  slice_14195 = None
        slice_scatter_3586 = torch.ops.aten.slice_scatter.default(slice_scatter_3553, copy_1591, 1, 7, 8);  slice_scatter_3553 = copy_1591 = None
        add_1689 = torch.ops.aten.add.Tensor(add_1673, clone_507);  add_1673 = clone_507 = None
        slice_14206 = torch.ops.aten.slice.Tensor(slice_scatter_3556, 1, 7, 8)
        clone_508 = torch.ops.aten.clone.default(slice_14206, memory_format = torch.contiguous_format)
        copy_1593 = torch.ops.aten.copy.default(slice_14206, full_default);  slice_14206 = None
        slice_scatter_3589 = torch.ops.aten.slice_scatter.default(slice_scatter_3556, copy_1593, 1, 7, 8);  slice_scatter_3556 = copy_1593 = None
        slice_14217 = torch.ops.aten.slice.Tensor(slice_scatter_3559, 1, 7, 8)
        clone_509 = torch.ops.aten.clone.default(slice_14217, memory_format = torch.contiguous_format)
        copy_1595 = torch.ops.aten.copy.default(slice_14217, full_default);  slice_14217 = None
        slice_scatter_3592 = torch.ops.aten.slice_scatter.default(slice_scatter_3559, copy_1595, 1, 7, 8);  slice_scatter_3559 = copy_1595 = None
        slice_14228 = torch.ops.aten.slice.Tensor(slice_scatter_3562, 1, 7, 8)
        clone_510 = torch.ops.aten.clone.default(slice_14228, memory_format = torch.contiguous_format)
        copy_1597 = torch.ops.aten.copy.default(slice_14228, full_default);  slice_14228 = None
        slice_scatter_3595 = torch.ops.aten.slice_scatter.default(slice_scatter_3562, copy_1597, 1, 7, 8);  slice_scatter_3562 = copy_1597 = None
        slice_14239 = torch.ops.aten.slice.Tensor(slice_scatter_3565, 1, 7, 8)
        clone_511 = torch.ops.aten.clone.default(slice_14239, memory_format = torch.contiguous_format)
        copy_1599 = torch.ops.aten.copy.default(slice_14239, full_default);  slice_14239 = None
        slice_scatter_3598 = torch.ops.aten.slice_scatter.default(slice_scatter_3565, copy_1599, 1, 7, 8);  slice_scatter_3565 = copy_1599 = None
        slice_14250 = torch.ops.aten.slice.Tensor(slice_scatter_3568, 1, 7, 8)
        clone_512 = torch.ops.aten.clone.default(slice_14250, memory_format = torch.contiguous_format)
        copy_1601 = torch.ops.aten.copy.default(slice_14250, full_default);  slice_14250 = None
        slice_scatter_3601 = torch.ops.aten.slice_scatter.default(slice_scatter_3568, copy_1601, 1, 7, 8);  slice_scatter_3568 = copy_1601 = None
        add_62 = torch.ops.aten.add.Tensor(add_61, clamp_min_35)
        clamp_min_37 = torch.ops.aten.clamp_min.default(add_62, 1e-06)
        div_15 = torch.ops.aten.div.Tensor(add_61, clamp_min_37)
        sub_31 = torch.ops.aten.sub.Tensor(1.0, div_15)
        mul_111 = torch.ops.aten.mul.Tensor(sub_31, add_61)
        ge_280 = torch.ops.aten.ge.Scalar(mul_111, 1e-06);  mul_111 = None
        where_280 = torch.ops.aten.where.self(ge_280, add_1689, full_default_9);  ge_280 = add_1689 = None
        mul_2184 = torch.ops.aten.mul.Tensor(where_280, sub_31);  sub_31 = None
        mul_2185 = torch.ops.aten.mul.Tensor(where_280, add_61);  where_280 = add_61 = None
        neg_168 = torch.ops.aten.neg.default(mul_2185);  mul_2185 = None
        add_1690 = torch.ops.aten.add.Tensor(clone_512, neg_168);  clone_512 = neg_168 = None
        mul_2186 = torch.ops.aten.mul.Tensor(clone_508, exp_15);  clone_508 = exp_15 = None
        add_1691 = torch.ops.aten.add.Tensor(add_1685, mul_2186);  add_1685 = mul_2186 = None
        where_281 = torch.ops.aten.where.self(logical_and_56, add_1691, full_default_9);  logical_and_56 = add_1691 = None
        mul_2187 = torch.ops.aten.mul.Tensor(where_281, 0.02)
        slice_926 = torch.ops.aten.slice.Tensor(primals_4, 1, 7, 8)
        mul_108 = torch.ops.aten.mul.Tensor(add_56, slice_926);  add_56 = None
        mul_2188 = torch.ops.aten.mul.Tensor(mul_2187, mul_108);  mul_108 = None
        sub_28 = torch.ops.aten.sub.Tensor(div_14, 1.0)
        mul_2189 = torch.ops.aten.mul.Tensor(mul_2187, sub_28);  mul_2187 = None
        mul_2190 = torch.ops.aten.mul.Tensor(mul_2189, slice_926);  mul_2189 = slice_926 = None
        add_1692 = torch.ops.aten.add.Tensor(add_1686, mul_2190);  add_1686 = mul_2190 = None
        div_465 = torch.ops.aten.div.Tensor(div_15, clamp_min_37);  div_15 = None
        neg_169 = torch.ops.aten.neg.default(add_1690)
        mul_2191 = torch.ops.aten.mul.Tensor(neg_169, div_465);  neg_169 = div_465 = None
        div_466 = torch.ops.aten.div.Tensor(add_1690, clamp_min_37);  add_1690 = clamp_min_37 = None
        add_1693 = torch.ops.aten.add.Tensor(mul_2184, div_466);  mul_2184 = div_466 = None
        ge_282 = torch.ops.aten.ge.Scalar(add_62, 1e-06);  add_62 = None
        where_282 = torch.ops.aten.where.self(ge_282, mul_2191, full_default_9);  ge_282 = mul_2191 = None
        add_1694 = torch.ops.aten.add.Tensor(add_1693, where_282);  add_1693 = None
        add_1695 = torch.ops.aten.add.Tensor(clone_509, where_282);  clone_509 = where_282 = None
        mul_2192 = torch.ops.aten.mul.Tensor(add_1694, 0.25)
        add_1696 = torch.ops.aten.add.Tensor(clone_510, mul_2192);  clone_510 = mul_2192 = None
        sub_312 = torch.ops.aten.sub.Tensor(1, sigmoid_7)
        mul_2193 = torch.ops.aten.mul.Tensor(sigmoid_7, sub_312);  sigmoid_7 = sub_312 = None
        mul_2194 = torch.ops.aten.mul.Tensor(add_1696, mul_2193);  add_1696 = mul_2193 = None
        mul_2195 = torch.ops.aten.mul.Tensor(mul_2194, 2.0)
        add_1697 = torch.ops.aten.add.Tensor(add_1687, mul_2195);  add_1687 = mul_2195 = None
        mul_2196 = torch.ops.aten.mul.Tensor(mul_2194, 4.0);  mul_2194 = None
        add_1698 = torch.ops.aten.add.Tensor(add_1688, mul_2196);  add_1688 = mul_2196 = None
        where_283 = torch.ops.aten.where.self(ge_283, add_1697, full_default_9);  ge_283 = add_1697 = None
        mul_2197 = torch.ops.aten.mul.Tensor(where_283, 0.05)
        mul_2198 = torch.ops.aten.mul.Tensor(mul_2197, sub_28);  mul_2197 = sub_28 = None
        add_1699 = torch.ops.aten.add.Tensor(mul_2188, mul_2198);  mul_2188 = None
        add_1700 = torch.ops.aten.add.Tensor(add_1699, mul_2198);  add_1699 = mul_2198 = None
        mul_2200 = torch.ops.aten.mul.Tensor(where_283, 0.95);  where_283 = None
        add_1701 = torch.ops.aten.add.Tensor(clone_511, add_1700);  clone_511 = add_1700 = None
        mul_2201 = torch.ops.aten.mul.Tensor(add_1698, 0.05)
        add_1702 = torch.ops.aten.add.Tensor(add_1701, mul_2201);  add_1701 = mul_2201 = None
        mul_2202 = torch.ops.aten.mul.Tensor(add_1698, 0.95);  add_1698 = None
        convert_element_type_56 = torch.ops.prims.convert_element_type.default(add_1692, torch.bfloat16)
        mul_2203 = torch.ops.aten.mul.Tensor(convert_element_type_56, 0.05);  convert_element_type_56 = None
        mul_2204 = torch.ops.aten.mul.Tensor(add_1692, 0.95);  add_1692 = None
        div_468 = torch.ops.aten.div.Tensor(div_14, clamp_min_35);  div_14 = None
        neg_170 = torch.ops.aten.neg.default(add_1702)
        mul_2205 = torch.ops.aten.mul.Tensor(neg_170, div_468);  neg_170 = div_468 = None
        div_469 = torch.ops.aten.div.Tensor(add_1702, clamp_min_35);  add_1702 = clamp_min_35 = None
        add_1703 = torch.ops.aten.add.Tensor(add_1695, mul_2205);  add_1695 = mul_2205 = None
        slice_scatter_3604 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2203, 1, 7, 8);  mul_2203 = None
        add_1704 = torch.ops.aten.add.Tensor(add_1683, slice_scatter_3604);  add_1683 = slice_scatter_3604 = None
        slice_scatter_3607 = torch.ops.aten.slice_scatter.default(full_default_17, div_469, 1, 7, 8);  div_469 = None
        add_1705 = torch.ops.aten.add.Tensor(add_1684, slice_scatter_3607);  add_1684 = slice_scatter_3607 = None
        ge_284 = torch.ops.aten.ge.Scalar(exp_13, 1e-06)
        where_284 = torch.ops.aten.where.self(ge_284, add_1703, full_default_9);  ge_284 = add_1703 = None
        mul_2206 = torch.ops.aten.mul.Tensor(where_284, exp_13);  where_284 = None
        add_1706 = torch.ops.aten.add.Tensor(where_281, mul_2206);  where_281 = mul_2206 = None
        slice_14261 = torch.ops.aten.slice.Tensor(slice_scatter_3577, 1, 6, 7)
        clone_513 = torch.ops.aten.clone.default(slice_14261, memory_format = torch.contiguous_format)
        copy_1603 = torch.ops.aten.copy.default(slice_14261, full_default);  slice_14261 = None
        slice_scatter_3610 = torch.ops.aten.slice_scatter.default(slice_scatter_3577, copy_1603, 1, 6, 7);  slice_scatter_3577 = copy_1603 = None
        add_1707 = torch.ops.aten.add.Tensor(mul_2204, clone_513);  mul_2204 = clone_513 = None
        slice_14272 = torch.ops.aten.slice.Tensor(slice_scatter_3580, 1, 6, 7)
        clone_514 = torch.ops.aten.clone.default(slice_14272, memory_format = torch.contiguous_format)
        copy_1605 = torch.ops.aten.copy.default(slice_14272, full_default);  slice_14272 = None
        slice_scatter_3613 = torch.ops.aten.slice_scatter.default(slice_scatter_3580, copy_1605, 1, 6, 7);  slice_scatter_3580 = copy_1605 = None
        add_1708 = torch.ops.aten.add.Tensor(mul_2200, clone_514);  mul_2200 = clone_514 = None
        slice_14283 = torch.ops.aten.slice.Tensor(slice_scatter_3583, 1, 6, 7)
        clone_515 = torch.ops.aten.clone.default(slice_14283, memory_format = torch.contiguous_format)
        copy_1607 = torch.ops.aten.copy.default(slice_14283, full_default);  slice_14283 = None
        slice_scatter_3616 = torch.ops.aten.slice_scatter.default(slice_scatter_3583, copy_1607, 1, 6, 7);  slice_scatter_3583 = copy_1607 = None
        add_1709 = torch.ops.aten.add.Tensor(mul_2202, clone_515);  mul_2202 = clone_515 = None
        slice_14294 = torch.ops.aten.slice.Tensor(slice_scatter_3586, 1, 6, 7)
        clone_516 = torch.ops.aten.clone.default(slice_14294, memory_format = torch.contiguous_format)
        copy_1609 = torch.ops.aten.copy.default(slice_14294, full_default);  slice_14294 = None
        slice_scatter_3619 = torch.ops.aten.slice_scatter.default(slice_scatter_3586, copy_1609, 1, 6, 7);  slice_scatter_3586 = copy_1609 = None
        add_1710 = torch.ops.aten.add.Tensor(add_1694, clone_516);  add_1694 = clone_516 = None
        slice_14305 = torch.ops.aten.slice.Tensor(slice_scatter_3589, 1, 6, 7)
        clone_517 = torch.ops.aten.clone.default(slice_14305, memory_format = torch.contiguous_format)
        copy_1611 = torch.ops.aten.copy.default(slice_14305, full_default);  slice_14305 = None
        slice_scatter_3622 = torch.ops.aten.slice_scatter.default(slice_scatter_3589, copy_1611, 1, 6, 7);  slice_scatter_3589 = copy_1611 = None
        slice_14316 = torch.ops.aten.slice.Tensor(slice_scatter_3592, 1, 6, 7)
        clone_518 = torch.ops.aten.clone.default(slice_14316, memory_format = torch.contiguous_format)
        copy_1613 = torch.ops.aten.copy.default(slice_14316, full_default);  slice_14316 = None
        slice_scatter_3625 = torch.ops.aten.slice_scatter.default(slice_scatter_3592, copy_1613, 1, 6, 7);  slice_scatter_3592 = copy_1613 = None
        slice_14327 = torch.ops.aten.slice.Tensor(slice_scatter_3595, 1, 6, 7)
        clone_519 = torch.ops.aten.clone.default(slice_14327, memory_format = torch.contiguous_format)
        copy_1615 = torch.ops.aten.copy.default(slice_14327, full_default);  slice_14327 = None
        slice_scatter_3628 = torch.ops.aten.slice_scatter.default(slice_scatter_3595, copy_1615, 1, 6, 7);  slice_scatter_3595 = copy_1615 = None
        slice_14338 = torch.ops.aten.slice.Tensor(slice_scatter_3598, 1, 6, 7)
        clone_520 = torch.ops.aten.clone.default(slice_14338, memory_format = torch.contiguous_format)
        copy_1617 = torch.ops.aten.copy.default(slice_14338, full_default);  slice_14338 = None
        slice_scatter_3631 = torch.ops.aten.slice_scatter.default(slice_scatter_3598, copy_1617, 1, 6, 7);  slice_scatter_3598 = copy_1617 = None
        slice_14349 = torch.ops.aten.slice.Tensor(slice_scatter_3601, 1, 6, 7)
        clone_521 = torch.ops.aten.clone.default(slice_14349, memory_format = torch.contiguous_format)
        copy_1619 = torch.ops.aten.copy.default(slice_14349, full_default);  slice_14349 = None
        slice_scatter_3634 = torch.ops.aten.slice_scatter.default(slice_scatter_3601, copy_1619, 1, 6, 7);  slice_scatter_3601 = copy_1619 = None
        add_54 = torch.ops.aten.add.Tensor(add_53, clamp_min_30)
        clamp_min_32 = torch.ops.aten.clamp_min.default(add_54, 1e-06)
        div_13 = torch.ops.aten.div.Tensor(add_53, clamp_min_32)
        sub_27 = torch.ops.aten.sub.Tensor(1.0, div_13)
        mul_97 = torch.ops.aten.mul.Tensor(sub_27, add_53)
        ge_285 = torch.ops.aten.ge.Scalar(mul_97, 1e-06);  mul_97 = None
        where_285 = torch.ops.aten.where.self(ge_285, add_1710, full_default_9);  ge_285 = add_1710 = None
        mul_2207 = torch.ops.aten.mul.Tensor(where_285, sub_27);  sub_27 = None
        mul_2208 = torch.ops.aten.mul.Tensor(where_285, add_53);  where_285 = add_53 = None
        neg_171 = torch.ops.aten.neg.default(mul_2208);  mul_2208 = None
        add_1711 = torch.ops.aten.add.Tensor(clone_521, neg_171);  clone_521 = neg_171 = None
        mul_2209 = torch.ops.aten.mul.Tensor(clone_517, exp_13);  clone_517 = exp_13 = None
        add_1712 = torch.ops.aten.add.Tensor(add_1706, mul_2209);  add_1706 = mul_2209 = None
        where_286 = torch.ops.aten.where.self(logical_and_57, add_1712, full_default_9);  logical_and_57 = add_1712 = None
        mul_2210 = torch.ops.aten.mul.Tensor(where_286, 0.02)
        slice_791 = torch.ops.aten.slice.Tensor(primals_4, 1, 6, 7)
        mul_94 = torch.ops.aten.mul.Tensor(add_48, slice_791);  add_48 = None
        mul_2211 = torch.ops.aten.mul.Tensor(mul_2210, mul_94);  mul_94 = None
        sub_24 = torch.ops.aten.sub.Tensor(div_12, 1.0)
        mul_2212 = torch.ops.aten.mul.Tensor(mul_2210, sub_24);  mul_2210 = None
        mul_2213 = torch.ops.aten.mul.Tensor(mul_2212, slice_791);  mul_2212 = slice_791 = None
        add_1713 = torch.ops.aten.add.Tensor(add_1707, mul_2213);  add_1707 = mul_2213 = None
        div_471 = torch.ops.aten.div.Tensor(div_13, clamp_min_32);  div_13 = None
        neg_172 = torch.ops.aten.neg.default(add_1711)
        mul_2214 = torch.ops.aten.mul.Tensor(neg_172, div_471);  neg_172 = div_471 = None
        div_472 = torch.ops.aten.div.Tensor(add_1711, clamp_min_32);  add_1711 = clamp_min_32 = None
        add_1714 = torch.ops.aten.add.Tensor(mul_2207, div_472);  mul_2207 = div_472 = None
        ge_287 = torch.ops.aten.ge.Scalar(add_54, 1e-06);  add_54 = None
        where_287 = torch.ops.aten.where.self(ge_287, mul_2214, full_default_9);  ge_287 = mul_2214 = None
        add_1715 = torch.ops.aten.add.Tensor(add_1714, where_287);  add_1714 = None
        add_1716 = torch.ops.aten.add.Tensor(clone_518, where_287);  clone_518 = where_287 = None
        mul_2215 = torch.ops.aten.mul.Tensor(add_1715, 0.25)
        add_1717 = torch.ops.aten.add.Tensor(clone_519, mul_2215);  clone_519 = mul_2215 = None
        sub_313 = torch.ops.aten.sub.Tensor(1, sigmoid_6)
        mul_2216 = torch.ops.aten.mul.Tensor(sigmoid_6, sub_313);  sigmoid_6 = sub_313 = None
        mul_2217 = torch.ops.aten.mul.Tensor(add_1717, mul_2216);  add_1717 = mul_2216 = None
        mul_2218 = torch.ops.aten.mul.Tensor(mul_2217, 2.0)
        add_1718 = torch.ops.aten.add.Tensor(add_1708, mul_2218);  add_1708 = mul_2218 = None
        mul_2219 = torch.ops.aten.mul.Tensor(mul_2217, 4.0);  mul_2217 = None
        add_1719 = torch.ops.aten.add.Tensor(add_1709, mul_2219);  add_1709 = mul_2219 = None
        where_288 = torch.ops.aten.where.self(ge_288, add_1718, full_default_9);  ge_288 = add_1718 = None
        mul_2220 = torch.ops.aten.mul.Tensor(where_288, 0.05)
        mul_2221 = torch.ops.aten.mul.Tensor(mul_2220, sub_24);  mul_2220 = sub_24 = None
        add_1720 = torch.ops.aten.add.Tensor(mul_2211, mul_2221);  mul_2211 = None
        add_1721 = torch.ops.aten.add.Tensor(add_1720, mul_2221);  add_1720 = mul_2221 = None
        mul_2223 = torch.ops.aten.mul.Tensor(where_288, 0.95);  where_288 = None
        add_1722 = torch.ops.aten.add.Tensor(clone_520, add_1721);  clone_520 = add_1721 = None
        mul_2224 = torch.ops.aten.mul.Tensor(add_1719, 0.05)
        add_1723 = torch.ops.aten.add.Tensor(add_1722, mul_2224);  add_1722 = mul_2224 = None
        mul_2225 = torch.ops.aten.mul.Tensor(add_1719, 0.95);  add_1719 = None
        convert_element_type_57 = torch.ops.prims.convert_element_type.default(add_1713, torch.bfloat16)
        mul_2226 = torch.ops.aten.mul.Tensor(convert_element_type_57, 0.05);  convert_element_type_57 = None
        mul_2227 = torch.ops.aten.mul.Tensor(add_1713, 0.95);  add_1713 = None
        div_474 = torch.ops.aten.div.Tensor(div_12, clamp_min_30);  div_12 = None
        neg_173 = torch.ops.aten.neg.default(add_1723)
        mul_2228 = torch.ops.aten.mul.Tensor(neg_173, div_474);  neg_173 = div_474 = None
        div_475 = torch.ops.aten.div.Tensor(add_1723, clamp_min_30);  add_1723 = clamp_min_30 = None
        add_1724 = torch.ops.aten.add.Tensor(add_1716, mul_2228);  add_1716 = mul_2228 = None
        slice_scatter_3637 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2226, 1, 6, 7);  mul_2226 = None
        add_1725 = torch.ops.aten.add.Tensor(add_1704, slice_scatter_3637);  add_1704 = slice_scatter_3637 = None
        slice_scatter_3640 = torch.ops.aten.slice_scatter.default(full_default_17, div_475, 1, 6, 7);  div_475 = None
        add_1726 = torch.ops.aten.add.Tensor(add_1705, slice_scatter_3640);  add_1705 = slice_scatter_3640 = None
        ge_289 = torch.ops.aten.ge.Scalar(exp_11, 1e-06)
        where_289 = torch.ops.aten.where.self(ge_289, add_1724, full_default_9);  ge_289 = add_1724 = None
        mul_2229 = torch.ops.aten.mul.Tensor(where_289, exp_11);  where_289 = None
        add_1727 = torch.ops.aten.add.Tensor(where_286, mul_2229);  where_286 = mul_2229 = None
        slice_14360 = torch.ops.aten.slice.Tensor(slice_scatter_3610, 1, 5, 6)
        clone_522 = torch.ops.aten.clone.default(slice_14360, memory_format = torch.contiguous_format)
        copy_1621 = torch.ops.aten.copy.default(slice_14360, full_default);  slice_14360 = None
        slice_scatter_3643 = torch.ops.aten.slice_scatter.default(slice_scatter_3610, copy_1621, 1, 5, 6);  slice_scatter_3610 = copy_1621 = None
        add_1728 = torch.ops.aten.add.Tensor(mul_2227, clone_522);  mul_2227 = clone_522 = None
        slice_14371 = torch.ops.aten.slice.Tensor(slice_scatter_3613, 1, 5, 6)
        clone_523 = torch.ops.aten.clone.default(slice_14371, memory_format = torch.contiguous_format)
        copy_1623 = torch.ops.aten.copy.default(slice_14371, full_default);  slice_14371 = None
        slice_scatter_3646 = torch.ops.aten.slice_scatter.default(slice_scatter_3613, copy_1623, 1, 5, 6);  slice_scatter_3613 = copy_1623 = None
        add_1729 = torch.ops.aten.add.Tensor(mul_2223, clone_523);  mul_2223 = clone_523 = None
        slice_14382 = torch.ops.aten.slice.Tensor(slice_scatter_3616, 1, 5, 6)
        clone_524 = torch.ops.aten.clone.default(slice_14382, memory_format = torch.contiguous_format)
        copy_1625 = torch.ops.aten.copy.default(slice_14382, full_default);  slice_14382 = None
        slice_scatter_3649 = torch.ops.aten.slice_scatter.default(slice_scatter_3616, copy_1625, 1, 5, 6);  slice_scatter_3616 = copy_1625 = None
        add_1730 = torch.ops.aten.add.Tensor(mul_2225, clone_524);  mul_2225 = clone_524 = None
        slice_14393 = torch.ops.aten.slice.Tensor(slice_scatter_3619, 1, 5, 6)
        clone_525 = torch.ops.aten.clone.default(slice_14393, memory_format = torch.contiguous_format)
        copy_1627 = torch.ops.aten.copy.default(slice_14393, full_default);  slice_14393 = None
        slice_scatter_3652 = torch.ops.aten.slice_scatter.default(slice_scatter_3619, copy_1627, 1, 5, 6);  slice_scatter_3619 = copy_1627 = None
        add_1731 = torch.ops.aten.add.Tensor(add_1715, clone_525);  add_1715 = clone_525 = None
        slice_14404 = torch.ops.aten.slice.Tensor(slice_scatter_3622, 1, 5, 6)
        clone_526 = torch.ops.aten.clone.default(slice_14404, memory_format = torch.contiguous_format)
        copy_1629 = torch.ops.aten.copy.default(slice_14404, full_default);  slice_14404 = None
        slice_scatter_3655 = torch.ops.aten.slice_scatter.default(slice_scatter_3622, copy_1629, 1, 5, 6);  slice_scatter_3622 = copy_1629 = None
        slice_14415 = torch.ops.aten.slice.Tensor(slice_scatter_3625, 1, 5, 6)
        clone_527 = torch.ops.aten.clone.default(slice_14415, memory_format = torch.contiguous_format)
        copy_1631 = torch.ops.aten.copy.default(slice_14415, full_default);  slice_14415 = None
        slice_scatter_3658 = torch.ops.aten.slice_scatter.default(slice_scatter_3625, copy_1631, 1, 5, 6);  slice_scatter_3625 = copy_1631 = None
        slice_14426 = torch.ops.aten.slice.Tensor(slice_scatter_3628, 1, 5, 6)
        clone_528 = torch.ops.aten.clone.default(slice_14426, memory_format = torch.contiguous_format)
        copy_1633 = torch.ops.aten.copy.default(slice_14426, full_default);  slice_14426 = None
        slice_scatter_3661 = torch.ops.aten.slice_scatter.default(slice_scatter_3628, copy_1633, 1, 5, 6);  slice_scatter_3628 = copy_1633 = None
        slice_14437 = torch.ops.aten.slice.Tensor(slice_scatter_3631, 1, 5, 6)
        clone_529 = torch.ops.aten.clone.default(slice_14437, memory_format = torch.contiguous_format)
        copy_1635 = torch.ops.aten.copy.default(slice_14437, full_default);  slice_14437 = None
        slice_scatter_3664 = torch.ops.aten.slice_scatter.default(slice_scatter_3631, copy_1635, 1, 5, 6);  slice_scatter_3631 = copy_1635 = None
        slice_14448 = torch.ops.aten.slice.Tensor(slice_scatter_3634, 1, 5, 6)
        clone_530 = torch.ops.aten.clone.default(slice_14448, memory_format = torch.contiguous_format)
        copy_1637 = torch.ops.aten.copy.default(slice_14448, full_default);  slice_14448 = None
        slice_scatter_3667 = torch.ops.aten.slice_scatter.default(slice_scatter_3634, copy_1637, 1, 5, 6);  slice_scatter_3634 = copy_1637 = None
        add_46 = torch.ops.aten.add.Tensor(add_45, clamp_min_25)
        clamp_min_27 = torch.ops.aten.clamp_min.default(add_46, 1e-06)
        div_11 = torch.ops.aten.div.Tensor(add_45, clamp_min_27)
        sub_23 = torch.ops.aten.sub.Tensor(1.0, div_11)
        mul_83 = torch.ops.aten.mul.Tensor(sub_23, add_45)
        ge_290 = torch.ops.aten.ge.Scalar(mul_83, 1e-06);  mul_83 = None
        where_290 = torch.ops.aten.where.self(ge_290, add_1731, full_default_9);  ge_290 = add_1731 = None
        mul_2230 = torch.ops.aten.mul.Tensor(where_290, sub_23);  sub_23 = None
        mul_2231 = torch.ops.aten.mul.Tensor(where_290, add_45);  where_290 = add_45 = None
        neg_174 = torch.ops.aten.neg.default(mul_2231);  mul_2231 = None
        add_1732 = torch.ops.aten.add.Tensor(clone_530, neg_174);  clone_530 = neg_174 = None
        mul_2232 = torch.ops.aten.mul.Tensor(clone_526, exp_11);  clone_526 = exp_11 = None
        add_1733 = torch.ops.aten.add.Tensor(add_1727, mul_2232);  add_1727 = mul_2232 = None
        where_291 = torch.ops.aten.where.self(logical_and_58, add_1733, full_default_9);  logical_and_58 = add_1733 = None
        mul_2233 = torch.ops.aten.mul.Tensor(where_291, 0.02)
        slice_656 = torch.ops.aten.slice.Tensor(primals_4, 1, 5, 6)
        mul_80 = torch.ops.aten.mul.Tensor(add_40, slice_656);  add_40 = None
        mul_2234 = torch.ops.aten.mul.Tensor(mul_2233, mul_80);  mul_80 = None
        sub_20 = torch.ops.aten.sub.Tensor(div_10, 1.0)
        mul_2235 = torch.ops.aten.mul.Tensor(mul_2233, sub_20);  mul_2233 = None
        mul_2236 = torch.ops.aten.mul.Tensor(mul_2235, slice_656);  mul_2235 = slice_656 = None
        add_1734 = torch.ops.aten.add.Tensor(add_1728, mul_2236);  add_1728 = mul_2236 = None
        div_477 = torch.ops.aten.div.Tensor(div_11, clamp_min_27);  div_11 = None
        neg_175 = torch.ops.aten.neg.default(add_1732)
        mul_2237 = torch.ops.aten.mul.Tensor(neg_175, div_477);  neg_175 = div_477 = None
        div_478 = torch.ops.aten.div.Tensor(add_1732, clamp_min_27);  add_1732 = clamp_min_27 = None
        add_1735 = torch.ops.aten.add.Tensor(mul_2230, div_478);  mul_2230 = div_478 = None
        ge_292 = torch.ops.aten.ge.Scalar(add_46, 1e-06);  add_46 = None
        where_292 = torch.ops.aten.where.self(ge_292, mul_2237, full_default_9);  ge_292 = mul_2237 = None
        add_1736 = torch.ops.aten.add.Tensor(add_1735, where_292);  add_1735 = None
        add_1737 = torch.ops.aten.add.Tensor(clone_527, where_292);  clone_527 = where_292 = None
        mul_2238 = torch.ops.aten.mul.Tensor(add_1736, 0.25)
        add_1738 = torch.ops.aten.add.Tensor(clone_528, mul_2238);  clone_528 = mul_2238 = None
        sub_314 = torch.ops.aten.sub.Tensor(1, sigmoid_5)
        mul_2239 = torch.ops.aten.mul.Tensor(sigmoid_5, sub_314);  sigmoid_5 = sub_314 = None
        mul_2240 = torch.ops.aten.mul.Tensor(add_1738, mul_2239);  add_1738 = mul_2239 = None
        mul_2241 = torch.ops.aten.mul.Tensor(mul_2240, 2.0)
        add_1739 = torch.ops.aten.add.Tensor(add_1729, mul_2241);  add_1729 = mul_2241 = None
        mul_2242 = torch.ops.aten.mul.Tensor(mul_2240, 4.0);  mul_2240 = None
        add_1740 = torch.ops.aten.add.Tensor(add_1730, mul_2242);  add_1730 = mul_2242 = None
        where_293 = torch.ops.aten.where.self(ge_293, add_1739, full_default_9);  ge_293 = add_1739 = None
        mul_2243 = torch.ops.aten.mul.Tensor(where_293, 0.05)
        mul_2244 = torch.ops.aten.mul.Tensor(mul_2243, sub_20);  mul_2243 = sub_20 = None
        add_1741 = torch.ops.aten.add.Tensor(mul_2234, mul_2244);  mul_2234 = None
        add_1742 = torch.ops.aten.add.Tensor(add_1741, mul_2244);  add_1741 = mul_2244 = None
        mul_2246 = torch.ops.aten.mul.Tensor(where_293, 0.95);  where_293 = None
        add_1743 = torch.ops.aten.add.Tensor(clone_529, add_1742);  clone_529 = add_1742 = None
        mul_2247 = torch.ops.aten.mul.Tensor(add_1740, 0.05)
        add_1744 = torch.ops.aten.add.Tensor(add_1743, mul_2247);  add_1743 = mul_2247 = None
        mul_2248 = torch.ops.aten.mul.Tensor(add_1740, 0.95);  add_1740 = None
        convert_element_type_58 = torch.ops.prims.convert_element_type.default(add_1734, torch.bfloat16)
        mul_2249 = torch.ops.aten.mul.Tensor(convert_element_type_58, 0.05);  convert_element_type_58 = None
        mul_2250 = torch.ops.aten.mul.Tensor(add_1734, 0.95);  add_1734 = None
        div_480 = torch.ops.aten.div.Tensor(div_10, clamp_min_25);  div_10 = None
        neg_176 = torch.ops.aten.neg.default(add_1744)
        mul_2251 = torch.ops.aten.mul.Tensor(neg_176, div_480);  neg_176 = div_480 = None
        div_481 = torch.ops.aten.div.Tensor(add_1744, clamp_min_25);  add_1744 = clamp_min_25 = None
        add_1745 = torch.ops.aten.add.Tensor(add_1737, mul_2251);  add_1737 = mul_2251 = None
        slice_scatter_3670 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2249, 1, 5, 6);  mul_2249 = None
        add_1746 = torch.ops.aten.add.Tensor(add_1725, slice_scatter_3670);  add_1725 = slice_scatter_3670 = None
        slice_scatter_3673 = torch.ops.aten.slice_scatter.default(full_default_17, div_481, 1, 5, 6);  div_481 = None
        add_1747 = torch.ops.aten.add.Tensor(add_1726, slice_scatter_3673);  add_1726 = slice_scatter_3673 = None
        ge_294 = torch.ops.aten.ge.Scalar(exp_9, 1e-06)
        where_294 = torch.ops.aten.where.self(ge_294, add_1745, full_default_9);  ge_294 = add_1745 = None
        mul_2252 = torch.ops.aten.mul.Tensor(where_294, exp_9);  where_294 = None
        add_1748 = torch.ops.aten.add.Tensor(where_291, mul_2252);  where_291 = mul_2252 = None
        slice_14459 = torch.ops.aten.slice.Tensor(slice_scatter_3643, 1, 4, 5)
        clone_531 = torch.ops.aten.clone.default(slice_14459, memory_format = torch.contiguous_format)
        copy_1639 = torch.ops.aten.copy.default(slice_14459, full_default);  slice_14459 = None
        slice_scatter_3676 = torch.ops.aten.slice_scatter.default(slice_scatter_3643, copy_1639, 1, 4, 5);  slice_scatter_3643 = copy_1639 = None
        add_1749 = torch.ops.aten.add.Tensor(mul_2250, clone_531);  mul_2250 = clone_531 = None
        slice_14470 = torch.ops.aten.slice.Tensor(slice_scatter_3646, 1, 4, 5)
        clone_532 = torch.ops.aten.clone.default(slice_14470, memory_format = torch.contiguous_format)
        copy_1641 = torch.ops.aten.copy.default(slice_14470, full_default);  slice_14470 = None
        slice_scatter_3679 = torch.ops.aten.slice_scatter.default(slice_scatter_3646, copy_1641, 1, 4, 5);  slice_scatter_3646 = copy_1641 = None
        add_1750 = torch.ops.aten.add.Tensor(mul_2246, clone_532);  mul_2246 = clone_532 = None
        slice_14481 = torch.ops.aten.slice.Tensor(slice_scatter_3649, 1, 4, 5)
        clone_533 = torch.ops.aten.clone.default(slice_14481, memory_format = torch.contiguous_format)
        copy_1643 = torch.ops.aten.copy.default(slice_14481, full_default);  slice_14481 = None
        slice_scatter_3682 = torch.ops.aten.slice_scatter.default(slice_scatter_3649, copy_1643, 1, 4, 5);  slice_scatter_3649 = copy_1643 = None
        add_1751 = torch.ops.aten.add.Tensor(mul_2248, clone_533);  mul_2248 = clone_533 = None
        slice_14492 = torch.ops.aten.slice.Tensor(slice_scatter_3652, 1, 4, 5)
        clone_534 = torch.ops.aten.clone.default(slice_14492, memory_format = torch.contiguous_format)
        copy_1645 = torch.ops.aten.copy.default(slice_14492, full_default);  slice_14492 = None
        slice_scatter_3685 = torch.ops.aten.slice_scatter.default(slice_scatter_3652, copy_1645, 1, 4, 5);  slice_scatter_3652 = copy_1645 = None
        add_1752 = torch.ops.aten.add.Tensor(add_1736, clone_534);  add_1736 = clone_534 = None
        slice_14503 = torch.ops.aten.slice.Tensor(slice_scatter_3655, 1, 4, 5)
        clone_535 = torch.ops.aten.clone.default(slice_14503, memory_format = torch.contiguous_format)
        copy_1647 = torch.ops.aten.copy.default(slice_14503, full_default);  slice_14503 = None
        slice_scatter_3688 = torch.ops.aten.slice_scatter.default(slice_scatter_3655, copy_1647, 1, 4, 5);  slice_scatter_3655 = copy_1647 = None
        slice_14514 = torch.ops.aten.slice.Tensor(slice_scatter_3658, 1, 4, 5)
        clone_536 = torch.ops.aten.clone.default(slice_14514, memory_format = torch.contiguous_format)
        copy_1649 = torch.ops.aten.copy.default(slice_14514, full_default);  slice_14514 = None
        slice_scatter_3691 = torch.ops.aten.slice_scatter.default(slice_scatter_3658, copy_1649, 1, 4, 5);  slice_scatter_3658 = copy_1649 = None
        slice_14525 = torch.ops.aten.slice.Tensor(slice_scatter_3661, 1, 4, 5)
        clone_537 = torch.ops.aten.clone.default(slice_14525, memory_format = torch.contiguous_format)
        copy_1651 = torch.ops.aten.copy.default(slice_14525, full_default);  slice_14525 = None
        slice_scatter_3694 = torch.ops.aten.slice_scatter.default(slice_scatter_3661, copy_1651, 1, 4, 5);  slice_scatter_3661 = copy_1651 = None
        slice_14536 = torch.ops.aten.slice.Tensor(slice_scatter_3664, 1, 4, 5)
        clone_538 = torch.ops.aten.clone.default(slice_14536, memory_format = torch.contiguous_format)
        copy_1653 = torch.ops.aten.copy.default(slice_14536, full_default);  slice_14536 = None
        slice_scatter_3697 = torch.ops.aten.slice_scatter.default(slice_scatter_3664, copy_1653, 1, 4, 5);  slice_scatter_3664 = copy_1653 = None
        slice_14547 = torch.ops.aten.slice.Tensor(slice_scatter_3667, 1, 4, 5)
        clone_539 = torch.ops.aten.clone.default(slice_14547, memory_format = torch.contiguous_format)
        copy_1655 = torch.ops.aten.copy.default(slice_14547, full_default);  slice_14547 = None
        slice_scatter_3700 = torch.ops.aten.slice_scatter.default(slice_scatter_3667, copy_1655, 1, 4, 5);  slice_scatter_3667 = copy_1655 = None
        add_38 = torch.ops.aten.add.Tensor(add_37, clamp_min_20)
        clamp_min_22 = torch.ops.aten.clamp_min.default(add_38, 1e-06)
        div_9 = torch.ops.aten.div.Tensor(add_37, clamp_min_22)
        sub_19 = torch.ops.aten.sub.Tensor(1.0, div_9)
        mul_69 = torch.ops.aten.mul.Tensor(sub_19, add_37)
        ge_295 = torch.ops.aten.ge.Scalar(mul_69, 1e-06);  mul_69 = None
        where_295 = torch.ops.aten.where.self(ge_295, add_1752, full_default_9);  ge_295 = add_1752 = None
        mul_2253 = torch.ops.aten.mul.Tensor(where_295, sub_19);  sub_19 = None
        mul_2254 = torch.ops.aten.mul.Tensor(where_295, add_37);  where_295 = add_37 = None
        neg_177 = torch.ops.aten.neg.default(mul_2254);  mul_2254 = None
        add_1753 = torch.ops.aten.add.Tensor(clone_539, neg_177);  clone_539 = neg_177 = None
        mul_2255 = torch.ops.aten.mul.Tensor(clone_535, exp_9);  clone_535 = exp_9 = None
        add_1754 = torch.ops.aten.add.Tensor(add_1748, mul_2255);  add_1748 = mul_2255 = None
        where_296 = torch.ops.aten.where.self(logical_and_59, add_1754, full_default_9);  logical_and_59 = add_1754 = None
        mul_2256 = torch.ops.aten.mul.Tensor(where_296, 0.02)
        slice_521 = torch.ops.aten.slice.Tensor(primals_4, 1, 4, 5)
        mul_66 = torch.ops.aten.mul.Tensor(add_32, slice_521);  add_32 = None
        mul_2257 = torch.ops.aten.mul.Tensor(mul_2256, mul_66);  mul_66 = None
        sub_16 = torch.ops.aten.sub.Tensor(div_8, 1.0)
        mul_2258 = torch.ops.aten.mul.Tensor(mul_2256, sub_16);  mul_2256 = None
        mul_2259 = torch.ops.aten.mul.Tensor(mul_2258, slice_521);  mul_2258 = slice_521 = None
        add_1755 = torch.ops.aten.add.Tensor(add_1749, mul_2259);  add_1749 = mul_2259 = None
        div_483 = torch.ops.aten.div.Tensor(div_9, clamp_min_22);  div_9 = None
        neg_178 = torch.ops.aten.neg.default(add_1753)
        mul_2260 = torch.ops.aten.mul.Tensor(neg_178, div_483);  neg_178 = div_483 = None
        div_484 = torch.ops.aten.div.Tensor(add_1753, clamp_min_22);  add_1753 = clamp_min_22 = None
        add_1756 = torch.ops.aten.add.Tensor(mul_2253, div_484);  mul_2253 = div_484 = None
        ge_297 = torch.ops.aten.ge.Scalar(add_38, 1e-06);  add_38 = None
        where_297 = torch.ops.aten.where.self(ge_297, mul_2260, full_default_9);  ge_297 = mul_2260 = None
        add_1757 = torch.ops.aten.add.Tensor(add_1756, where_297);  add_1756 = None
        add_1758 = torch.ops.aten.add.Tensor(clone_536, where_297);  clone_536 = where_297 = None
        mul_2261 = torch.ops.aten.mul.Tensor(add_1757, 0.25)
        add_1759 = torch.ops.aten.add.Tensor(clone_537, mul_2261);  clone_537 = mul_2261 = None
        sub_315 = torch.ops.aten.sub.Tensor(1, sigmoid_4)
        mul_2262 = torch.ops.aten.mul.Tensor(sigmoid_4, sub_315);  sigmoid_4 = sub_315 = None
        mul_2263 = torch.ops.aten.mul.Tensor(add_1759, mul_2262);  add_1759 = mul_2262 = None
        mul_2264 = torch.ops.aten.mul.Tensor(mul_2263, 2.0)
        add_1760 = torch.ops.aten.add.Tensor(add_1750, mul_2264);  add_1750 = mul_2264 = None
        mul_2265 = torch.ops.aten.mul.Tensor(mul_2263, 4.0);  mul_2263 = None
        add_1761 = torch.ops.aten.add.Tensor(add_1751, mul_2265);  add_1751 = mul_2265 = None
        where_298 = torch.ops.aten.where.self(ge_298, add_1760, full_default_9);  ge_298 = add_1760 = None
        mul_2266 = torch.ops.aten.mul.Tensor(where_298, 0.05)
        mul_2267 = torch.ops.aten.mul.Tensor(mul_2266, sub_16);  mul_2266 = sub_16 = None
        add_1762 = torch.ops.aten.add.Tensor(mul_2257, mul_2267);  mul_2257 = None
        add_1763 = torch.ops.aten.add.Tensor(add_1762, mul_2267);  add_1762 = mul_2267 = None
        mul_2269 = torch.ops.aten.mul.Tensor(where_298, 0.95);  where_298 = None
        add_1764 = torch.ops.aten.add.Tensor(clone_538, add_1763);  clone_538 = add_1763 = None
        mul_2270 = torch.ops.aten.mul.Tensor(add_1761, 0.05)
        add_1765 = torch.ops.aten.add.Tensor(add_1764, mul_2270);  add_1764 = mul_2270 = None
        mul_2271 = torch.ops.aten.mul.Tensor(add_1761, 0.95);  add_1761 = None
        convert_element_type_59 = torch.ops.prims.convert_element_type.default(add_1755, torch.bfloat16)
        mul_2272 = torch.ops.aten.mul.Tensor(convert_element_type_59, 0.05);  convert_element_type_59 = None
        mul_2273 = torch.ops.aten.mul.Tensor(add_1755, 0.95);  add_1755 = None
        div_486 = torch.ops.aten.div.Tensor(div_8, clamp_min_20);  div_8 = None
        neg_179 = torch.ops.aten.neg.default(add_1765)
        mul_2274 = torch.ops.aten.mul.Tensor(neg_179, div_486);  neg_179 = div_486 = None
        div_487 = torch.ops.aten.div.Tensor(add_1765, clamp_min_20);  add_1765 = clamp_min_20 = None
        add_1766 = torch.ops.aten.add.Tensor(add_1758, mul_2274);  add_1758 = mul_2274 = None
        slice_scatter_3703 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2272, 1, 4, 5);  mul_2272 = None
        add_1767 = torch.ops.aten.add.Tensor(add_1746, slice_scatter_3703);  add_1746 = slice_scatter_3703 = None
        slice_scatter_3706 = torch.ops.aten.slice_scatter.default(full_default_17, div_487, 1, 4, 5);  div_487 = None
        add_1768 = torch.ops.aten.add.Tensor(add_1747, slice_scatter_3706);  add_1747 = slice_scatter_3706 = None
        ge_299 = torch.ops.aten.ge.Scalar(exp_7, 1e-06)
        where_299 = torch.ops.aten.where.self(ge_299, add_1766, full_default_9);  ge_299 = add_1766 = None
        mul_2275 = torch.ops.aten.mul.Tensor(where_299, exp_7);  where_299 = None
        add_1769 = torch.ops.aten.add.Tensor(where_296, mul_2275);  where_296 = mul_2275 = None
        slice_14558 = torch.ops.aten.slice.Tensor(slice_scatter_3676, 1, 3, 4)
        clone_540 = torch.ops.aten.clone.default(slice_14558, memory_format = torch.contiguous_format)
        copy_1657 = torch.ops.aten.copy.default(slice_14558, full_default);  slice_14558 = None
        slice_scatter_3709 = torch.ops.aten.slice_scatter.default(slice_scatter_3676, copy_1657, 1, 3, 4);  slice_scatter_3676 = copy_1657 = None
        add_1770 = torch.ops.aten.add.Tensor(mul_2273, clone_540);  mul_2273 = clone_540 = None
        slice_14569 = torch.ops.aten.slice.Tensor(slice_scatter_3679, 1, 3, 4)
        clone_541 = torch.ops.aten.clone.default(slice_14569, memory_format = torch.contiguous_format)
        copy_1659 = torch.ops.aten.copy.default(slice_14569, full_default);  slice_14569 = None
        slice_scatter_3712 = torch.ops.aten.slice_scatter.default(slice_scatter_3679, copy_1659, 1, 3, 4);  slice_scatter_3679 = copy_1659 = None
        add_1771 = torch.ops.aten.add.Tensor(mul_2269, clone_541);  mul_2269 = clone_541 = None
        slice_14580 = torch.ops.aten.slice.Tensor(slice_scatter_3682, 1, 3, 4)
        clone_542 = torch.ops.aten.clone.default(slice_14580, memory_format = torch.contiguous_format)
        copy_1661 = torch.ops.aten.copy.default(slice_14580, full_default);  slice_14580 = None
        slice_scatter_3715 = torch.ops.aten.slice_scatter.default(slice_scatter_3682, copy_1661, 1, 3, 4);  slice_scatter_3682 = copy_1661 = None
        add_1772 = torch.ops.aten.add.Tensor(mul_2271, clone_542);  mul_2271 = clone_542 = None
        slice_14591 = torch.ops.aten.slice.Tensor(slice_scatter_3685, 1, 3, 4)
        clone_543 = torch.ops.aten.clone.default(slice_14591, memory_format = torch.contiguous_format)
        copy_1663 = torch.ops.aten.copy.default(slice_14591, full_default);  slice_14591 = None
        slice_scatter_3718 = torch.ops.aten.slice_scatter.default(slice_scatter_3685, copy_1663, 1, 3, 4);  slice_scatter_3685 = copy_1663 = None
        add_1773 = torch.ops.aten.add.Tensor(add_1757, clone_543);  add_1757 = clone_543 = None
        slice_14602 = torch.ops.aten.slice.Tensor(slice_scatter_3688, 1, 3, 4)
        clone_544 = torch.ops.aten.clone.default(slice_14602, memory_format = torch.contiguous_format)
        copy_1665 = torch.ops.aten.copy.default(slice_14602, full_default);  slice_14602 = None
        slice_scatter_3721 = torch.ops.aten.slice_scatter.default(slice_scatter_3688, copy_1665, 1, 3, 4);  slice_scatter_3688 = copy_1665 = None
        slice_14613 = torch.ops.aten.slice.Tensor(slice_scatter_3691, 1, 3, 4)
        clone_545 = torch.ops.aten.clone.default(slice_14613, memory_format = torch.contiguous_format)
        copy_1667 = torch.ops.aten.copy.default(slice_14613, full_default);  slice_14613 = None
        slice_scatter_3724 = torch.ops.aten.slice_scatter.default(slice_scatter_3691, copy_1667, 1, 3, 4);  slice_scatter_3691 = copy_1667 = None
        slice_14624 = torch.ops.aten.slice.Tensor(slice_scatter_3694, 1, 3, 4)
        clone_546 = torch.ops.aten.clone.default(slice_14624, memory_format = torch.contiguous_format)
        copy_1669 = torch.ops.aten.copy.default(slice_14624, full_default);  slice_14624 = None
        slice_scatter_3727 = torch.ops.aten.slice_scatter.default(slice_scatter_3694, copy_1669, 1, 3, 4);  slice_scatter_3694 = copy_1669 = None
        slice_14635 = torch.ops.aten.slice.Tensor(slice_scatter_3697, 1, 3, 4)
        clone_547 = torch.ops.aten.clone.default(slice_14635, memory_format = torch.contiguous_format)
        copy_1671 = torch.ops.aten.copy.default(slice_14635, full_default);  slice_14635 = None
        slice_scatter_3730 = torch.ops.aten.slice_scatter.default(slice_scatter_3697, copy_1671, 1, 3, 4);  slice_scatter_3697 = copy_1671 = None
        slice_14646 = torch.ops.aten.slice.Tensor(slice_scatter_3700, 1, 3, 4)
        clone_548 = torch.ops.aten.clone.default(slice_14646, memory_format = torch.contiguous_format)
        copy_1673 = torch.ops.aten.copy.default(slice_14646, full_default);  slice_14646 = None
        slice_scatter_3733 = torch.ops.aten.slice_scatter.default(slice_scatter_3700, copy_1673, 1, 3, 4);  slice_scatter_3700 = copy_1673 = None
        add_30 = torch.ops.aten.add.Tensor(add_29, clamp_min_15)
        clamp_min_17 = torch.ops.aten.clamp_min.default(add_30, 1e-06)
        div_7 = torch.ops.aten.div.Tensor(add_29, clamp_min_17)
        sub_15 = torch.ops.aten.sub.Tensor(1.0, div_7)
        mul_55 = torch.ops.aten.mul.Tensor(sub_15, add_29)
        ge_300 = torch.ops.aten.ge.Scalar(mul_55, 1e-06);  mul_55 = None
        where_300 = torch.ops.aten.where.self(ge_300, add_1773, full_default_9);  ge_300 = add_1773 = None
        mul_2276 = torch.ops.aten.mul.Tensor(where_300, sub_15);  sub_15 = None
        mul_2277 = torch.ops.aten.mul.Tensor(where_300, add_29);  where_300 = add_29 = None
        neg_180 = torch.ops.aten.neg.default(mul_2277);  mul_2277 = None
        add_1774 = torch.ops.aten.add.Tensor(clone_548, neg_180);  clone_548 = neg_180 = None
        mul_2278 = torch.ops.aten.mul.Tensor(clone_544, exp_7);  clone_544 = exp_7 = None
        add_1775 = torch.ops.aten.add.Tensor(add_1769, mul_2278);  add_1769 = mul_2278 = None
        where_301 = torch.ops.aten.where.self(logical_and_60, add_1775, full_default_9);  logical_and_60 = add_1775 = None
        mul_2279 = torch.ops.aten.mul.Tensor(where_301, 0.02)
        slice_386 = torch.ops.aten.slice.Tensor(primals_4, 1, 3, 4)
        mul_52 = torch.ops.aten.mul.Tensor(add_24, slice_386);  add_24 = None
        mul_2280 = torch.ops.aten.mul.Tensor(mul_2279, mul_52);  mul_52 = None
        sub_12 = torch.ops.aten.sub.Tensor(div_6, 1.0)
        mul_2281 = torch.ops.aten.mul.Tensor(mul_2279, sub_12);  mul_2279 = None
        mul_2282 = torch.ops.aten.mul.Tensor(mul_2281, slice_386);  mul_2281 = slice_386 = None
        add_1776 = torch.ops.aten.add.Tensor(add_1770, mul_2282);  add_1770 = mul_2282 = None
        div_489 = torch.ops.aten.div.Tensor(div_7, clamp_min_17);  div_7 = None
        neg_181 = torch.ops.aten.neg.default(add_1774)
        mul_2283 = torch.ops.aten.mul.Tensor(neg_181, div_489);  neg_181 = div_489 = None
        div_490 = torch.ops.aten.div.Tensor(add_1774, clamp_min_17);  add_1774 = clamp_min_17 = None
        add_1777 = torch.ops.aten.add.Tensor(mul_2276, div_490);  mul_2276 = div_490 = None
        ge_302 = torch.ops.aten.ge.Scalar(add_30, 1e-06);  add_30 = None
        where_302 = torch.ops.aten.where.self(ge_302, mul_2283, full_default_9);  ge_302 = mul_2283 = None
        add_1778 = torch.ops.aten.add.Tensor(add_1777, where_302);  add_1777 = None
        add_1779 = torch.ops.aten.add.Tensor(clone_545, where_302);  clone_545 = where_302 = None
        mul_2284 = torch.ops.aten.mul.Tensor(add_1778, 0.25)
        add_1780 = torch.ops.aten.add.Tensor(clone_546, mul_2284);  clone_546 = mul_2284 = None
        sub_316 = torch.ops.aten.sub.Tensor(1, sigmoid_3)
        mul_2285 = torch.ops.aten.mul.Tensor(sigmoid_3, sub_316);  sigmoid_3 = sub_316 = None
        mul_2286 = torch.ops.aten.mul.Tensor(add_1780, mul_2285);  add_1780 = mul_2285 = None
        mul_2287 = torch.ops.aten.mul.Tensor(mul_2286, 2.0)
        add_1781 = torch.ops.aten.add.Tensor(add_1771, mul_2287);  add_1771 = mul_2287 = None
        mul_2288 = torch.ops.aten.mul.Tensor(mul_2286, 4.0);  mul_2286 = None
        add_1782 = torch.ops.aten.add.Tensor(add_1772, mul_2288);  add_1772 = mul_2288 = None
        where_303 = torch.ops.aten.where.self(ge_303, add_1781, full_default_9);  ge_303 = add_1781 = None
        mul_2289 = torch.ops.aten.mul.Tensor(where_303, 0.05)
        mul_2290 = torch.ops.aten.mul.Tensor(mul_2289, sub_12);  mul_2289 = sub_12 = None
        add_1783 = torch.ops.aten.add.Tensor(mul_2280, mul_2290);  mul_2280 = None
        add_1784 = torch.ops.aten.add.Tensor(add_1783, mul_2290);  add_1783 = mul_2290 = None
        mul_2292 = torch.ops.aten.mul.Tensor(where_303, 0.95);  where_303 = None
        add_1785 = torch.ops.aten.add.Tensor(clone_547, add_1784);  clone_547 = add_1784 = None
        mul_2293 = torch.ops.aten.mul.Tensor(add_1782, 0.05)
        add_1786 = torch.ops.aten.add.Tensor(add_1785, mul_2293);  add_1785 = mul_2293 = None
        mul_2294 = torch.ops.aten.mul.Tensor(add_1782, 0.95);  add_1782 = None
        convert_element_type_60 = torch.ops.prims.convert_element_type.default(add_1776, torch.bfloat16)
        mul_2295 = torch.ops.aten.mul.Tensor(convert_element_type_60, 0.05);  convert_element_type_60 = None
        mul_2296 = torch.ops.aten.mul.Tensor(add_1776, 0.95);  add_1776 = None
        div_492 = torch.ops.aten.div.Tensor(div_6, clamp_min_15);  div_6 = None
        neg_182 = torch.ops.aten.neg.default(add_1786)
        mul_2297 = torch.ops.aten.mul.Tensor(neg_182, div_492);  neg_182 = div_492 = None
        div_493 = torch.ops.aten.div.Tensor(add_1786, clamp_min_15);  add_1786 = clamp_min_15 = None
        add_1787 = torch.ops.aten.add.Tensor(add_1779, mul_2297);  add_1779 = mul_2297 = None
        slice_scatter_3736 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2295, 1, 3, 4);  mul_2295 = None
        add_1788 = torch.ops.aten.add.Tensor(add_1767, slice_scatter_3736);  add_1767 = slice_scatter_3736 = None
        slice_scatter_3739 = torch.ops.aten.slice_scatter.default(full_default_17, div_493, 1, 3, 4);  div_493 = None
        add_1789 = torch.ops.aten.add.Tensor(add_1768, slice_scatter_3739);  add_1768 = slice_scatter_3739 = None
        ge_304 = torch.ops.aten.ge.Scalar(exp_5, 1e-06)
        where_304 = torch.ops.aten.where.self(ge_304, add_1787, full_default_9);  ge_304 = add_1787 = None
        mul_2298 = torch.ops.aten.mul.Tensor(where_304, exp_5);  where_304 = None
        add_1790 = torch.ops.aten.add.Tensor(where_301, mul_2298);  where_301 = mul_2298 = None
        slice_14657 = torch.ops.aten.slice.Tensor(slice_scatter_3709, 1, 2, 3)
        clone_549 = torch.ops.aten.clone.default(slice_14657, memory_format = torch.contiguous_format)
        copy_1675 = torch.ops.aten.copy.default(slice_14657, full_default);  slice_14657 = None
        slice_scatter_3742 = torch.ops.aten.slice_scatter.default(slice_scatter_3709, copy_1675, 1, 2, 3);  slice_scatter_3709 = copy_1675 = None
        add_1791 = torch.ops.aten.add.Tensor(mul_2296, clone_549);  mul_2296 = clone_549 = None
        slice_14668 = torch.ops.aten.slice.Tensor(slice_scatter_3712, 1, 2, 3)
        clone_550 = torch.ops.aten.clone.default(slice_14668, memory_format = torch.contiguous_format)
        copy_1677 = torch.ops.aten.copy.default(slice_14668, full_default);  slice_14668 = None
        slice_scatter_3745 = torch.ops.aten.slice_scatter.default(slice_scatter_3712, copy_1677, 1, 2, 3);  slice_scatter_3712 = copy_1677 = None
        add_1792 = torch.ops.aten.add.Tensor(mul_2292, clone_550);  mul_2292 = clone_550 = None
        slice_14679 = torch.ops.aten.slice.Tensor(slice_scatter_3715, 1, 2, 3)
        clone_551 = torch.ops.aten.clone.default(slice_14679, memory_format = torch.contiguous_format)
        copy_1679 = torch.ops.aten.copy.default(slice_14679, full_default);  slice_14679 = None
        slice_scatter_3748 = torch.ops.aten.slice_scatter.default(slice_scatter_3715, copy_1679, 1, 2, 3);  slice_scatter_3715 = copy_1679 = None
        add_1793 = torch.ops.aten.add.Tensor(mul_2294, clone_551);  mul_2294 = clone_551 = None
        slice_14690 = torch.ops.aten.slice.Tensor(slice_scatter_3718, 1, 2, 3)
        clone_552 = torch.ops.aten.clone.default(slice_14690, memory_format = torch.contiguous_format)
        copy_1681 = torch.ops.aten.copy.default(slice_14690, full_default);  slice_14690 = None
        slice_scatter_3751 = torch.ops.aten.slice_scatter.default(slice_scatter_3718, copy_1681, 1, 2, 3);  slice_scatter_3718 = copy_1681 = None
        add_1794 = torch.ops.aten.add.Tensor(add_1778, clone_552);  add_1778 = clone_552 = None
        slice_14701 = torch.ops.aten.slice.Tensor(slice_scatter_3721, 1, 2, 3)
        clone_553 = torch.ops.aten.clone.default(slice_14701, memory_format = torch.contiguous_format)
        copy_1683 = torch.ops.aten.copy.default(slice_14701, full_default);  slice_14701 = None
        slice_scatter_3754 = torch.ops.aten.slice_scatter.default(slice_scatter_3721, copy_1683, 1, 2, 3);  slice_scatter_3721 = copy_1683 = None
        slice_14712 = torch.ops.aten.slice.Tensor(slice_scatter_3724, 1, 2, 3)
        clone_554 = torch.ops.aten.clone.default(slice_14712, memory_format = torch.contiguous_format)
        copy_1685 = torch.ops.aten.copy.default(slice_14712, full_default);  slice_14712 = None
        slice_scatter_3757 = torch.ops.aten.slice_scatter.default(slice_scatter_3724, copy_1685, 1, 2, 3);  slice_scatter_3724 = copy_1685 = None
        slice_14723 = torch.ops.aten.slice.Tensor(slice_scatter_3727, 1, 2, 3)
        clone_555 = torch.ops.aten.clone.default(slice_14723, memory_format = torch.contiguous_format)
        copy_1687 = torch.ops.aten.copy.default(slice_14723, full_default);  slice_14723 = None
        slice_scatter_3760 = torch.ops.aten.slice_scatter.default(slice_scatter_3727, copy_1687, 1, 2, 3);  slice_scatter_3727 = copy_1687 = None
        slice_14734 = torch.ops.aten.slice.Tensor(slice_scatter_3730, 1, 2, 3)
        clone_556 = torch.ops.aten.clone.default(slice_14734, memory_format = torch.contiguous_format)
        copy_1689 = torch.ops.aten.copy.default(slice_14734, full_default);  slice_14734 = None
        slice_scatter_3763 = torch.ops.aten.slice_scatter.default(slice_scatter_3730, copy_1689, 1, 2, 3);  slice_scatter_3730 = copy_1689 = None
        slice_14745 = torch.ops.aten.slice.Tensor(slice_scatter_3733, 1, 2, 3)
        clone_557 = torch.ops.aten.clone.default(slice_14745, memory_format = torch.contiguous_format)
        copy_1691 = torch.ops.aten.copy.default(slice_14745, full_default);  slice_14745 = None
        slice_scatter_3766 = torch.ops.aten.slice_scatter.default(slice_scatter_3733, copy_1691, 1, 2, 3);  slice_scatter_3733 = copy_1691 = None
        add_22 = torch.ops.aten.add.Tensor(add_21, clamp_min_10)
        clamp_min_12 = torch.ops.aten.clamp_min.default(add_22, 1e-06)
        div_5 = torch.ops.aten.div.Tensor(add_21, clamp_min_12)
        sub_11 = torch.ops.aten.sub.Tensor(1.0, div_5)
        mul_41 = torch.ops.aten.mul.Tensor(sub_11, add_21)
        ge_305 = torch.ops.aten.ge.Scalar(mul_41, 1e-06);  mul_41 = None
        where_305 = torch.ops.aten.where.self(ge_305, add_1794, full_default_9);  ge_305 = add_1794 = None
        mul_2299 = torch.ops.aten.mul.Tensor(where_305, sub_11);  sub_11 = None
        mul_2300 = torch.ops.aten.mul.Tensor(where_305, add_21);  where_305 = add_21 = None
        neg_183 = torch.ops.aten.neg.default(mul_2300);  mul_2300 = None
        add_1795 = torch.ops.aten.add.Tensor(clone_557, neg_183);  clone_557 = neg_183 = None
        mul_2301 = torch.ops.aten.mul.Tensor(clone_553, exp_5);  clone_553 = exp_5 = None
        add_1796 = torch.ops.aten.add.Tensor(add_1790, mul_2301);  add_1790 = mul_2301 = None
        where_306 = torch.ops.aten.where.self(logical_and_61, add_1796, full_default_9);  logical_and_61 = add_1796 = None
        mul_2302 = torch.ops.aten.mul.Tensor(where_306, 0.02)
        slice_251 = torch.ops.aten.slice.Tensor(primals_4, 1, 2, 3)
        mul_38 = torch.ops.aten.mul.Tensor(add_16, slice_251);  add_16 = None
        mul_2303 = torch.ops.aten.mul.Tensor(mul_2302, mul_38);  mul_38 = None
        sub_8 = torch.ops.aten.sub.Tensor(div_4, 1.0)
        mul_2304 = torch.ops.aten.mul.Tensor(mul_2302, sub_8);  mul_2302 = None
        mul_2305 = torch.ops.aten.mul.Tensor(mul_2304, slice_251);  mul_2304 = slice_251 = None
        add_1797 = torch.ops.aten.add.Tensor(add_1791, mul_2305);  add_1791 = mul_2305 = None
        div_495 = torch.ops.aten.div.Tensor(div_5, clamp_min_12);  div_5 = None
        neg_184 = torch.ops.aten.neg.default(add_1795)
        mul_2306 = torch.ops.aten.mul.Tensor(neg_184, div_495);  neg_184 = div_495 = None
        div_496 = torch.ops.aten.div.Tensor(add_1795, clamp_min_12);  add_1795 = clamp_min_12 = None
        add_1798 = torch.ops.aten.add.Tensor(mul_2299, div_496);  mul_2299 = div_496 = None
        ge_307 = torch.ops.aten.ge.Scalar(add_22, 1e-06);  add_22 = None
        where_307 = torch.ops.aten.where.self(ge_307, mul_2306, full_default_9);  ge_307 = mul_2306 = None
        add_1799 = torch.ops.aten.add.Tensor(add_1798, where_307);  add_1798 = None
        add_1800 = torch.ops.aten.add.Tensor(clone_554, where_307);  clone_554 = where_307 = None
        mul_2307 = torch.ops.aten.mul.Tensor(add_1799, 0.25)
        add_1801 = torch.ops.aten.add.Tensor(clone_555, mul_2307);  clone_555 = mul_2307 = None
        sub_317 = torch.ops.aten.sub.Tensor(1, sigmoid_2)
        mul_2308 = torch.ops.aten.mul.Tensor(sigmoid_2, sub_317);  sigmoid_2 = sub_317 = None
        mul_2309 = torch.ops.aten.mul.Tensor(add_1801, mul_2308);  add_1801 = mul_2308 = None
        mul_2310 = torch.ops.aten.mul.Tensor(mul_2309, 2.0)
        add_1802 = torch.ops.aten.add.Tensor(add_1792, mul_2310);  add_1792 = mul_2310 = None
        mul_2311 = torch.ops.aten.mul.Tensor(mul_2309, 4.0);  mul_2309 = None
        add_1803 = torch.ops.aten.add.Tensor(add_1793, mul_2311);  add_1793 = mul_2311 = None
        where_308 = torch.ops.aten.where.self(ge_308, add_1802, full_default_9);  ge_308 = add_1802 = None
        mul_2312 = torch.ops.aten.mul.Tensor(where_308, 0.05)
        mul_2313 = torch.ops.aten.mul.Tensor(mul_2312, sub_8);  mul_2312 = sub_8 = None
        add_1804 = torch.ops.aten.add.Tensor(mul_2303, mul_2313);  mul_2303 = None
        add_1805 = torch.ops.aten.add.Tensor(add_1804, mul_2313);  add_1804 = mul_2313 = None
        mul_2315 = torch.ops.aten.mul.Tensor(where_308, 0.95);  where_308 = None
        add_1806 = torch.ops.aten.add.Tensor(clone_556, add_1805);  clone_556 = add_1805 = None
        mul_2316 = torch.ops.aten.mul.Tensor(add_1803, 0.05)
        add_1807 = torch.ops.aten.add.Tensor(add_1806, mul_2316);  add_1806 = mul_2316 = None
        mul_2317 = torch.ops.aten.mul.Tensor(add_1803, 0.95);  add_1803 = None
        convert_element_type_61 = torch.ops.prims.convert_element_type.default(add_1797, torch.bfloat16)
        mul_2318 = torch.ops.aten.mul.Tensor(convert_element_type_61, 0.05);  convert_element_type_61 = None
        mul_2319 = torch.ops.aten.mul.Tensor(add_1797, 0.95);  add_1797 = None
        div_498 = torch.ops.aten.div.Tensor(div_4, clamp_min_10);  div_4 = None
        neg_185 = torch.ops.aten.neg.default(add_1807)
        mul_2320 = torch.ops.aten.mul.Tensor(neg_185, div_498);  neg_185 = div_498 = None
        div_499 = torch.ops.aten.div.Tensor(add_1807, clamp_min_10);  add_1807 = clamp_min_10 = None
        add_1808 = torch.ops.aten.add.Tensor(add_1800, mul_2320);  add_1800 = mul_2320 = None
        slice_scatter_3769 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2318, 1, 2, 3);  mul_2318 = None
        add_1809 = torch.ops.aten.add.Tensor(add_1788, slice_scatter_3769);  add_1788 = slice_scatter_3769 = None
        slice_scatter_3772 = torch.ops.aten.slice_scatter.default(full_default_17, div_499, 1, 2, 3);  div_499 = None
        add_1810 = torch.ops.aten.add.Tensor(add_1789, slice_scatter_3772);  add_1789 = slice_scatter_3772 = None
        ge_309 = torch.ops.aten.ge.Scalar(exp_3, 1e-06)
        where_309 = torch.ops.aten.where.self(ge_309, add_1808, full_default_9);  ge_309 = add_1808 = None
        mul_2321 = torch.ops.aten.mul.Tensor(where_309, exp_3);  where_309 = None
        add_1811 = torch.ops.aten.add.Tensor(where_306, mul_2321);  where_306 = mul_2321 = None
        slice_14756 = torch.ops.aten.slice.Tensor(slice_scatter_3742, 1, 1, 2)
        clone_558 = torch.ops.aten.clone.default(slice_14756, memory_format = torch.contiguous_format)
        copy_1693 = torch.ops.aten.copy.default(slice_14756, full_default);  slice_14756 = None
        slice_scatter_3775 = torch.ops.aten.slice_scatter.default(slice_scatter_3742, copy_1693, 1, 1, 2);  slice_scatter_3742 = copy_1693 = None
        add_1812 = torch.ops.aten.add.Tensor(mul_2319, clone_558);  mul_2319 = clone_558 = None
        slice_14767 = torch.ops.aten.slice.Tensor(slice_scatter_3745, 1, 1, 2)
        clone_559 = torch.ops.aten.clone.default(slice_14767, memory_format = torch.contiguous_format)
        copy_1695 = torch.ops.aten.copy.default(slice_14767, full_default);  slice_14767 = None
        slice_scatter_3778 = torch.ops.aten.slice_scatter.default(slice_scatter_3745, copy_1695, 1, 1, 2);  slice_scatter_3745 = copy_1695 = None
        add_1813 = torch.ops.aten.add.Tensor(mul_2315, clone_559);  mul_2315 = clone_559 = None
        slice_14778 = torch.ops.aten.slice.Tensor(slice_scatter_3748, 1, 1, 2)
        clone_560 = torch.ops.aten.clone.default(slice_14778, memory_format = torch.contiguous_format)
        copy_1697 = torch.ops.aten.copy.default(slice_14778, full_default);  slice_14778 = None
        slice_scatter_3781 = torch.ops.aten.slice_scatter.default(slice_scatter_3748, copy_1697, 1, 1, 2);  slice_scatter_3748 = copy_1697 = None
        add_1814 = torch.ops.aten.add.Tensor(mul_2317, clone_560);  mul_2317 = clone_560 = None
        slice_14789 = torch.ops.aten.slice.Tensor(slice_scatter_3751, 1, 1, 2)
        clone_561 = torch.ops.aten.clone.default(slice_14789, memory_format = torch.contiguous_format)
        copy_1699 = torch.ops.aten.copy.default(slice_14789, full_default);  slice_14789 = None
        slice_scatter_3784 = torch.ops.aten.slice_scatter.default(slice_scatter_3751, copy_1699, 1, 1, 2);  slice_scatter_3751 = copy_1699 = None
        add_1815 = torch.ops.aten.add.Tensor(add_1799, clone_561);  add_1799 = clone_561 = None
        slice_14800 = torch.ops.aten.slice.Tensor(slice_scatter_3754, 1, 1, 2)
        clone_562 = torch.ops.aten.clone.default(slice_14800, memory_format = torch.contiguous_format)
        copy_1701 = torch.ops.aten.copy.default(slice_14800, full_default);  slice_14800 = None
        slice_scatter_3787 = torch.ops.aten.slice_scatter.default(slice_scatter_3754, copy_1701, 1, 1, 2);  slice_scatter_3754 = copy_1701 = None
        slice_14811 = torch.ops.aten.slice.Tensor(slice_scatter_3757, 1, 1, 2)
        clone_563 = torch.ops.aten.clone.default(slice_14811, memory_format = torch.contiguous_format)
        copy_1703 = torch.ops.aten.copy.default(slice_14811, full_default);  slice_14811 = None
        slice_scatter_3790 = torch.ops.aten.slice_scatter.default(slice_scatter_3757, copy_1703, 1, 1, 2);  slice_scatter_3757 = copy_1703 = None
        slice_14822 = torch.ops.aten.slice.Tensor(slice_scatter_3760, 1, 1, 2)
        clone_564 = torch.ops.aten.clone.default(slice_14822, memory_format = torch.contiguous_format)
        copy_1705 = torch.ops.aten.copy.default(slice_14822, full_default);  slice_14822 = None
        slice_scatter_3793 = torch.ops.aten.slice_scatter.default(slice_scatter_3760, copy_1705, 1, 1, 2);  slice_scatter_3760 = copy_1705 = None
        slice_14833 = torch.ops.aten.slice.Tensor(slice_scatter_3763, 1, 1, 2)
        clone_565 = torch.ops.aten.clone.default(slice_14833, memory_format = torch.contiguous_format)
        copy_1707 = torch.ops.aten.copy.default(slice_14833, full_default);  slice_14833 = None
        slice_scatter_3796 = torch.ops.aten.slice_scatter.default(slice_scatter_3763, copy_1707, 1, 1, 2);  slice_scatter_3763 = copy_1707 = None
        slice_14844 = torch.ops.aten.slice.Tensor(slice_scatter_3766, 1, 1, 2)
        clone_566 = torch.ops.aten.clone.default(slice_14844, memory_format = torch.contiguous_format)
        copy_1709 = torch.ops.aten.copy.default(slice_14844, full_default);  slice_14844 = full_default = None
        slice_scatter_3799 = torch.ops.aten.slice_scatter.default(slice_scatter_3766, copy_1709, 1, 1, 2);  slice_scatter_3766 = copy_1709 = None
        add_14 = torch.ops.aten.add.Tensor(add_13, clamp_min_5)
        clamp_min_7 = torch.ops.aten.clamp_min.default(add_14, 1e-06)
        div_3 = torch.ops.aten.div.Tensor(add_13, clamp_min_7)
        sub_7 = torch.ops.aten.sub.Tensor(1.0, div_3)
        mul_27 = torch.ops.aten.mul.Tensor(sub_7, add_13)
        ge_310 = torch.ops.aten.ge.Scalar(mul_27, 1e-06);  mul_27 = None
        where_310 = torch.ops.aten.where.self(ge_310, add_1815, full_default_9);  ge_310 = add_1815 = None
        mul_2322 = torch.ops.aten.mul.Tensor(where_310, sub_7);  sub_7 = None
        mul_2323 = torch.ops.aten.mul.Tensor(where_310, add_13);  where_310 = add_13 = None
        neg_186 = torch.ops.aten.neg.default(mul_2323);  mul_2323 = None
        add_1816 = torch.ops.aten.add.Tensor(clone_566, neg_186);  clone_566 = neg_186 = None
        mul_2324 = torch.ops.aten.mul.Tensor(clone_562, exp_3);  clone_562 = exp_3 = None
        add_1817 = torch.ops.aten.add.Tensor(add_1811, mul_2324);  add_1811 = mul_2324 = None
        where_311 = torch.ops.aten.where.self(logical_and_62, add_1817, full_default_9);  logical_and_62 = add_1817 = None
        mul_2325 = torch.ops.aten.mul.Tensor(where_311, 0.02)
        slice_116 = torch.ops.aten.slice.Tensor(primals_4, 1, 1, 2)
        mul_24 = torch.ops.aten.mul.Tensor(add_8, slice_116);  add_8 = None
        mul_2326 = torch.ops.aten.mul.Tensor(mul_2325, mul_24);  mul_24 = None
        sub_4 = torch.ops.aten.sub.Tensor(div_2, 1.0)
        mul_2327 = torch.ops.aten.mul.Tensor(mul_2325, sub_4);  mul_2325 = None
        mul_2328 = torch.ops.aten.mul.Tensor(mul_2327, slice_116);  mul_2327 = slice_116 = None
        add_1818 = torch.ops.aten.add.Tensor(add_1812, mul_2328);  add_1812 = mul_2328 = None
        div_501 = torch.ops.aten.div.Tensor(div_3, clamp_min_7);  div_3 = None
        neg_187 = torch.ops.aten.neg.default(add_1816)
        mul_2329 = torch.ops.aten.mul.Tensor(neg_187, div_501);  neg_187 = div_501 = None
        div_502 = torch.ops.aten.div.Tensor(add_1816, clamp_min_7);  add_1816 = clamp_min_7 = None
        add_1819 = torch.ops.aten.add.Tensor(mul_2322, div_502);  mul_2322 = div_502 = None
        ge_312 = torch.ops.aten.ge.Scalar(add_14, 1e-06);  add_14 = None
        where_312 = torch.ops.aten.where.self(ge_312, mul_2329, full_default_9);  ge_312 = mul_2329 = None
        add_1820 = torch.ops.aten.add.Tensor(add_1819, where_312);  add_1819 = None
        add_1821 = torch.ops.aten.add.Tensor(clone_563, where_312);  clone_563 = where_312 = None
        mul_2330 = torch.ops.aten.mul.Tensor(add_1820, 0.25)
        add_1822 = torch.ops.aten.add.Tensor(clone_564, mul_2330);  clone_564 = mul_2330 = None
        sub_318 = torch.ops.aten.sub.Tensor(1, sigmoid_1)
        mul_2331 = torch.ops.aten.mul.Tensor(sigmoid_1, sub_318);  sigmoid_1 = sub_318 = None
        mul_2332 = torch.ops.aten.mul.Tensor(add_1822, mul_2331);  add_1822 = mul_2331 = None
        mul_2333 = torch.ops.aten.mul.Tensor(mul_2332, 2.0)
        add_1823 = torch.ops.aten.add.Tensor(add_1813, mul_2333);  add_1813 = mul_2333 = None
        mul_2334 = torch.ops.aten.mul.Tensor(mul_2332, 4.0);  mul_2332 = None
        add_1824 = torch.ops.aten.add.Tensor(add_1814, mul_2334);  add_1814 = mul_2334 = None
        where_313 = torch.ops.aten.where.self(ge_313, add_1823, full_default_9);  ge_313 = add_1823 = None
        mul_2335 = torch.ops.aten.mul.Tensor(where_313, 0.05)
        mul_2336 = torch.ops.aten.mul.Tensor(mul_2335, sub_4);  mul_2335 = sub_4 = None
        add_1825 = torch.ops.aten.add.Tensor(mul_2326, mul_2336);  mul_2326 = None
        add_1826 = torch.ops.aten.add.Tensor(add_1825, mul_2336);  add_1825 = mul_2336 = None
        mul_2338 = torch.ops.aten.mul.Tensor(where_313, 0.95);  where_313 = None
        add_1827 = torch.ops.aten.add.Tensor(clone_565, add_1826);  clone_565 = add_1826 = None
        mul_2339 = torch.ops.aten.mul.Tensor(add_1824, 0.05)
        add_1828 = torch.ops.aten.add.Tensor(add_1827, mul_2339);  add_1827 = mul_2339 = None
        mul_2340 = torch.ops.aten.mul.Tensor(add_1824, 0.95);  add_1824 = None
        convert_element_type_62 = torch.ops.prims.convert_element_type.default(add_1818, torch.bfloat16)
        mul_2341 = torch.ops.aten.mul.Tensor(convert_element_type_62, 0.05);  convert_element_type_62 = None
        mul_2342 = torch.ops.aten.mul.Tensor(add_1818, 0.95);  add_1818 = None
        div_504 = torch.ops.aten.div.Tensor(div_2, clamp_min_5);  div_2 = None
        neg_188 = torch.ops.aten.neg.default(add_1828)
        mul_2343 = torch.ops.aten.mul.Tensor(neg_188, div_504);  neg_188 = div_504 = None
        div_505 = torch.ops.aten.div.Tensor(add_1828, clamp_min_5);  add_1828 = clamp_min_5 = None
        add_1829 = torch.ops.aten.add.Tensor(add_1821, mul_2343);  add_1821 = mul_2343 = None
        slice_scatter_3802 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2341, 1, 1, 2);  mul_2341 = None
        add_1830 = torch.ops.aten.add.Tensor(add_1809, slice_scatter_3802);  add_1809 = slice_scatter_3802 = None
        slice_scatter_3805 = torch.ops.aten.slice_scatter.default(full_default_17, div_505, 1, 1, 2);  div_505 = None
        add_1831 = torch.ops.aten.add.Tensor(add_1810, slice_scatter_3805);  add_1810 = slice_scatter_3805 = None
        slice_8 = torch.ops.aten.slice.Tensor(primals_4, 1, 0, 1);  primals_4 = None
        sub = torch.ops.aten.sub.Tensor(div, 1.0)
        mul_10 = torch.ops.aten.mul.Tensor(add, slice_8);  add = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, sub)
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, 0.02);  mul_11 = None
        add_7 = torch.ops.aten.add.Tensor(primals_2, mul_12);  mul_12 = None
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_7, -8.0)
        clamp_max = torch.ops.aten.clamp_max.default(clamp_min_3, 8.0);  clamp_min_3 = None
        exp_1 = torch.ops.aten.exp.default(clamp_max);  clamp_max = None
        ge_314 = torch.ops.aten.ge.Scalar(exp_1, 1e-06)
        where_314 = torch.ops.aten.where.self(ge_314, add_1829, full_default_9);  ge_314 = add_1829 = None
        mul_2344 = torch.ops.aten.mul.Tensor(where_314, exp_1);  where_314 = None
        add_1832 = torch.ops.aten.add.Tensor(where_311, mul_2344);  where_311 = mul_2344 = None
        slice_14855 = torch.ops.aten.slice.Tensor(slice_scatter_3775, 1, 0, 1);  slice_scatter_3775 = None
        clone_567 = torch.ops.aten.clone.default(slice_14855, memory_format = torch.contiguous_format);  slice_14855 = None
        add_1833 = torch.ops.aten.add.Tensor(mul_2342, clone_567);  mul_2342 = clone_567 = None
        slice_14861 = torch.ops.aten.slice.Tensor(slice_scatter_3778, 1, 0, 1);  slice_scatter_3778 = None
        clone_568 = torch.ops.aten.clone.default(slice_14861, memory_format = torch.contiguous_format);  slice_14861 = None
        add_1834 = torch.ops.aten.add.Tensor(mul_2338, clone_568);  mul_2338 = clone_568 = None
        slice_14867 = torch.ops.aten.slice.Tensor(slice_scatter_3781, 1, 0, 1);  slice_scatter_3781 = None
        clone_569 = torch.ops.aten.clone.default(slice_14867, memory_format = torch.contiguous_format);  slice_14867 = None
        add_1835 = torch.ops.aten.add.Tensor(mul_2340, clone_569);  mul_2340 = clone_569 = None
        slice_14873 = torch.ops.aten.slice.Tensor(slice_scatter_3784, 1, 0, 1);  slice_scatter_3784 = None
        clone_570 = torch.ops.aten.clone.default(slice_14873, memory_format = torch.contiguous_format);  slice_14873 = None
        add_1836 = torch.ops.aten.add.Tensor(add_1820, clone_570);  add_1820 = clone_570 = None
        slice_14879 = torch.ops.aten.slice.Tensor(slice_scatter_3787, 1, 0, 1);  slice_scatter_3787 = None
        clone_571 = torch.ops.aten.clone.default(slice_14879, memory_format = torch.contiguous_format);  slice_14879 = None
        slice_14885 = torch.ops.aten.slice.Tensor(slice_scatter_3790, 1, 0, 1);  slice_scatter_3790 = None
        clone_572 = torch.ops.aten.clone.default(slice_14885, memory_format = torch.contiguous_format);  slice_14885 = None
        slice_14891 = torch.ops.aten.slice.Tensor(slice_scatter_3793, 1, 0, 1);  slice_scatter_3793 = None
        clone_573 = torch.ops.aten.clone.default(slice_14891, memory_format = torch.contiguous_format);  slice_14891 = None
        slice_14897 = torch.ops.aten.slice.Tensor(slice_scatter_3796, 1, 0, 1);  slice_scatter_3796 = None
        clone_574 = torch.ops.aten.clone.default(slice_14897, memory_format = torch.contiguous_format);  slice_14897 = None
        slice_14903 = torch.ops.aten.slice.Tensor(slice_scatter_3799, 1, 0, 1);  slice_scatter_3799 = None
        clone_575 = torch.ops.aten.clone.default(slice_14903, memory_format = torch.contiguous_format);  slice_14903 = None
        exp = torch.ops.aten.exp.default(primals_2);  primals_2 = None
        clamp_min = torch.ops.aten.clamp_min.default(exp, 1e-06)
        mul_9 = torch.ops.aten.mul.Tensor(sigmoid, 0.25)
        add_4 = torch.ops.aten.add.Tensor(mul_9, 0.01);  mul_9 = None
        add_5 = torch.ops.aten.add.Tensor(primals_8, add_4);  primals_8 = add_4 = None
        add_6 = torch.ops.aten.add.Tensor(add_5, clamp_min)
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_6, 1e-06)
        div_1 = torch.ops.aten.div.Tensor(add_5, clamp_min_2)
        sub_3 = torch.ops.aten.sub.Tensor(1.0, div_1)
        mul_13 = torch.ops.aten.mul.Tensor(sub_3, add_5)
        ge_315 = torch.ops.aten.ge.Scalar(mul_13, 1e-06);  mul_13 = None
        where_315 = torch.ops.aten.where.self(ge_315, add_1836, full_default_9);  ge_315 = add_1836 = None
        mul_2345 = torch.ops.aten.mul.Tensor(where_315, sub_3);  sub_3 = None
        mul_2346 = torch.ops.aten.mul.Tensor(where_315, add_5);  where_315 = add_5 = None
        neg_189 = torch.ops.aten.neg.default(mul_2346);  mul_2346 = None
        add_1837 = torch.ops.aten.add.Tensor(clone_575, neg_189);  clone_575 = neg_189 = None
        mul_2347 = torch.ops.aten.mul.Tensor(clone_571, exp_1);  clone_571 = exp_1 = None
        add_1838 = torch.ops.aten.add.Tensor(add_1832, mul_2347);  add_1832 = mul_2347 = None
        ge_316 = torch.ops.aten.ge.Scalar(add_7, -8.0)
        le_63 = torch.ops.aten.le.Scalar(add_7, 8.0);  add_7 = None
        logical_and_63 = torch.ops.aten.logical_and.default(ge_316, le_63);  ge_316 = le_63 = None
        where_316 = torch.ops.aten.where.self(logical_and_63, add_1838, full_default_9);  logical_and_63 = add_1838 = None
        mul_2348 = torch.ops.aten.mul.Tensor(where_316, 0.02)
        mul_2349 = torch.ops.aten.mul.Tensor(mul_2348, mul_10);  mul_10 = None
        mul_2350 = torch.ops.aten.mul.Tensor(mul_2348, sub);  mul_2348 = None
        mul_2351 = torch.ops.aten.mul.Tensor(mul_2350, slice_8);  mul_2350 = slice_8 = None
        add_1839 = torch.ops.aten.add.Tensor(add_1833, mul_2351);  add_1833 = mul_2351 = None
        div_507 = torch.ops.aten.div.Tensor(div_1, clamp_min_2);  div_1 = None
        neg_190 = torch.ops.aten.neg.default(add_1837)
        mul_2352 = torch.ops.aten.mul.Tensor(neg_190, div_507);  neg_190 = div_507 = None
        div_508 = torch.ops.aten.div.Tensor(add_1837, clamp_min_2);  add_1837 = clamp_min_2 = None
        add_1840 = torch.ops.aten.add.Tensor(mul_2345, div_508);  mul_2345 = div_508 = None
        ge_317 = torch.ops.aten.ge.Scalar(add_6, 1e-06);  add_6 = None
        where_317 = torch.ops.aten.where.self(ge_317, mul_2352, full_default_9);  ge_317 = mul_2352 = None
        add_1841 = torch.ops.aten.add.Tensor(add_1840, where_317);  add_1840 = None
        add_1842 = torch.ops.aten.add.Tensor(clone_572, where_317);  clone_572 = where_317 = None
        mul_2353 = torch.ops.aten.mul.Tensor(add_1841, 0.25)
        add_1843 = torch.ops.aten.add.Tensor(clone_573, mul_2353);  clone_573 = mul_2353 = None
        sub_319 = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_2354 = torch.ops.aten.mul.Tensor(sigmoid, sub_319);  sigmoid = sub_319 = None
        mul_2355 = torch.ops.aten.mul.Tensor(add_1843, mul_2354);  add_1843 = mul_2354 = None
        mul_2356 = torch.ops.aten.mul.Tensor(mul_2355, 2.0)
        add_1844 = torch.ops.aten.add.Tensor(add_1834, mul_2356);  add_1834 = mul_2356 = None
        mul_2357 = torch.ops.aten.mul.Tensor(mul_2355, 4.0);  mul_2355 = None
        add_1845 = torch.ops.aten.add.Tensor(add_1835, mul_2357);  add_1835 = mul_2357 = None
        where_318 = torch.ops.aten.where.self(ge_318, add_1844, full_default_9);  ge_318 = add_1844 = None
        mul_2358 = torch.ops.aten.mul.Tensor(where_318, 0.05)
        mul_2359 = torch.ops.aten.mul.Tensor(mul_2358, sub);  mul_2358 = sub = None
        add_1846 = torch.ops.aten.add.Tensor(mul_2349, mul_2359);  mul_2349 = None
        add_1847 = torch.ops.aten.add.Tensor(add_1846, mul_2359);  add_1846 = mul_2359 = None
        mul_2361 = torch.ops.aten.mul.Tensor(where_318, 0.95);  where_318 = None
        add_1848 = torch.ops.aten.add.Tensor(clone_574, add_1847);  clone_574 = add_1847 = None
        mul_2362 = torch.ops.aten.mul.Tensor(add_1845, 0.05)
        add_1849 = torch.ops.aten.add.Tensor(add_1848, mul_2362);  add_1848 = mul_2362 = None
        mul_2363 = torch.ops.aten.mul.Tensor(add_1845, 0.95);  add_1845 = None
        convert_element_type_63 = torch.ops.prims.convert_element_type.default(add_1839, torch.bfloat16)
        mul_2364 = torch.ops.aten.mul.Tensor(convert_element_type_63, 0.05);  convert_element_type_63 = None
        mul_2365 = torch.ops.aten.mul.Tensor(add_1839, 0.95);  add_1839 = None
        div_510 = torch.ops.aten.div.Tensor(div, clamp_min);  div = None
        neg_191 = torch.ops.aten.neg.default(add_1849)
        mul_2366 = torch.ops.aten.mul.Tensor(neg_191, div_510);  neg_191 = div_510 = None
        div_511 = torch.ops.aten.div.Tensor(add_1849, clamp_min);  add_1849 = clamp_min = None
        add_1850 = torch.ops.aten.add.Tensor(add_1842, mul_2366);  add_1842 = mul_2366 = None
        slice_scatter_3808 = torch.ops.aten.slice_scatter.default(full_default_14, mul_2364, 1, 0, 1);  full_default_14 = mul_2364 = None
        add_1851 = torch.ops.aten.add.Tensor(add_1830, slice_scatter_3808);  add_1830 = slice_scatter_3808 = None
        slice_scatter_3811 = torch.ops.aten.slice_scatter.default(full_default_17, div_511, 1, 0, 1);  full_default_17 = div_511 = None
        add_1852 = torch.ops.aten.add.Tensor(add_1831, slice_scatter_3811);  add_1831 = slice_scatter_3811 = None
        ge_319 = torch.ops.aten.ge.Scalar(exp, 1e-06)
        where_319 = torch.ops.aten.where.self(ge_319, add_1850, full_default_9);  ge_319 = add_1850 = full_default_9 = None
        mul_2367 = torch.ops.aten.mul.Tensor(where_319, exp);  where_319 = exp = None
        add_1853 = torch.ops.aten.add.Tensor(where_316, mul_2367);  where_316 = mul_2367 = None
        return (add_1852, add_1853, add_1851, None, mul_2365, mul_2363, mul_2361, add_1841)
        
def load_args(reader):
    buf0 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 1, 1), is_leaf=True)  # primals_2
    buf1 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 64, 1), (132, 1, 1), storage_offset=64, is_leaf=True)  # primals_4
    buf2 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 1, 1), is_leaf=True)  # primals_8
    buf3 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2, 1, 1), is_leaf=True)  # div
    buf4 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2, 1, 1), is_leaf=True)  # add
    buf5 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf5, (2, 1, 1), is_leaf=True)  # sigmoid
    buf6 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2, 1, 1), is_leaf=True)  # clamp_min_5
    buf7 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2, 1, 1), is_leaf=True)  # div_2
    buf8 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf8, (2, 1, 1), is_leaf=True)  # add_8
    buf9 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf9, (2, 1, 1), is_leaf=True)  # sigmoid_1
    buf10 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf10, (2, 1, 1), is_leaf=True)  # add_13
    buf11 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf11, (2, 1, 1), is_leaf=True)  # exp_3
    buf12 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf12, (2, 1, 1), is_leaf=True)  # clamp_min_10
    buf13 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf13, (2, 1, 1), is_leaf=True)  # div_4
    buf14 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf14, (2, 1, 1), is_leaf=True)  # add_16
    buf15 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf15, (2, 1, 1), is_leaf=True)  # sigmoid_2
    buf16 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf16, (2, 1, 1), is_leaf=True)  # add_21
    buf17 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf17, (2, 1, 1), is_leaf=True)  # exp_5
    buf18 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf18, (2, 1, 1), is_leaf=True)  # clamp_min_15
    buf19 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf19, (2, 1, 1), is_leaf=True)  # div_6
    buf20 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf20, (2, 1, 1), is_leaf=True)  # add_24
    buf21 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf21, (2, 1, 1), is_leaf=True)  # sigmoid_3
    buf22 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf22, (2, 1, 1), is_leaf=True)  # add_29
    buf23 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf23, (2, 1, 1), is_leaf=True)  # exp_7
    buf24 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf24, (2, 1, 1), is_leaf=True)  # clamp_min_20
    buf25 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf25, (2, 1, 1), is_leaf=True)  # div_8
    buf26 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf26, (2, 1, 1), is_leaf=True)  # add_32
    buf27 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf27, (2, 1, 1), is_leaf=True)  # sigmoid_4
    buf28 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf28, (2, 1, 1), is_leaf=True)  # add_37
    buf29 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf29, (2, 1, 1), is_leaf=True)  # exp_9
    buf30 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf30, (2, 1, 1), is_leaf=True)  # clamp_min_25
    buf31 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf31, (2, 1, 1), is_leaf=True)  # div_10
    buf32 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf32, (2, 1, 1), is_leaf=True)  # add_40
    buf33 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf33, (2, 1, 1), is_leaf=True)  # sigmoid_5
    buf34 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf34, (2, 1, 1), is_leaf=True)  # add_45
    buf35 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf35, (2, 1, 1), is_leaf=True)  # exp_11
    buf36 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf36, (2, 1, 1), is_leaf=True)  # clamp_min_30
    buf37 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf37, (2, 1, 1), is_leaf=True)  # div_12
    buf38 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf38, (2, 1, 1), is_leaf=True)  # add_48
    buf39 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf39, (2, 1, 1), is_leaf=True)  # sigmoid_6
    buf40 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf40, (2, 1, 1), is_leaf=True)  # add_53
    buf41 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf41, (2, 1, 1), is_leaf=True)  # exp_13
    buf42 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf42, (2, 1, 1), is_leaf=True)  # clamp_min_35
    buf43 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf43, (2, 1, 1), is_leaf=True)  # div_14
    buf44 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf44, (2, 1, 1), is_leaf=True)  # add_56
    buf45 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf45, (2, 1, 1), is_leaf=True)  # sigmoid_7
    buf46 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf46, (2, 1, 1), is_leaf=True)  # add_61
    buf47 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf47, (2, 1, 1), is_leaf=True)  # exp_15
    buf48 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf48, (2, 1, 1), is_leaf=True)  # clamp_min_40
    buf49 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf49, (2, 1, 1), is_leaf=True)  # div_16
    buf50 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf50, (2, 1, 1), is_leaf=True)  # add_64
    buf51 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf51, (2, 1, 1), is_leaf=True)  # sigmoid_8
    buf52 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf52, (2, 1, 1), is_leaf=True)  # add_69
    buf53 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf53, (2, 1, 1), is_leaf=True)  # exp_17
    buf54 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf54, (2, 1, 1), is_leaf=True)  # clamp_min_45
    buf55 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf55, (2, 1, 1), is_leaf=True)  # div_18
    buf56 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf56, (2, 1, 1), is_leaf=True)  # add_72
    buf57 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf57, (2, 1, 1), is_leaf=True)  # sigmoid_9
    buf58 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf58, (2, 1, 1), is_leaf=True)  # add_77
    buf59 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf59, (2, 1, 1), is_leaf=True)  # exp_19
    buf60 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf60, (2, 1, 1), is_leaf=True)  # clamp_min_50
    buf61 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf61, (2, 1, 1), is_leaf=True)  # div_20
    buf62 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf62, (2, 1, 1), is_leaf=True)  # add_80
    buf63 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf63, (2, 1, 1), is_leaf=True)  # sigmoid_10
    buf64 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf64, (2, 1, 1), is_leaf=True)  # add_85
    buf65 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf65, (2, 1, 1), is_leaf=True)  # exp_21
    buf66 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf66, (2, 1, 1), is_leaf=True)  # clamp_min_55
    buf67 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf67, (2, 1, 1), is_leaf=True)  # div_22
    buf68 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf68, (2, 1, 1), is_leaf=True)  # add_88
    buf69 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf69, (2, 1, 1), is_leaf=True)  # sigmoid_11
    buf70 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf70, (2, 1, 1), is_leaf=True)  # add_93
    buf71 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf71, (2, 1, 1), is_leaf=True)  # exp_23
    buf72 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf72, (2, 1, 1), is_leaf=True)  # clamp_min_60
    buf73 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf73, (2, 1, 1), is_leaf=True)  # div_24
    buf74 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf74, (2, 1, 1), is_leaf=True)  # add_96
    buf75 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf75, (2, 1, 1), is_leaf=True)  # sigmoid_12
    buf76 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf76, (2, 1, 1), is_leaf=True)  # add_101
    buf77 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf77, (2, 1, 1), is_leaf=True)  # exp_25
    buf78 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf78, (2, 1, 1), is_leaf=True)  # clamp_min_65
    buf79 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf79, (2, 1, 1), is_leaf=True)  # div_26
    buf80 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf80, (2, 1, 1), is_leaf=True)  # add_104
    buf81 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf81, (2, 1, 1), is_leaf=True)  # sigmoid_13
    buf82 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf82, (2, 1, 1), is_leaf=True)  # add_109
    buf83 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf83, (2, 1, 1), is_leaf=True)  # exp_27
    buf84 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf84, (2, 1, 1), is_leaf=True)  # clamp_min_70
    buf85 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf85, (2, 1, 1), is_leaf=True)  # div_28
    buf86 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf86, (2, 1, 1), is_leaf=True)  # add_112
    buf87 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf87, (2, 1, 1), is_leaf=True)  # sigmoid_14
    buf88 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf88, (2, 1, 1), is_leaf=True)  # add_117
    buf89 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf89, (2, 1, 1), is_leaf=True)  # exp_29
    buf90 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf90, (2, 1, 1), is_leaf=True)  # clamp_min_75
    buf91 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf91, (2, 1, 1), is_leaf=True)  # div_30
    buf92 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf92, (2, 1, 1), is_leaf=True)  # add_120
    buf93 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf93, (2, 1, 1), is_leaf=True)  # sigmoid_15
    buf94 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf94, (2, 1, 1), is_leaf=True)  # add_125
    buf95 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf95, (2, 1, 1), is_leaf=True)  # exp_31
    buf96 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf96, (2, 1, 1), is_leaf=True)  # clamp_min_80
    buf97 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf97, (2, 1, 1), is_leaf=True)  # div_32
    buf98 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf98, (2, 1, 1), is_leaf=True)  # add_128
    buf99 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf99, (2, 1, 1), is_leaf=True)  # sigmoid_16
    buf100 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf100, (2, 1, 1), is_leaf=True)  # add_133
    buf101 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf101, (2, 1, 1), is_leaf=True)  # exp_33
    buf102 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf102, (2, 1, 1), is_leaf=True)  # clamp_min_85
    buf103 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf103, (2, 1, 1), is_leaf=True)  # div_34
    buf104 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf104, (2, 1, 1), is_leaf=True)  # add_136
    buf105 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf105, (2, 1, 1), is_leaf=True)  # sigmoid_17
    buf106 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf106, (2, 1, 1), is_leaf=True)  # add_141
    buf107 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf107, (2, 1, 1), is_leaf=True)  # exp_35
    buf108 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf108, (2, 1, 1), is_leaf=True)  # clamp_min_90
    buf109 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf109, (2, 1, 1), is_leaf=True)  # div_36
    buf110 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf110, (2, 1, 1), is_leaf=True)  # add_144
    buf111 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf111, (2, 1, 1), is_leaf=True)  # sigmoid_18
    buf112 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf112, (2, 1, 1), is_leaf=True)  # add_149
    buf113 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf113, (2, 1, 1), is_leaf=True)  # exp_37
    buf114 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf114, (2, 1, 1), is_leaf=True)  # clamp_min_95
    buf115 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf115, (2, 1, 1), is_leaf=True)  # div_38
    buf116 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf116, (2, 1, 1), is_leaf=True)  # add_152
    buf117 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf117, (2, 1, 1), is_leaf=True)  # sigmoid_19
    buf118 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf118, (2, 1, 1), is_leaf=True)  # add_157
    buf119 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf119, (2, 1, 1), is_leaf=True)  # exp_39
    buf120 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf120, (2, 1, 1), is_leaf=True)  # clamp_min_100
    buf121 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf121, (2, 1, 1), is_leaf=True)  # div_40
    buf122 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf122, (2, 1, 1), is_leaf=True)  # add_160
    buf123 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf123, (2, 1, 1), is_leaf=True)  # sigmoid_20
    buf124 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf124, (2, 1, 1), is_leaf=True)  # add_165
    buf125 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf125, (2, 1, 1), is_leaf=True)  # exp_41
    buf126 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf126, (2, 1, 1), is_leaf=True)  # clamp_min_105
    buf127 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf127, (2, 1, 1), is_leaf=True)  # div_42
    buf128 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf128, (2, 1, 1), is_leaf=True)  # add_168
    buf129 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf129, (2, 1, 1), is_leaf=True)  # sigmoid_21
    buf130 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf130, (2, 1, 1), is_leaf=True)  # add_173
    buf131 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf131, (2, 1, 1), is_leaf=True)  # exp_43
    buf132 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf132, (2, 1, 1), is_leaf=True)  # clamp_min_110
    buf133 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf133, (2, 1, 1), is_leaf=True)  # div_44
    buf134 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf134, (2, 1, 1), is_leaf=True)  # add_176
    buf135 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf135, (2, 1, 1), is_leaf=True)  # sigmoid_22
    buf136 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf136, (2, 1, 1), is_leaf=True)  # add_181
    buf137 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf137, (2, 1, 1), is_leaf=True)  # exp_45
    buf138 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf138, (2, 1, 1), is_leaf=True)  # clamp_min_115
    buf139 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf139, (2, 1, 1), is_leaf=True)  # div_46
    buf140 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf140, (2, 1, 1), is_leaf=True)  # add_184
    buf141 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf141, (2, 1, 1), is_leaf=True)  # sigmoid_23
    buf142 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf142, (2, 1, 1), is_leaf=True)  # add_189
    buf143 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf143, (2, 1, 1), is_leaf=True)  # exp_47
    buf144 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf144, (2, 1, 1), is_leaf=True)  # clamp_min_120
    buf145 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf145, (2, 1, 1), is_leaf=True)  # div_48
    buf146 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf146, (2, 1, 1), is_leaf=True)  # add_192
    buf147 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf147, (2, 1, 1), is_leaf=True)  # sigmoid_24
    buf148 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf148, (2, 1, 1), is_leaf=True)  # add_197
    buf149 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf149, (2, 1, 1), is_leaf=True)  # exp_49
    buf150 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf150, (2, 1, 1), is_leaf=True)  # clamp_min_125
    buf151 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf151, (2, 1, 1), is_leaf=True)  # div_50
    buf152 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf152, (2, 1, 1), is_leaf=True)  # add_200
    buf153 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf153, (2, 1, 1), is_leaf=True)  # sigmoid_25
    buf154 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf154, (2, 1, 1), is_leaf=True)  # add_205
    buf155 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf155, (2, 1, 1), is_leaf=True)  # exp_51
    buf156 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf156, (2, 1, 1), is_leaf=True)  # clamp_min_130
    buf157 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf157, (2, 1, 1), is_leaf=True)  # div_52
    buf158 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf158, (2, 1, 1), is_leaf=True)  # add_208
    buf159 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf159, (2, 1, 1), is_leaf=True)  # sigmoid_26
    buf160 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf160, (2, 1, 1), is_leaf=True)  # add_213
    buf161 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf161, (2, 1, 1), is_leaf=True)  # exp_53
    buf162 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf162, (2, 1, 1), is_leaf=True)  # clamp_min_135
    buf163 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf163, (2, 1, 1), is_leaf=True)  # div_54
    buf164 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf164, (2, 1, 1), is_leaf=True)  # add_216
    buf165 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf165, (2, 1, 1), is_leaf=True)  # sigmoid_27
    buf166 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf166, (2, 1, 1), is_leaf=True)  # add_221
    buf167 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf167, (2, 1, 1), is_leaf=True)  # exp_55
    buf168 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf168, (2, 1, 1), is_leaf=True)  # clamp_min_140
    buf169 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf169, (2, 1, 1), is_leaf=True)  # div_56
    buf170 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf170, (2, 1, 1), is_leaf=True)  # add_224
    buf171 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf171, (2, 1, 1), is_leaf=True)  # sigmoid_28
    buf172 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf172, (2, 1, 1), is_leaf=True)  # add_229
    buf173 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf173, (2, 1, 1), is_leaf=True)  # exp_57
    buf174 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf174, (2, 1, 1), is_leaf=True)  # clamp_min_145
    buf175 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf175, (2, 1, 1), is_leaf=True)  # div_58
    buf176 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf176, (2, 1, 1), is_leaf=True)  # add_232
    buf177 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf177, (2, 1, 1), is_leaf=True)  # sigmoid_29
    buf178 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf178, (2, 1, 1), is_leaf=True)  # add_237
    buf179 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf179, (2, 1, 1), is_leaf=True)  # exp_59
    buf180 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf180, (2, 1, 1), is_leaf=True)  # clamp_min_150
    buf181 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf181, (2, 1, 1), is_leaf=True)  # div_60
    buf182 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf182, (2, 1, 1), is_leaf=True)  # add_240
    buf183 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf183, (2, 1, 1), is_leaf=True)  # sigmoid_30
    buf184 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf184, (2, 1, 1), is_leaf=True)  # add_245
    buf185 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf185, (2, 1, 1), is_leaf=True)  # exp_61
    buf186 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf186, (2, 1, 1), is_leaf=True)  # clamp_min_155
    buf187 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf187, (2, 1, 1), is_leaf=True)  # div_62
    buf188 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf188, (2, 1, 1), is_leaf=True)  # add_248
    buf189 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf189, (2, 1, 1), is_leaf=True)  # sigmoid_31
    buf190 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf190, (2, 1, 1), is_leaf=True)  # add_253
    buf191 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf191, (2, 1, 1), is_leaf=True)  # exp_63
    buf192 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf192, (2, 1, 1), is_leaf=True)  # clamp_min_160
    buf193 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf193, (2, 1, 1), is_leaf=True)  # div_64
    buf194 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf194, (2, 1, 1), is_leaf=True)  # add_256
    buf195 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf195, (2, 1, 1), is_leaf=True)  # sigmoid_32
    buf196 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf196, (2, 1, 1), is_leaf=True)  # add_261
    buf197 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf197, (2, 1, 1), is_leaf=True)  # exp_65
    buf198 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf198, (2, 1, 1), is_leaf=True)  # clamp_min_165
    buf199 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf199, (2, 1, 1), is_leaf=True)  # div_66
    buf200 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf200, (2, 1, 1), is_leaf=True)  # add_264
    buf201 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf201, (2, 1, 1), is_leaf=True)  # sigmoid_33
    buf202 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf202, (2, 1, 1), is_leaf=True)  # add_269
    buf203 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf203, (2, 1, 1), is_leaf=True)  # exp_67
    buf204 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf204, (2, 1, 1), is_leaf=True)  # clamp_min_170
    buf205 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf205, (2, 1, 1), is_leaf=True)  # div_68
    buf206 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf206, (2, 1, 1), is_leaf=True)  # add_272
    buf207 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf207, (2, 1, 1), is_leaf=True)  # sigmoid_34
    buf208 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf208, (2, 1, 1), is_leaf=True)  # add_277
    buf209 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf209, (2, 1, 1), is_leaf=True)  # exp_69
    buf210 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf210, (2, 1, 1), is_leaf=True)  # clamp_min_175
    buf211 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf211, (2, 1, 1), is_leaf=True)  # div_70
    buf212 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf212, (2, 1, 1), is_leaf=True)  # add_280
    buf213 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf213, (2, 1, 1), is_leaf=True)  # sigmoid_35
    buf214 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf214, (2, 1, 1), is_leaf=True)  # add_285
    buf215 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf215, (2, 1, 1), is_leaf=True)  # exp_71
    buf216 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf216, (2, 1, 1), is_leaf=True)  # clamp_min_180
    buf217 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf217, (2, 1, 1), is_leaf=True)  # div_72
    buf218 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf218, (2, 1, 1), is_leaf=True)  # add_288
    buf219 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf219, (2, 1, 1), is_leaf=True)  # sigmoid_36
    buf220 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf220, (2, 1, 1), is_leaf=True)  # add_293
    buf221 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf221, (2, 1, 1), is_leaf=True)  # exp_73
    buf222 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf222, (2, 1, 1), is_leaf=True)  # clamp_min_185
    buf223 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf223, (2, 1, 1), is_leaf=True)  # div_74
    buf224 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf224, (2, 1, 1), is_leaf=True)  # add_296
    buf225 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf225, (2, 1, 1), is_leaf=True)  # sigmoid_37
    buf226 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf226, (2, 1, 1), is_leaf=True)  # add_301
    buf227 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf227, (2, 1, 1), is_leaf=True)  # exp_75
    buf228 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf228, (2, 1, 1), is_leaf=True)  # clamp_min_190
    buf229 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf229, (2, 1, 1), is_leaf=True)  # div_76
    buf230 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf230, (2, 1, 1), is_leaf=True)  # add_304
    buf231 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf231, (2, 1, 1), is_leaf=True)  # sigmoid_38
    buf232 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf232, (2, 1, 1), is_leaf=True)  # add_309
    buf233 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf233, (2, 1, 1), is_leaf=True)  # exp_77
    buf234 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf234, (2, 1, 1), is_leaf=True)  # clamp_min_195
    buf235 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf235, (2, 1, 1), is_leaf=True)  # div_78
    buf236 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf236, (2, 1, 1), is_leaf=True)  # add_312
    buf237 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf237, (2, 1, 1), is_leaf=True)  # sigmoid_39
    buf238 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf238, (2, 1, 1), is_leaf=True)  # add_317
    buf239 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf239, (2, 1, 1), is_leaf=True)  # exp_79
    buf240 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf240, (2, 1, 1), is_leaf=True)  # clamp_min_200
    buf241 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf241, (2, 1, 1), is_leaf=True)  # div_80
    buf242 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf242, (2, 1, 1), is_leaf=True)  # add_320
    buf243 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf243, (2, 1, 1), is_leaf=True)  # sigmoid_40
    buf244 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf244, (2, 1, 1), is_leaf=True)  # add_325
    buf245 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf245, (2, 1, 1), is_leaf=True)  # exp_81
    buf246 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf246, (2, 1, 1), is_leaf=True)  # clamp_min_205
    buf247 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf247, (2, 1, 1), is_leaf=True)  # div_82
    buf248 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf248, (2, 1, 1), is_leaf=True)  # add_328
    buf249 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf249, (2, 1, 1), is_leaf=True)  # sigmoid_41
    buf250 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf250, (2, 1, 1), is_leaf=True)  # add_333
    buf251 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf251, (2, 1, 1), is_leaf=True)  # exp_83
    buf252 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf252, (2, 1, 1), is_leaf=True)  # clamp_min_210
    buf253 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf253, (2, 1, 1), is_leaf=True)  # div_84
    buf254 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf254, (2, 1, 1), is_leaf=True)  # add_336
    buf255 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf255, (2, 1, 1), is_leaf=True)  # sigmoid_42
    buf256 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf256, (2, 1, 1), is_leaf=True)  # add_341
    buf257 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf257, (2, 1, 1), is_leaf=True)  # exp_85
    buf258 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf258, (2, 1, 1), is_leaf=True)  # clamp_min_215
    buf259 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf259, (2, 1, 1), is_leaf=True)  # div_86
    buf260 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf260, (2, 1, 1), is_leaf=True)  # add_344
    buf261 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf261, (2, 1, 1), is_leaf=True)  # sigmoid_43
    buf262 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf262, (2, 1, 1), is_leaf=True)  # add_349
    buf263 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf263, (2, 1, 1), is_leaf=True)  # exp_87
    buf264 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf264, (2, 1, 1), is_leaf=True)  # clamp_min_220
    buf265 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf265, (2, 1, 1), is_leaf=True)  # div_88
    buf266 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf266, (2, 1, 1), is_leaf=True)  # add_352
    buf267 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf267, (2, 1, 1), is_leaf=True)  # sigmoid_44
    buf268 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf268, (2, 1, 1), is_leaf=True)  # add_357
    buf269 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf269, (2, 1, 1), is_leaf=True)  # exp_89
    buf270 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf270, (2, 1, 1), is_leaf=True)  # clamp_min_225
    buf271 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf271, (2, 1, 1), is_leaf=True)  # div_90
    buf272 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf272, (2, 1, 1), is_leaf=True)  # add_360
    buf273 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf273, (2, 1, 1), is_leaf=True)  # sigmoid_45
    buf274 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf274, (2, 1, 1), is_leaf=True)  # add_365
    buf275 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf275, (2, 1, 1), is_leaf=True)  # exp_91
    buf276 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf276, (2, 1, 1), is_leaf=True)  # clamp_min_230
    buf277 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf277, (2, 1, 1), is_leaf=True)  # div_92
    buf278 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf278, (2, 1, 1), is_leaf=True)  # add_368
    buf279 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf279, (2, 1, 1), is_leaf=True)  # sigmoid_46
    buf280 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf280, (2, 1, 1), is_leaf=True)  # add_373
    buf281 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf281, (2, 1, 1), is_leaf=True)  # exp_93
    buf282 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf282, (2, 1, 1), is_leaf=True)  # clamp_min_235
    buf283 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf283, (2, 1, 1), is_leaf=True)  # div_94
    buf284 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf284, (2, 1, 1), is_leaf=True)  # add_376
    buf285 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf285, (2, 1, 1), is_leaf=True)  # sigmoid_47
    buf286 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf286, (2, 1, 1), is_leaf=True)  # add_381
    buf287 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf287, (2, 1, 1), is_leaf=True)  # exp_95
    buf288 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf288, (2, 1, 1), is_leaf=True)  # clamp_min_240
    buf289 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf289, (2, 1, 1), is_leaf=True)  # div_96
    buf290 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf290, (2, 1, 1), is_leaf=True)  # add_384
    buf291 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf291, (2, 1, 1), is_leaf=True)  # sigmoid_48
    buf292 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf292, (2, 1, 1), is_leaf=True)  # add_389
    buf293 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf293, (2, 1, 1), is_leaf=True)  # exp_97
    buf294 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf294, (2, 1, 1), is_leaf=True)  # clamp_min_245
    buf295 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf295, (2, 1, 1), is_leaf=True)  # div_98
    buf296 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf296, (2, 1, 1), is_leaf=True)  # add_392
    buf297 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf297, (2, 1, 1), is_leaf=True)  # sigmoid_49
    buf298 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf298, (2, 1, 1), is_leaf=True)  # add_397
    buf299 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf299, (2, 1, 1), is_leaf=True)  # exp_99
    buf300 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf300, (2, 1, 1), is_leaf=True)  # clamp_min_250
    buf301 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf301, (2, 1, 1), is_leaf=True)  # div_100
    buf302 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf302, (2, 1, 1), is_leaf=True)  # add_400
    buf303 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf303, (2, 1, 1), is_leaf=True)  # sigmoid_50
    buf304 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf304, (2, 1, 1), is_leaf=True)  # add_405
    buf305 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf305, (2, 1, 1), is_leaf=True)  # exp_101
    buf306 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf306, (2, 1, 1), is_leaf=True)  # clamp_min_255
    buf307 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf307, (2, 1, 1), is_leaf=True)  # div_102
    buf308 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf308, (2, 1, 1), is_leaf=True)  # add_408
    buf309 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf309, (2, 1, 1), is_leaf=True)  # sigmoid_51
    buf310 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf310, (2, 1, 1), is_leaf=True)  # add_413
    buf311 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf311, (2, 1, 1), is_leaf=True)  # exp_103
    buf312 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf312, (2, 1, 1), is_leaf=True)  # clamp_min_260
    buf313 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf313, (2, 1, 1), is_leaf=True)  # div_104
    buf314 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf314, (2, 1, 1), is_leaf=True)  # add_416
    buf315 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf315, (2, 1, 1), is_leaf=True)  # sigmoid_52
    buf316 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf316, (2, 1, 1), is_leaf=True)  # add_421
    buf317 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf317, (2, 1, 1), is_leaf=True)  # exp_105
    buf318 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf318, (2, 1, 1), is_leaf=True)  # clamp_min_265
    buf319 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf319, (2, 1, 1), is_leaf=True)  # div_106
    buf320 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf320, (2, 1, 1), is_leaf=True)  # add_424
    buf321 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf321, (2, 1, 1), is_leaf=True)  # sigmoid_53
    buf322 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf322, (2, 1, 1), is_leaf=True)  # add_429
    buf323 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf323, (2, 1, 1), is_leaf=True)  # exp_107
    buf324 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf324, (2, 1, 1), is_leaf=True)  # clamp_min_270
    buf325 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf325, (2, 1, 1), is_leaf=True)  # div_108
    buf326 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf326, (2, 1, 1), is_leaf=True)  # add_432
    buf327 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf327, (2, 1, 1), is_leaf=True)  # sigmoid_54
    buf328 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf328, (2, 1, 1), is_leaf=True)  # add_437
    buf329 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf329, (2, 1, 1), is_leaf=True)  # exp_109
    buf330 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf330, (2, 1, 1), is_leaf=True)  # clamp_min_275
    buf331 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf331, (2, 1, 1), is_leaf=True)  # div_110
    buf332 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf332, (2, 1, 1), is_leaf=True)  # add_440
    buf333 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf333, (2, 1, 1), is_leaf=True)  # sigmoid_55
    buf334 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf334, (2, 1, 1), is_leaf=True)  # add_445
    buf335 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf335, (2, 1, 1), is_leaf=True)  # exp_111
    buf336 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf336, (2, 1, 1), is_leaf=True)  # clamp_min_280
    buf337 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf337, (2, 1, 1), is_leaf=True)  # div_112
    buf338 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf338, (2, 1, 1), is_leaf=True)  # add_448
    buf339 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf339, (2, 1, 1), is_leaf=True)  # sigmoid_56
    buf340 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf340, (2, 1, 1), is_leaf=True)  # add_453
    buf341 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf341, (2, 1, 1), is_leaf=True)  # exp_113
    buf342 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf342, (2, 1, 1), is_leaf=True)  # clamp_min_285
    buf343 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf343, (2, 1, 1), is_leaf=True)  # div_114
    buf344 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf344, (2, 1, 1), is_leaf=True)  # add_456
    buf345 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf345, (2, 1, 1), is_leaf=True)  # sigmoid_57
    buf346 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf346, (2, 1, 1), is_leaf=True)  # add_461
    buf347 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf347, (2, 1, 1), is_leaf=True)  # exp_115
    buf348 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf348, (2, 1, 1), is_leaf=True)  # clamp_min_290
    buf349 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf349, (2, 1, 1), is_leaf=True)  # div_116
    buf350 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf350, (2, 1, 1), is_leaf=True)  # add_464
    buf351 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf351, (2, 1, 1), is_leaf=True)  # sigmoid_58
    buf352 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf352, (2, 1, 1), is_leaf=True)  # add_469
    buf353 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf353, (2, 1, 1), is_leaf=True)  # exp_117
    buf354 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf354, (2, 1, 1), is_leaf=True)  # clamp_min_295
    buf355 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf355, (2, 1, 1), is_leaf=True)  # div_118
    buf356 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf356, (2, 1, 1), is_leaf=True)  # add_472
    buf357 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf357, (2, 1, 1), is_leaf=True)  # sigmoid_59
    buf358 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf358, (2, 1, 1), is_leaf=True)  # add_477
    buf359 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf359, (2, 1, 1), is_leaf=True)  # exp_119
    buf360 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf360, (2, 1, 1), is_leaf=True)  # clamp_min_300
    buf361 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf361, (2, 1, 1), is_leaf=True)  # div_120
    buf362 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf362, (2, 1, 1), is_leaf=True)  # add_480
    buf363 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf363, (2, 1, 1), is_leaf=True)  # sigmoid_60
    buf364 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf364, (2, 1, 1), is_leaf=True)  # add_485
    buf365 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf365, (2, 1, 1), is_leaf=True)  # exp_121
    buf366 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf366, (2, 1, 1), is_leaf=True)  # clamp_min_305
    buf367 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf367, (2, 1, 1), is_leaf=True)  # div_122
    buf368 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf368, (2, 1, 1), is_leaf=True)  # add_488
    buf369 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf369, (2, 1, 1), is_leaf=True)  # sigmoid_61
    buf370 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf370, (2, 1, 1), is_leaf=True)  # add_493
    buf371 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf371, (2, 1, 1), is_leaf=True)  # exp_123
    buf372 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf372, (2, 1, 1), is_leaf=True)  # clamp_min_310
    buf373 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf373, (2, 1, 1), is_leaf=True)  # div_124
    buf374 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf374, (2, 1, 1), is_leaf=True)  # add_496
    buf375 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf375, (2, 1, 1), is_leaf=True)  # sigmoid_62
    buf376 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf376, (2, 1, 1), is_leaf=True)  # add_501
    buf377 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf377, (2, 1, 1), is_leaf=True)  # exp_125
    buf378 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf378, (2, 1, 1), is_leaf=True)  # clamp_min_315
    buf379 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf379, (2, 1, 1), is_leaf=True)  # div_126
    buf380 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf380, (2, 1, 1), is_leaf=True)  # add_504
    buf381 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf381, (2, 1, 1), is_leaf=True)  # sigmoid_63
    buf382 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf382, (2, 1, 1), is_leaf=True)  # add_509
    buf383 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf383, (2, 1, 1), is_leaf=True)  # exp_127
    buf384 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf384, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and
    buf385 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf385, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_3
    buf386 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf386, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_1
    buf387 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf387, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_8
    buf388 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf388, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_2
    buf389 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf389, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_13
    buf390 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf390, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_3
    buf391 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf391, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_18
    buf392 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf392, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_4
    buf393 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf393, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_23
    buf394 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf394, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_5
    buf395 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf395, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_28
    buf396 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf396, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_6
    buf397 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf397, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_33
    buf398 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf398, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_7
    buf399 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf399, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_38
    buf400 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf400, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_8
    buf401 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf401, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_43
    buf402 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf402, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_9
    buf403 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf403, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_48
    buf404 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf404, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_10
    buf405 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf405, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_53
    buf406 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf406, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_11
    buf407 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf407, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_58
    buf408 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf408, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_12
    buf409 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf409, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_63
    buf410 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf410, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_13
    buf411 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf411, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_68
    buf412 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf412, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_14
    buf413 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf413, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_73
    buf414 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf414, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_15
    buf415 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf415, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_78
    buf416 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf416, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_16
    buf417 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf417, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_83
    buf418 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf418, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_17
    buf419 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf419, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_88
    buf420 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf420, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_18
    buf421 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf421, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_93
    buf422 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf422, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_19
    buf423 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf423, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_98
    buf424 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf424, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_20
    buf425 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf425, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_103
    buf426 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf426, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_21
    buf427 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf427, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_108
    buf428 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf428, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_22
    buf429 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf429, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_113
    buf430 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf430, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_23
    buf431 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf431, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_118
    buf432 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf432, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_24
    buf433 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf433, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_123
    buf434 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf434, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_25
    buf435 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf435, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_128
    buf436 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf436, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_26
    buf437 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf437, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_133
    buf438 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf438, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_27
    buf439 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf439, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_138
    buf440 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf440, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_28
    buf441 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf441, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_143
    buf442 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf442, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_29
    buf443 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf443, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_148
    buf444 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf444, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_30
    buf445 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf445, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_153
    buf446 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf446, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_31
    buf447 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf447, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_158
    buf448 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf448, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_32
    buf449 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf449, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_163
    buf450 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf450, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_33
    buf451 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf451, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_168
    buf452 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf452, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_34
    buf453 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf453, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_173
    buf454 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf454, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_35
    buf455 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf455, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_178
    buf456 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf456, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_36
    buf457 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf457, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_183
    buf458 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf458, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_37
    buf459 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf459, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_188
    buf460 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf460, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_38
    buf461 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf461, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_193
    buf462 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf462, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_39
    buf463 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf463, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_198
    buf464 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf464, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_40
    buf465 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf465, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_203
    buf466 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf466, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_41
    buf467 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf467, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_208
    buf468 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf468, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_42
    buf469 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf469, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_213
    buf470 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf470, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_43
    buf471 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf471, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_218
    buf472 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf472, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_44
    buf473 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf473, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_223
    buf474 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf474, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_45
    buf475 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf475, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_228
    buf476 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf476, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_46
    buf477 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf477, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_233
    buf478 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf478, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_47
    buf479 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf479, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_238
    buf480 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf480, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_48
    buf481 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf481, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_243
    buf482 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf482, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_49
    buf483 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf483, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_248
    buf484 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf484, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_50
    buf485 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf485, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_253
    buf486 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf486, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_51
    buf487 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf487, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_258
    buf488 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf488, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_52
    buf489 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf489, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_263
    buf490 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf490, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_53
    buf491 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf491, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_268
    buf492 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf492, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_54
    buf493 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf493, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_273
    buf494 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf494, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_55
    buf495 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf495, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_278
    buf496 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf496, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_56
    buf497 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf497, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_283
    buf498 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf498, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_57
    buf499 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf499, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_288
    buf500 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf500, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_58
    buf501 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf501, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_293
    buf502 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf502, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_59
    buf503 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf503, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_298
    buf504 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf504, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_60
    buf505 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf505, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_303
    buf506 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf506, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_61
    buf507 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf507, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_308
    buf508 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf508, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # logical_and_62
    buf509 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf509, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_313
    buf510 = reader.storage(None, 2, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf510, (2, 1, 1), dtype=torch.bool, is_leaf=True)  # ge_318
    buf511 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf511, (2, 64, 1), is_leaf=True)  # tangents_1
    buf512 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf512, (2, 64, 1), is_leaf=True)  # tangents_2
    buf513 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf513, (2, 64, 1), is_leaf=True)  # tangents_3
    buf514 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf514, (2, 64, 1), is_leaf=True)  # tangents_4
    buf515 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf515, (2, 64, 1), is_leaf=True)  # tangents_5
    buf516 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf516, (2, 64, 1), is_leaf=True)  # tangents_6
    buf517 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf517, (2, 64, 1), is_leaf=True)  # tangents_7
    buf518 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf518, (2, 64, 1), is_leaf=True)  # tangents_8
    buf519 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf519, (2, 64, 1), is_leaf=True)  # tangents_9
    buf520 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf520, (2, 1, 1), is_leaf=True)  # tangents_10
    buf521 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf521, (2, 1, 1), is_leaf=True)  # tangents_11
    buf522 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf522, (2, 1, 1), is_leaf=True)  # tangents_12
    buf523 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf523, (2, 1, 1), is_leaf=True)  # tangents_13
    buf524 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf524, (2, 1, 1), is_leaf=True)  # tangents_14
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)