class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 1]", sub: "bf16[2, 132, 256]", tangents_1: "f32[2, 132, 256]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:654 in torch_dynamo_resume_in__gated_fuse_at_607, code: u_fused = u_hat + K_apply * (u - u_hat)
        convert_element_type: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(tangents_1, torch.bfloat16)
        mul_1: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(tangents_1, primals_1);  primals_1 = None
        mul_2: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(tangents_1, sub);  sub = None
        sum_1: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(mul_2, [2], True, dtype = torch.float32);  mul_2 = None
        convert_element_type_1: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        neg: "bf16[2, 132, 256]" = torch.ops.aten.neg.default(convert_element_type_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:654 in torch_dynamo_resume_in__gated_fuse_at_607, code: u_fused = u_hat + K_apply * (u - u_hat)
        add_2: "bf16[2, 132, 256]" = torch.ops.aten.add.Tensor(convert_element_type, neg);  convert_element_type = neg = None
        return (sum_1, None, None, None, None, None, None, None, None, convert_element_type_1, add_2, tangents_1, None, None, None)
        