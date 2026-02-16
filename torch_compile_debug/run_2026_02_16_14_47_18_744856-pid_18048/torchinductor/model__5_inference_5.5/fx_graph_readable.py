class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 132, 1]", arg1_1: "f32[2, 132, 1]", arg2_1: "f32[2, 132, 1]", arg3_1: "f32[2, 132, 1]", arg4_1: "f32[2, 132, 1]", arg5_1: "f32[2, 132, 1]", arg6_1: "f32[2, 132, 1]", arg7_1: "f32[2, 132, 1]", arg8_1: "f32[2, 132, 1]", arg9_1: "bf16[2, 132, 256]", arg10_1: "bf16[2, 132, 256]", arg11_1: "f32[2, 132, 256]", arg12_1: "f32[2, 132, 1]", arg13_1: "bf16[2, 132, 1]", arg14_1: "bf16[2, 132, 1]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:654 in torch_dynamo_resume_in__gated_fuse_at_607, code: u_fused = u_hat + K_apply * (u - u_hat)
        sub: "bf16[2, 132, 256]" = torch.ops.aten.sub.Tensor(arg9_1, arg10_1);  arg9_1 = None
        mul: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(arg0_1, sub);  sub = None
        add: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(arg10_1, mul);  arg10_1 = mul = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:655 in torch_dynamo_resume_in__gated_fuse_at_607, code: s_new = s + u_fused
        add_1: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(arg11_1, add);  arg11_1 = add = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:658 in torch_dynamo_resume_in__gated_fuse_at_607, code: "e_mean": e.mean().detach(),
        mean: "f32[]" = torch.ops.aten.mean.default(arg12_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:659 in torch_dynamo_resume_in__gated_fuse_at_607, code: "e_int_mean": e_int.mean().detach(),
        mean_1: "bf16[]" = torch.ops.aten.mean.default(arg13_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:660 in torch_dynamo_resume_in__gated_fuse_at_607, code: "phi_mean": phi.mean().detach(),
        mean_2: "bf16[]" = torch.ops.aten.mean.default(arg14_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:661 in torch_dynamo_resume_in__gated_fuse_at_607, code: "z2_mean": z2_seq.mean().detach(),
        mean_3: "f32[]" = torch.ops.aten.mean.default(arg1_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:662 in torch_dynamo_resume_in__gated_fuse_at_607, code: "K_mean": K_seq.mean().detach(),
        mean_4: "f32[]" = torch.ops.aten.mean.default(arg0_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:663 in torch_dynamo_resume_in__gated_fuse_at_607, code: "c_mean": c_seq.mean().detach(),
        mean_5: "f32[]" = torch.ops.aten.mean.default(arg2_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:664 in torch_dynamo_resume_in__gated_fuse_at_607, code: "R_minus_mean": Rm_seq.mean().detach(),
        mean_6: "f32[]" = torch.ops.aten.mean.default(arg3_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:665 in torch_dynamo_resume_in__gated_fuse_at_607, code: "R_plus_mean": Rp_seq.mean().detach(),
        mean_7: "f32[]" = torch.ops.aten.mean.default(arg4_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:666 in torch_dynamo_resume_in__gated_fuse_at_607, code: "P_mean": P_seq.mean().detach(),
        mean_8: "f32[]" = torch.ops.aten.mean.default(arg5_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:667 in torch_dynamo_resume_in__gated_fuse_at_607, code: "M_mean": M_seq.mean().detach(),
        mean_9: "f32[]" = torch.ops.aten.mean.default(arg6_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:668 in torch_dynamo_resume_in__gated_fuse_at_607, code: "V_mean": V_seq.mean().detach(),
        mean_10: "f32[]" = torch.ops.aten.mean.default(arg7_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:669 in torch_dynamo_resume_in__gated_fuse_at_607, code: "E_mean": E_seq.mean().detach(),
        mean_11: "f32[]" = torch.ops.aten.mean.default(arg8_1)
        return (add_1, mean, mean_1, mean_2, mean_3, mean_4, mean_5, mean_6, mean_7, mean_8, mean_9, mean_10, mean_11, arg12_1, arg13_1, arg14_1, arg1_1, arg0_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1)
        