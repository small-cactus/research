class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[2, 132, 256]", arg1_1: "bf16[2, 132, 256]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:521 in _gated_fuse, code: eps = u - u_hat
        sub: "bf16[2, 132, 256]" = torch.ops.aten.sub.Tensor(arg0_1, arg1_1);  arg1_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:522 in _gated_fuse, code: e_int = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]
        mul: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub, sub);  sub = None
        mean: "bf16[2, 132, 1]" = torch.ops.aten.mean.dim(mul, [-1], True);  mul = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:597 in _gated_fuse, code: phi = (u * u).mean(dim=-1, keepdim=True)              # [B,T,1]
        mul_1: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(arg0_1, arg0_1);  arg0_1 = None
        mean_1: "bf16[2, 132, 1]" = torch.ops.aten.mean.dim(mul_1, [-1], True);  mul_1 = None
        return (mean_1, mean)
        