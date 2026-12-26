# 函数 API / 算子覆盖清单（api-coverage）— sglang-mars

> 五类覆盖之**函数 API/算子**类。状态四态同上；分母口径头部声明。

## 覆盖率结论（真机既有证据 + 2026-12-25 契约 runner 复跑）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 5 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 0 | — |
| **覆盖率 = 5/(5+0)** | — | **100%**（hcoplib 命名空间算子门禁面） |

## 支持（✅，hcoplib `torch.ops.sgl_kernel.*` 命名空间，runner env 步门禁）

| 算子 | 验证方式 |
|---|---|
| fused_add_rmsnorm | hcoplib._C 在位（import 后命名空间核验） |
| gelu_and_mul | 同上 + triton-mars 广度套件 |
| silu_and_mul | 同上 |
| concat_mla_k | 同上 |
| rms_norm_dynamic_per_token_quant_custom | 同上 |

## 佐证面（不计分母）

- triton-mars 3.6 功能套件 16/16 maxdiff=0（elementwise/row-reduction/tl.dot/
  softmax/atomics/matmul × num_warps）。
- JIT CUDA 内核经 cu-bridge（nvcc→cucc→htcc）编译在位；htcc 拒绝的 inline-PTX
  helper 走 `__HPCC__` 软件回退（activation/route_warp/softmax/qsa_indexer）。
- 64KB smem 注意力 tile 分支（extend/decode/QSA/GDN）真机生成实证。

## 不支持（❌，0 项）/ 转支持（⬆️）

无。
