# PERF — sglang-mars 性能台账（2026-12-26 优化轮 #17，serve 面首闭环）

> 方法：serve + `/generate` 顺序时延探针（temp=0，max_new_tokens=64，n=10，
> median/p90/min + 生成字符量）。真机：Mars GPU0 pin（flock 口径），sglang-venv
> （sglang 1.0.0+mars3.10.2.6 + triton-mars 3.6.0+mars wheel + hcoplib sgl_kernel）。
> 模型：Qwen3-0.6B（bf16，tp=1）。
> 复现：见文末（bring-up env 链 = 本轮修复栈，AGENTS §性能波次记录同步）。

## serve 基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| server health 就绪 | **98 s**（冷启动，含 JIT 内核编译缓存） |
| /generate 单请求时延（n=10） | median **182.5 ms** / p90 **187.8 ms** / min 181.7 ms |
| 生成字符总量 | 3150（64 token/请求 × 10） |

## 解读与优化结论

1. **单请求 182.5 ms @ 64 token**（含 prefill+decode，0.6B 模型）= 端到端服务面基线；
   时延方差极小（p90-min ≈ 6 ms）——JIT 缓存命中后服务稳定。
2. **冷启动 98 s** 主导项 = JIT 内核编译（rope 等 fused 内核经 cu-bridge→htcc）——
   服务化部署应预热缓存目录（`~/.cache/sglang/jit`）或随镜像预编译。
3. 契约修复链（本轮闭环）：pynvml 8 函数/7 常量/结构体/子类（wheel 线安装口径）+
   triton-mars 规范 wheel 换装（sglang-venv 内上游-triton 就地补丁构建为 load_binary
   None 根因）+ bring-up env 四件（ninja PATH / CUDA_HOME 虚拟工具包 / CPATH cu-bridge
   include / GPU pin）——全部入档 AGENTS。
4. **并发面（2026-12-26 补录，C=4/8/16 × n=32 并发 /generate）**：

| C | wall s | rps | median ms | p95 ms |
|---|---|---|---|---|
| 4 | 3.72 | 8.59 | 213.9 | 2220.4（冷首请求污染——该档含 JIT/队列首包） |
| 8 | 0.93 | **34.53** | 230.3 | 233.3 |
| 16 | 0.71 | **44.99** | 351.9 | 447.2 |

   稳态吞吐随并发爬升（8→16 并发 rps 34.5→45.0，median 230→352 ms 排队延迟换吞吐）；
   C=4 档 p95 离群 = 首请求冷效应（预跑热身后该档应归并稳态带——口径诚实入档）。
5. 多模型面待后续轮。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib
export CUDA_HOME=/home/test/vllm-build/cuda-toolkit   # 虚拟 CUDA 工具包（nvcc shim）
export CPATH=/home/test/cu-bridge/CUDA_DIR/include    # __macro_htcc.h 等 htcc 宏头
export PATH=<fa-venv>/bin:$PATH                       # ninja
CUDA_VISIBLE_DEVICES=<idle-gpu> python -m sglang.launch_server \
  --model-path <hf-dir> --host 127.0.0.1 --port 31000
# 探针 = 顺序 /generate n=10（temp 0, max_new_tokens 64）计 median/p90/min
```
