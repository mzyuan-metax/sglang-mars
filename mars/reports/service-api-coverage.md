# 服务 API 接口覆盖清单（service-api-coverage）— sglang-mars

> 五类覆盖之**服务 API 接口**类（sglang HTTP 服务面）。状态四态：支持 ✅ /
> 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 真机 e2e 门禁实证触及的服务面（/health + /generate +
/v1/chat/completions，Qwen3.5-4B tp=1 与 Qwen4-35B-A3B tp=2 双模型实证）；
其余端点（/get_model_info、/v1/completions、multimodal 面等）列 ⏳ 不计分母。

## 覆盖率结论（真机 e2e 既有证据 + 2026-12-25 契约 runner 复跑）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 3 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 3 | — |
| **覆盖率 = 3/(3+0)** | — | **100%**（实证面；⏳ 不计分母） |

## 支持（✅，3 项，真机 e2e 实证）

| 端点 | 验证结果 |
|---|---|
| `GET /health` | 服务健康（serve 冒烟轮询口径） |
| `POST /generate` | Qwen3.5-4B / Qwen4-35B-A3B 生成连贯、temp 0 确定 |
| `POST /v1/chat/completions` | OpenAI 兼容面生成连贯、事实正确（Qwen4-35B-A3B） |

## 不支持（❌，0 项）

无已确认服务 API 能力缺口。

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| /get_model_info | 未门禁实证 | runner serve 步扩展 |
| /v1/completions（legacy） | 未门禁实证 | 同上 |
| multimodal 面（image/video） | Qwen3.5/Qwen4 文本面已证；多模态未门禁 | 多模态模型 + --image-processor-backend pil 复测 |

## 转支持（⬆️）

本轮无。
