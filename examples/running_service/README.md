# Action-chunk 推理服务 v0.1

这个目录提供一套“策略服务端 + 机器人执行端”的部署示例：

- 服务端加载 ACT 或 PI05 checkpoint，通过统一的 HTTP v1 协议返回 action chunk。
- 执行端采集 `top`、`wrist` 两路图像和关节状态，将观测发送到本地服务或阿里云 EAS。
- 支持单臂 `crp_arm`（6 维关节状态、7 维动作）和双臂 `bi_crp_arm`（12 维关节状态、14 维动作）。
- 当前执行方式是 **no RTC**：请求一个完整 chunk，依次执行完，再请求下一个 chunk。

## 目录结构

```text
running_service/
├── base_pipe/
│   ├── http_service_base.py       # HTTP 协议、观测解码、服务端公共逻辑
│   └── no_rtc_executor_base.py    # HTTP 客户端、机器人创建、chunk 顺序执行
├── act/
│   ├── act_http_server.py         # ACT 服务端入口
│   └── act_no_rtc.py              # ACT 执行端入口
└── pi05/
    ├── pi05_http_server.py        # PI05 服务端入口
    ├── pi05_no_rtc.py             # PI05 执行端入口
    └── pi05_local_executor.py     # 固定连接 localhost:8002 的快捷入口
```

`base_pipe` 中的文件是公共实现，不应直接运行。

## 前置条件

CRP 驱动依赖项目根目录作为当前工作目录。所有命令都必须从仓库根目录运行：

```bash
cd /path/to/lerobot
uv sync --locked
```

每个新终端还需要将示例目录加入 `PYTHONPATH`，但不要离开项目根目录：

```bash
export PYTHONPATH="$PWD/examples/running_service${PYTHONPATH:+:$PYTHONPATH}"
```

执行真机前还需要：

- CRP 控制器网络可达。
- `top` 和 `wrist` 摄像头可被 OpenCV 打开；默认设备编号分别为 `6` 和 `14`。
- checkpoint 的输入特征必须包含 `observation.images.top`、`observation.images.wrist` 和一个 `STATE` 特征。
- 双臂模式需要有效的 CRP SDK `license.key`，可通过 `--license_path` 指定。
- 急停可用，机械臂工作空间内没有人员或障碍物。

## 快速开始

服务端和执行端通常分别在两个终端运行。两个终端都必须停留在项目根目录，并分别设置上面的 `PYTHONPATH`。

### ACT 本地服务

终端 1：

```bash
uv run python -m act.act_http_server \
  --host 127.0.0.1 \
  --port 8000 \
  --policy_path /path/to/act/checkpoint \
  --device cuda
```

终端 2，连接单臂：

```bash
uv run python -m act.act_no_rtc \
  --server http://127.0.0.1:8000 \
  --robot_type crp_arm \
  --robot_address 192.168.0.100 \
  --fps 30 \
  --steps 180
```



### PI05 本地服务

PI05 需要非空语言任务。任务既可以通过服务端 `--task` 设置默认值，也可以由执行端逐次提供。

终端 1：

```bash
uv run python -m pi05.pi05_http_server \
  --host 127.0.0.1 \
  --port 8002 \
  --policy_path /path/to/pi05/checkpoint \
  --device cuda \
  --task "pick up the cube"
```

终端 2，使用本地快捷入口：

```bash
uv run python -m pi05.pi05_local_executor \
  --task "pick up the cube" \
  --robot_type crp_arm \
  --robot_address 192.168.0.100 \
  --fps 30 \
  --steps 180
```

也可以使用通用入口，并显式指定 `--server http://127.0.0.1:8002`。

### 双臂执行

ACT 和 PI05 都支持 `bi_crp_arm`。以下以 PI05 为例：

```bash
uv run python -m pi05.pi05_no_rtc \
  --server http://127.0.0.1:8002 \
  --task "pick up the cube" \
  --robot_type bi_crp_arm \
  --left_arm_ip 192.168.0.101 \
  --right_arm_ip 192.168.0.100 \
  --license_path /path/to/license.key \
  --fps 30 \
  --steps 180
```

对应的 checkpoint 必须输出 14 维动作。ACT 双臂只需将入口改为 `act.act_no_rtc` 并去掉 `--task`。

### 连接阿里云 EAS

执行端可以通过参数或环境变量连接 EAS：

```bash
export EAS_ENDPOINT="https://your-eas-host/api/predict/..."
export EAS_TOKEN="your-token"

uv run python -m pi05.pi05_no_rtc \
  --task "pick up the cube" \
  --robot_type crp_arm \
  --robot_address 192.168.0.100
```

也可以直接传入 `--server "$EAS_ENDPOINT" --token "$EAS_TOKEN"`。当地址包含 `/api/predict/` 时，执行端要求 token 非空。EAS 部署必须转发本节下方列出的三个 HTTP 路由。

### Mock 联调

Mock 模式不加载 checkpoint，可用于检查服务启动、协议和 metadata：

```bash
uv run python -m act.act_http_server \
  --host 127.0.0.1 \
  --port 8000 \
  --mock \
  --mock_robot_type crp_arm \
  --chunk_size 50
```

检查服务：

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metadata
```

Mock 会生成运动动作，并不是“零动作”或安全仿真。执行端默认拒绝把 mock 动作发送到真机；只有在受控台架确认风险后，才可显式添加 `--allow_mock_server`。

## HTTP v1 协议

服务提供以下路由：

- `GET /health`：返回 `{"status":"ok"}`。
- `GET /metadata`：返回协议版本、策略类型、输入特征、动作维度、chunk 大小和 mock 标记。
- `POST /predict`：接收一次观测并返回一个二维 action chunk。

`POST /predict` 请求的核心结构：

```json
{
  "protocol_version": 1,
  "sequence_id": 0,
  "captured_at_ns": 1234567890,
  "actions_per_chunk": 50,
  "observation": {
    "observation.images.top": {
      "encoding": "jpeg",
      "data": "<base64>"
    },
    "observation.images.wrist": {
      "encoding": "jpeg",
      "data": "<base64>"
    },
    "observation.state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  },
  "task": "pick up the cube"
}
```

`task` 只用于 PI05。观测 key 和 shape 必须与 `/metadata` 的 `input_features` 完全一致。图像在线上使用 RGB JPEG + base64，状态使用 JSON 数组。

响应的核心结构：

```json
{
  "protocol_version": 1,
  "sequence_id": 0,
  "actions": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
  "action_dim": 7,
  "server_ms": 12.3
}
```

PI05 响应还会包含实际使用的 `task`，模型提供子任务预测时还会包含 `predicted_subtask`。非法请求返回 HTTP 400，推理异常返回 HTTP 500。POST body 默认上限为 8 MiB，可用服务端 `--max_body_mb` 调整。

## 常用参数

服务端：

- `--policy_path`：本地 checkpoint 路径；不会自动从 Hugging Face Hub 下载。
- `--mock`：不加载 checkpoint，与 `--policy_path` 二选一。
- `--device`：推理设备，如 `cuda` 或 `cpu`。
- `--chunk_size`：仅在 mock 模式下生效。
- `--latency_ms`：人为增加服务端延迟，用于测试。
- `--max_body_mb`：单次请求体积上限。

执行端：

- `--steps 180`：最多执行的 action 行数；`0` 表示持续运行到 Ctrl+C。
- `--fps 30`：action 行的发送频率，不是 chunk 请求频率。
- `--actions_per_chunk`：每次请求的 action 数；`0` 使用服务端 metadata 默认值。
- `--request_timeout`：单次 HTTP 请求超时秒数。
- `--top_camera`、`--wrist_camera`：OpenCV 摄像头编号。
- `--jpeg_quality`：上传图像的 JPEG 质量。
- `--speed_ratio`：连接机器人时设置的速度比例。
- `--no-print-action-chunks`：不打印完整动作块。
- `--skip_confirm`：跳过上电前人工确认，仅适合已经具备等效安全联锁的自动化环境。

可运行 `uv run python -m <模块> --help` 查看完整参数和默认值。

## 功能边界

当前版本明确不覆盖以下场景：

- **不是实时 chunking（RTC）**：推理期间机器人不会消费上一 chunk，网络和推理延迟会直接形成停顿。
- **不支持任意机器人**：执行端只实现 `crp_arm` 和 `bi_crp_arm` 的状态、动作映射。
- **相机布局固定**：执行端要求 `top`、`wrist` 两路 RGB 输入，不支持自动适配其他相机名称或数量。
- **特征类型有限**：执行端只提供 `VISUAL` 和 `STATE`，其他 checkpoint 输入类型会被拒绝。
- **动作输出有限**：策略配置必须只有一个 output feature，维度必须是单臂 7 或双臂 14。
- **本地服务无鉴权、无 TLS**：`Authorization` 仅用于访问 EAS；本地 HTTP server 不校验 token，不应直接暴露到公网。
- **推理实际串行**：HTTP server 可接收并发连接，但策略推理由进程内锁串行执行。
- **checkpoint 仅从本地加载**：`local_files_only=True`，路径错误或文件不完整会直接启动失败。
- **没有重试和断点恢复**：请求、相机或机器人调用失败时，本轮执行结束并断开机器人。
- **没有仿真器**：mock 只替代策略推理，不替代摄像头、机器人或安全控制器。

本目录提供统一 HTTP 协议和 CRP/bi-CRP no-RTC 执行入口。

## 安全行为

执行端在连接机器人之前会：

1. 检查 `/health` 和 `/metadata`。
2. 校验协议版本与策略类型。
3. 校验 checkpoint 动作维度与机器人类型。
4. 默认拒绝 mock 服务。
5. 打印服务器、机器人、摄像头、频率和步数，并等待 Enter 确认。

这些检查不能替代限位、碰撞检测、急停、低速首跑和现场风险评估。

## 常见问题

- `ModuleNotFoundError: act/pi05/base_pipe`：当前目录不是项目根目录，或当前终端没有设置上述 `PYTHONPATH`。
- `Choose exactly one of --mock or --policy_path`：必须且只能选择 mock 或真实 checkpoint。
- `PI05 requires a non-empty language task`：执行端和服务端都没有提供非空任务。
- `Observation key mismatch`：checkpoint 输入特征与执行端提供的 top、wrist、state 不一致。
- `action must be 7-D/14-D`：checkpoint、`--mock_robot_type` 或 `--robot_type` 不匹配。
- 相机 shape 不匹配：摄像头实际输出分辨率与 checkpoint 的 CHW shape 不一致。
- EAS token 错误：确认 `EAS_ENDPOINT`、`EAS_TOKEN` 以及平台要求的 Authorization 格式。
- 请求体超过限制：降低 `--jpeg_quality`，或增大服务端 `--max_body_mb`。
- 双臂连接失败：确认左右臂 IP 不相同、控制器可达，并检查 `license.key`。
