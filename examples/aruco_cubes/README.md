# ArUco 码 + bi_aruco_cubes 遥操

## 打印码纸

打开 **`markers/aruco_bi_cubes_print.pdf`**（或 `markers/a4_sheets/` 下的 PNG）。

| 页 | 内容 | 尺寸 |
|----|------|------|
| 1 | 桌面原点 ID `0` | 60 mm |
| 2 | 左立方体 ID `1–6` | 60 mm（黑方块） |
| 3 | 右立方体 ID `7–12` | 60 mm（黑方块） |

物理立方体边长默认 **80 mm**（面心 60 mm 码 + 两侧约 10 mm 白边）。配置：`cube_length_m=0.06`，`cube_half_size_m=0.04`。

字典：**`DICT_4X4_50`**。打印时选 **100% / 实际大小**。

重新生成：

```bash
python examples/aruco_cubes/generate_markers.py
```

---

## 贴法

跟踪器使用 **24 角点立方体模型**。面别（ID→面）必须贴对；面内旋转可以：

- **严格按下方朝向贴**（yaw=0，可不标定），或
- **任意面内旋转**，再用「面 yaw 标定」自动求出 0/90/180/270°。

### 立方体坐标轴（右手系）

握住立方体，使：

- **+Z** = 顶面（平放在桌上时朝上）
- **+X** = 前方（在立方体上永久标记一个方向）
- **+Y** = 左方（与 +X、+Z 构成右手系）

贴码前先用记号笔在立方体上标出 `+X`。

### 面 → ID

| 面 | 含义 | 左立方体 ID | 右立方体 ID |
|----|------|-------------|-------------|
| +Z | 顶 | 1 | 7 |
| -Z | 底 | 2 | 8 |
| +X | 前 | 3 | 9 |
| -X | 后 | 4 | 10 |
| +Y | 左 | 5 | 11 |
| -Y | 右 | 6 | 12 |

### 每面的旋转（可选：不标定则必做）

打印卡片上标有如 `LEFT +Z`。**印刷文字的“朝上”= marker 局部 +Y。**

不标定、直接用默认模型时：

1. 印刷面朝外（不要镜像）。
2. 黑色方块居中贴在面上（约 60 mm）。
3. 面内旋转使 marker **+Y** 指向下表：

| 面 | Marker +Y（标签朝上）指向立方体轴 |
|----|-----------------------------------|
| **+Z 顶** | **+Y** |
| **-Z 底** | **-Y** |
| **+X / -X / +Y / -Y**（侧面） | **+Z**（朝顶面） |

### 原点 ID 0

平贴在桌面上，印刷面朝向相机。若以后要用桌面坐标系轴，建议纸张长边与工作空间 +X 对齐；若只做遥操增量，锁定后任意固定偏航都可以。

---

## 面 yaw 标定（推荐：贴码可不严格对齐）

前提：面别正确；面内可随便转。脚本对每面在 `{0,90,180,270}` 穷举，用多面同见帧的重投影误差选最优。

### 1. 标定左立方体

```bash
mkdir -p examples/aruco_cubes/calib

PYTHONPATH=src python examples/aruco_cubes/calibrate_cube_yaw.py \
  --hand left \
  --out examples/aruco_cubes/calib/left_yaws.json \
  --cube_mm=60 --cube_body_mm=80
```


窗口操作：

1. 手持左立方体，尽量让 **≥2 面** 同时被看到。
2. 转到不同姿态，按 **`s`** 采样（建议 20+ 帧，覆盖尽量多面）。
3. 按 **`c`** 跑搜索；看平均重投影误差（理想大约 **小于 3 px**）。
4. 按 **`w`** 写入 JSON；**`q`** 退出。

### 2. 标定右立方体

```bash
PYTHONPATH=src python examples/aruco_cubes/calibrate_cube_yaw.py \
  --hand right \
  --out examples/aruco_cubes/calib/right_yaws.json \
  --cube_mm=60 --cube_body_mm=80
```

Orbbec 指定序列号：加 `--serial=YOUR_SERIAL`。OpenCV：`--camera_type=opencv --opencv_index=0`。

### 3. 加载标定做可视化测试

```bash
# 先放好桌面原点 ID0，再移动立方体
PYTHONPATH=src python examples/aruco_cubes/viz_bi_aruco_cubes.py \
  --left_calib=examples/aruco_cubes/calib/left_yaws.json \
  --right_calib=examples/aruco_cubes/calib/right_yaws.json \
  --cube_mm=60 --cube_body_mm=80
```

检查（HUD 上可直接看）：

- 立方体坐标轴是否“粘”在立方体上、转立方体时不乱跳。
- `src` 多为 `detect`；遮挡时可为 `fuse` / `track` / `hold`。
- `faces` / `err`(重投影 px) / `gnd`(距上次完整解码的帧数)。
- `rx`（夹爪）、`ry` / `|ry|`（clutch）；放平 clutch ON，倾倒 OFF。

按键：`q` 退出，`o` 清除原点锁定。

### 4. Teleop 使用标定

```text
--teleop.type=bi_aruco_cubes
--teleop.cube_length_m=0.06
--teleop.cube_half_size_m=0.04
--teleop.left_calibration_path=examples/aruco_cubes/calib/left_yaws.json
--teleop.right_calibration_path=examples/aruco_cubes/calib/right_yaws.json
--teleop.camera.type=orbbec
```

未指定路径时，默认所有面 yaw=0（即 README 名义贴法）。

---

## 可视化测试（不加载标定）

```bash
lerobot-find-cameras orbbec

PYTHONPATH=src python examples/aruco_cubes/viz_bi_aruco_cubes.py
PYTHONPATH=src python examples/aruco_cubes/viz_bi_aruco_cubes.py --serial=YOUR_SERIAL
PYTHONPATH=src python examples/aruco_cubes/viz_bi_aruco_cubes.py --camera_type=opencv --opencv_index=0
```

### 控制映射

- **原点**：清晰检出 ID0 → 锁定 `T_cam_origin`（`live`）；遮挡 → 复用（`held`）。
- **内参**：Orbbec 连接时加载出厂彩色 `K`；需要时可用 `--fx/--fy/--cx/--cy` 覆盖。
- **立方体跟踪**：完整解码作 grounding；记忆位姿 + 光流/模板/半遮挡可见角精炼；每帧限步防跳变；再不行 hold。
- **Clutch（`ry`）**：放平 → 开；大倾角 → 关（滞回）；engage 时重对齐增量归零。
- **夹爪（`rx`）**：放平 → 开（`1`）；倾斜 → 向 `0` 闭合。

## Teleoperator

```text
src/lerobot/teleoperators/bi_aruco_cubes/
```

CLI 类型：`--teleop.type=bi_aruco_cubes`，相机例如 `--teleop.camera.type=orbbec`。
