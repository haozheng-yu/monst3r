# MonST3R - 动态掩码生成优化指南

这个文档专门针对处理长视频（如500帧）时遇到的 OOM (Out of Memory) 问题。

## 问题说明

当处理长视频（如500帧）时，MonST3R 的默认 batchify 模式会尝试将所有帧加载到 GPU 内存中，导致 OOM。

你的配置：
- GPU: H100 96GB
- 视频: 500帧，480x360 分辨率
- 目标: 只需要 dynamic mask 输出

## 解决方案

我为你创建了两个优化脚本：

### 方案 1: Bash 脚本 (推荐用于快速测试)

```bash
./demo_dynamic_mask_only.sh <视频路径> <输出目录> <序列名> <帧数>
```

**示例：**
```bash
./demo_dynamic_mask_only.sh video.mp4 ./output my_video 500
```

### 方案 2: Python 脚本 (推荐用于自定义配置)

```bash
python demo_mask_only.py \
  --input video.mp4 \
  --output_dir ./output \
  --seq_name my_video \
  --num_frames 500 \
  --window_size 50 \
  --disable_sam2
```

## 关键优化参数

### 1. Window-wise 处理（最重要！）

```bash
--window_wise                    # 启用窗口处理模式
--window_size 50                 # 每次处理50帧（可调整）
--window_overlap_ratio 0.3       # 窗口之间 30% 重叠
```

**针对你的情况（500帧，480x360，H100 96GB）：**
- 推荐 `window_size`: **50-60** 帧
- 预期内存使用: **15-25GB** (远低于 96GB)

### 2. 减少内存使用

```bash
--batch_size 8                   # 降低推理批大小
--disable_sam2                   # 禁用 SAM2 细化 (节省 ~2GB)
--image_size 512                 # 图像大小 (可降至 224 进一步节省)
```

### 3. 优化速度

```bash
--niter 200                      # 减少优化迭代次数（默认300）
--flow_loss_weight 0.01          # 光流损失权重
```

## 完整示例命令

### 基础配置（推荐）

```bash
python demo_mask_only.py \
  --input /path/to/your/video.mp4 \
  --output_dir ./output_masks \
  --seq_name my_500frame_video \
  --num_frames 500 \
  --window_size 50 \
  --window_overlap_ratio 0.3 \
  --batch_size 8 \
  --niter 200 \
  --image_size 512
```

**预期：**
- 内存使用: ~20GB
- 处理时间: ~30-60分钟（取决于GPU）
- 输出: 500个 dynamic mask PNG 文件

### 极致省内存配置

```bash
python demo_mask_only.py \
  --input /path/to/your/video.mp4 \
  --output_dir ./output_masks \
  --seq_name my_500frame_video \
  --num_frames 500 \
  --window_size 30 \
  --window_overlap_ratio 0.3 \
  --batch_size 4 \
  --niter 150 \
  --image_size 224 \
  --disable_sam2 \
  --skip_depth_save
```

**预期：**
- 内存使用: ~10-15GB
- 处理速度更快
- 输出质量略低，但通常足够

### 高质量配置（如果内存充足）

```bash
python demo_mask_only.py \
  --input /path/to/your/video.mp4 \
  --output_dir ./output_masks \
  --seq_name my_500frame_video \
  --num_frames 500 \
  --window_size 75 \
  --window_overlap_ratio 0.3 \
  --batch_size 12 \
  --niter 300 \
  --image_size 512
```

**预期：**
- 内存使用: ~30-40GB
- 最高质量的 dynamic mask
- SAM2 细化启用

## 输出文件

处理完成后，你会在 `<output_dir>/<seq_name>/` 目录下找到：

```
output_masks/my_video/
├── dynamic_mask_0.png          # 第0帧的动态掩码
├── dynamic_mask_1.png          # 第1帧的动态掩码
├── ...
├── dynamic_mask_499.png        # 第499帧的动态掩码
├── pred_traj.txt               # 相机轨迹（TUM格式）
├── pred_intrinsics.txt         # 相机内参
└── frame_*.png                 # RGB帧（参考用）
```

**动态掩码说明：**
- 白色（255）= 动态物体
- 黑色（0）= 静态背景

## 内存优化原理

### Window-wise 模式如何工作

```
视频: [Frame 0] [Frame 1] ... [Frame 499]

传统 batchify 模式:
  └─> 一次性加载所有 500 帧 ❌ OOM!

Window-wise 模式:
  Window 1: [Frame 0-49]    ✓ 处理完成
  Window 2: [Frame 35-84]   ✓ 处理完成 (30% 重叠)
  Window 3: [Frame 70-119]  ✓ 处理完成
  ...
  Window N: [Frame 450-499] ✓ 处理完成
```

每个窗口独立优化，只有当前窗口在 GPU 内存中。

### Dynamic Mask 计算流程

1. **加载视频帧** → 调整大小到 512x512
2. **模型推理** → 预测深度和相机位姿
3. **计算光流** (RAFT) → 检测实际运动
4. **计算自我运动流** (从深度+位姿) → 预期的相机运动
5. **计算差异** → 光流 - 自我运动流 = 动态物体
6. **SAM2 细化** (可选) → 时间一致性优化

## 故障排除

### 仍然遇到 OOM？

1. **减小 window_size**:
   ```bash
   --window_size 30  # 或更小
   ```

2. **禁用 SAM2**:
   ```bash
   --disable_sam2
   ```

3. **降低图像分辨率**:
   ```bash
   --image_size 224
   ```

4. **减小批大小**:
   ```bash
   --batch_size 4  # 或甚至 2
   ```

### 处理速度太慢？

1. **减少迭代次数**:
   ```bash
   --niter 150  # 默认 300
   ```

2. **增大窗口大小**（如果内存允许）:
   ```bash
   --window_size 75
   ```

3. **跳过深度图保存**:
   ```bash
   --skip_depth_save
   ```

### 质量不够好？

1. **启用 SAM2 细化**:
   ```bash
   # 不要使用 --disable_sam2
   ```

2. **调整运动掩码阈值**:
   ```bash
   --motion_mask_threshold 0.3  # 降低阈值，检测更多动态物体
   # 或
   --motion_mask_threshold 0.4  # 提高阈值，只检测明显的动态物体
   ```

3. **增加迭代次数**:
   ```bash
   --niter 300
   ```

## 参数速查表

| 参数 | 默认值 | 推荐范围 | 影响 |
|------|--------|----------|------|
| `window_size` | 40 | 30-75 | 更大=更慢但更好，更小=更快但质量略低 |
| `batch_size` | 8 | 4-16 | 更大=更快但占用更多内存 |
| `niter` | 200 | 150-300 | 更多=质量更好但更慢 |
| `image_size` | 512 | 224-512 | 更大=质量更好但占用更多内存 |
| `motion_mask_threshold` | 0.35 | 0.2-0.5 | 更低=检测更多动态物体 |

## 性能预估（H100 96GB）

| 配置 | 内存使用 | 处理时间 | 质量 |
|------|----------|----------|------|
| 极致省内存 | ~12GB | ~20分钟 | 中等 |
| 推荐配置 | ~20GB | ~40分钟 | 高 |
| 高质量 | ~35GB | ~60分钟 | 最高 |

## 使用原始 demo.py（不推荐用于长视频）

如果你想使用原始的 `demo.py`，必须添加这些参数：

```bash
python demo.py \
  --input_dir /path/to/video.mp4 \
  --output_dir ./output \
  --seq_name my_video \
  --num_frames 500 \
  --window_wise \                # 必须！
  --window_size 50 \             # 必须！
  --window_overlap_ratio 0.3 \
  --batch_size 8 \
  --niter 200
```

但 `demo_mask_only.py` 已经为你优化好了，更推荐使用。

## 下一步

1. 运行基础配置命令
2. 检查 `dynamic_mask_*.png` 输出
3. 如果内存不足，调整 `window_size` 和 `batch_size`
4. 如果质量不够，调整 `motion_mask_threshold`

## 技术支持

如果遇到其他问题：
1. 检查 GPU 内存使用: `nvidia-smi`
2. 查看详细日志（移除 `--silent` 标志）
3. 尝试更小的测试视频（如100帧）确认配置
