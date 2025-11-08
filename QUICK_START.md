# Quick Start - Dynamic Mask Generation for Long Videos

## For Your Specific Case (500 frames, 480x360, H100 96GB)

### Option 1: One-liner (Bash Script)

```bash
./demo_dynamic_mask_only.sh /path/to/video.mp4 ./output my_video 500
```

### Option 2: Recommended Python Command

```bash
python demo_mask_only.py \
  --input /path/to/video.mp4 \
  --output_dir ./output_masks \
  --seq_name my_video \
  --num_frames 500 \
  --window_size 50 \
  --batch_size 8
```

**Expected Results:**
- Memory usage: ~20GB (safe for your 96GB H100)
- Processing time: ~30-40 minutes
- Output: 500 dynamic mask PNG files in `./output_masks/my_video/`

### If You Still Get OOM:

```bash
python demo_mask_only.py \
  --input /path/to/video.mp4 \
  --output_dir ./output_masks \
  --seq_name my_video \
  --num_frames 500 \
  --window_size 30 \
  --batch_size 4 \
  --disable_sam2
```

## All Available Options

```bash
python demo_mask_only.py --help
```

## Understanding the Output

After processing, check: `./output_masks/my_video/dynamic_mask_*.png`

- White pixels (255) = Dynamic objects
- Black pixels (0) = Static background

## Key Parameters Cheat Sheet

| Need to... | Use this |
|------------|----------|
| Use less memory | `--window_size 30 --batch_size 4 --disable_sam2` |
| Process faster | `--niter 150 --window_size 60` |
| Better quality | `--niter 300` (remove `--disable_sam2`) |
| Detect more motion | `--motion_mask_threshold 0.25` |
| Detect less motion | `--motion_mask_threshold 0.45` |

## Read the Full Guide

See [DYNAMIC_MASK_README.md](DYNAMIC_MASK_README.md) for detailed explanations and troubleshooting.
