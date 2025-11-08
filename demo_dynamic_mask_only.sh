#!/bin/bash
# Optimized script for generating ONLY dynamic masks from long videos
# Designed for 500-frame videos on H100 96GB

# Configuration
INPUT_VIDEO="$1"
OUTPUT_DIR="${2:-./output_masks}"
SEQ_NAME="${3:-video_sequence}"
NUM_FRAMES="${4:-500}"

# Memory-optimized parameters
WINDOW_SIZE=40          # Process 40 frames at a time (adjustable based on your resolution)
WINDOW_OVERLAP=0.3      # 30% overlap between windows
BATCH_SIZE=8            # Smaller batch size for inference
NITER=200               # Fewer iterations to save time

# Image resolution (will be resized to this)
IMAGE_SIZE=512

echo "=========================================="
echo "MonST3R - Dynamic Mask Generation Only"
echo "=========================================="
echo "Input: $INPUT_VIDEO"
echo "Output: $OUTPUT_DIR/$SEQ_NAME"
echo "Frames: $NUM_FRAMES"
echo "Window size: $WINDOW_SIZE"
echo "=========================================="

python demo.py \
  --input_dir "$INPUT_VIDEO" \
  --output_dir "$OUTPUT_DIR" \
  --seq_name "$SEQ_NAME" \
  --num_frames $NUM_FRAMES \
  --window_wise \
  --window_size $WINDOW_SIZE \
  --window_overlap_ratio $WINDOW_OVERLAP \
  --batch_size $BATCH_SIZE \
  --niter $NITER \
  --image_size $IMAGE_SIZE \
  --flow_loss_weight 0.01 \
  --flow_loss_start_iter 0.1 \
  --flow_loss_threshold 25 \
  --silent

echo ""
echo "=========================================="
echo "Processing complete!"
echo "Dynamic masks saved to: $OUTPUT_DIR/$SEQ_NAME/dynamic_mask_*.png"
echo "=========================================="
