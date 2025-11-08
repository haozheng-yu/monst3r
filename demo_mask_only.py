#!/usr/bin/env python3
"""
Optimized demo for generating ONLY dynamic masks from long videos.
Minimizes memory usage and skips unnecessary outputs.

Usage:
    python demo_mask_only.py --input video.mp4 --output_dir ./output --seq_name my_video --num_frames 500

For 500 frames @ 480x360 on H100 96GB:
    - Window size: 40-60 frames (adjustable)
    - Expected memory: 15-25GB
    - SAM2 refinement: Optional (saves ~2GB if disabled)
"""

import argparse
import os
import torch
import numpy as np
import copy
import cv2
from tqdm import tqdm

from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.image_pairs import make_pairs
from dust3r.utils.image import load_images, enlarge_seg_masks
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

torch.backends.cuda.matmul.allow_tf32 = True

def get_args_parser():
    parser = argparse.ArgumentParser(description='Generate dynamic masks from video with minimal memory usage')

    # Required arguments
    parser.add_argument("--input", type=str, required=True, help="Path to input video or image directory")
    parser.add_argument("--output_dir", type=str, default='./output_masks', help="Output directory")
    parser.add_argument("--seq_name", type=str, default='video', help="Sequence name")

    # Video processing
    parser.add_argument('--num_frames', type=int, default=500, help='Number of frames to process')
    parser.add_argument('--fps', type=int, default=0, help='FPS for video sampling (0 = use all frames)')
    parser.add_argument("--image_size", type=int, default=512, help="Image resize dimension")

    # Memory optimization
    parser.add_argument('--window_size', type=int, default=40, help='Window size for processing')
    parser.add_argument('--window_overlap_ratio', type=float, default=0.3, help='Window overlap ratio')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference')

    # Optimization settings
    parser.add_argument('--niter', type=int, default=200, help='Number of optimization iterations')
    parser.add_argument('--flow_loss_weight', type=float, default=0.01, help='Flow loss weight')
    parser.add_argument('--flow_loss_start_iter', type=float, default=0.1, help='When to start flow loss')
    parser.add_argument('--flow_loss_threshold', type=float, default=25, help='Flow loss threshold')
    parser.add_argument('--motion_mask_threshold', type=float, default=0.35, help='Motion mask threshold')

    # Memory saving options
    parser.add_argument('--disable_sam2', action='store_true', help='Disable SAM2 refinement (saves ~2GB)')
    parser.add_argument('--skip_pointcloud', action='store_true', help='Skip pointcloud generation (saves memory)')
    parser.add_argument('--skip_depth_save', action='store_true', help='Skip saving depth maps (saves disk space)')

    # Model
    parser.add_argument("--weights", type=str, default='checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth',
                        help="Path to model weights")
    parser.add_argument("--model_name", type=str, default='Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt',
                        help="Model name for download")
    parser.add_argument("--device", type=str, default='cuda', help="Device")

    return parser

def process_video_for_masks(args):
    """Process video and generate dynamic masks with minimal memory usage"""

    print("="*60)
    print("MonST3R - Dynamic Mask Generation (Memory Optimized)")
    print("="*60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output_dir}/{args.seq_name}")
    print(f"Frames: {args.num_frames}")
    print(f"Window size: {args.window_size}")
    print(f"Window overlap: {args.window_overlap_ratio}")
    print(f"Image size: {args.image_size}")
    print(f"SAM2 refinement: {'DISABLED' if args.disable_sam2 else 'ENABLED'}")
    print("="*60)

    # Create output directory
    save_folder = f'{args.output_dir}/{args.seq_name}'
    os.makedirs(save_folder, exist_ok=True)

    # Load model
    print("\n[1/5] Loading model...")
    if args.weights and os.path.exists(args.weights):
        weights_path = args.weights
    else:
        weights_path = args.model_name

    model = AsymmetricCroCo3DStereo.from_pretrained(weights_path).to(args.device)
    model.eval()

    # Load images
    print("\n[2/5] Loading images...")
    if os.path.isdir(args.input):
        input_files = [os.path.join(args.input, fname) for fname in sorted(os.listdir(args.input))]
    else:
        input_files = [args.input]

    imgs = load_images(input_files, size=args.image_size, verbose=True,
                       fps=args.fps, num_frames=args.num_frames)

    print(f"Loaded {len(imgs)} frames")

    if len(imgs) == 1:
        imgs = [imgs[0], copy.deepcopy(imgs[0])]
        imgs[1]['idx'] = 1

    # Create pairs
    print("\n[3/5] Creating image pairs...")
    scenegraph_type = f"swinstride-5-noncyclic"
    pairs = make_pairs(imgs, scene_graph=scenegraph_type, prefilter=None, symmetrize=True)
    print(f"Created {len(pairs)} pairs")

    # Run inference
    print("\n[4/5] Running model inference...")
    output = inference(pairs, model, args.device, batch_size=args.batch_size, verbose=True)

    # Free model memory
    del model
    torch.cuda.empty_cache()

    # Global alignment with window-wise optimization
    print("\n[5/5] Running global alignment and computing dynamic masks...")
    print(f"This will process the video in {args.window_size}-frame windows...")

    mode = GlobalAlignerMode.PointCloudOptimizer
    scene = global_aligner(
        output,
        device=args.device,
        mode=mode,
        verbose=True,
        shared_focal=True,
        temporal_smoothing_weight=0.01,
        translation_weight=1.0,
        flow_loss_weight=args.flow_loss_weight,
        flow_loss_start_epoch=args.flow_loss_start_iter,
        flow_loss_thre=args.flow_loss_threshold,
        use_self_mask=True,  # Compute motion masks from flow
        num_total_iter=args.niter,
        empty_cache=True,
        batchify=False,  # Use window-wise instead
        window_wise=True,
        window_size=args.window_size,
        window_overlap_ratio=args.window_overlap_ratio,
        sam2_mask_refine=not args.disable_sam2,
        motion_mask_thre=args.motion_mask_threshold
    )

    # Run optimization
    lr = 0.01
    scene.compute_window_wise_alignment(init='mst', niter=args.niter, schedule='linear', lr=lr)

    # Save outputs
    print("\nSaving outputs...")

    # Save dynamic masks (main output)
    print("  - Saving dynamic masks...")
    dynamic_masks = scene.save_dynamic_masks(save_folder)

    # Enlarge masks slightly to ensure coverage
    enlarge_seg_masks(save_folder, kernel_size=3)

    # Save camera poses
    print("  - Saving camera poses...")
    scene.save_tum_poses(f'{save_folder}/pred_traj.txt')

    # Save intrinsics
    print("  - Saving intrinsics...")
    scene.save_intrinsics(f'{save_folder}/pred_intrinsics.txt')

    # Optional: Save depth maps (can be large for 500 frames)
    if not args.skip_depth_save:
        print("  - Saving depth maps...")
        scene.save_depth_maps(save_folder)

    # Save RGB frames for reference
    print("  - Saving RGB frames...")
    scene.save_rgb_imgs(save_folder)

    print("\n" + "="*60)
    print("Processing complete!")
    print(f"Dynamic masks saved to: {save_folder}/dynamic_mask_*.png")
    print(f"Total frames processed: {len(dynamic_masks)}")
    print("="*60)

    return scene, save_folder

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()

    # Print memory-saving tips
    if args.num_frames > 300 and not args.disable_sam2:
        print("\n⚠️  TIP: For videos with >300 frames, consider using --disable_sam2 to save ~2GB VRAM")

    if args.num_frames > 400 and args.window_size > 50:
        print("\n⚠️  TIP: For videos with >400 frames, consider reducing --window_size to 30-40")

    # Process video
    try:
        scene, output_folder = process_video_for_masks(args)
        print(f"\n✓ Success! Check {output_folder} for results.")
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ OOM Error! Try these solutions:")
            print("  1. Reduce --window_size (try 30 or 25)")
            print("  2. Add --disable_sam2 flag")
            print("  3. Reduce --batch_size (try 4)")
            print("  4. Reduce --image_size (try 224)")
        raise
