#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SemanticKITTI Inference Pipeline (DENSITY-AWARE)
=================================================

Predict semantic labels using density-based clustering to match training preprocessing.

IMPROVEMENT: Uses DBSCAN to detect high-density regions (likely objects) and creates
blocks centered on these regions, helping the model see complete objects rather than
fragmented parts.

Usage:
    python inference.py \
        --model checkpoints/best_miou.pth \
        --input dataset/sequences/11/velodyne \
        --global-stats processed_data/global_stats.json \
        --output Results/sequences/11/predictions \
        --density-aware  # NEW: Enable density-based block generation
"""

import numpy as np
import torch
import argparse
from pathlib import Path
import json
import time
from collections import defaultdict
from sklearn.cluster import DBSCAN


def load_velodyne_bin(bin_file):
    """Load raw KITTI .bin file → (N, 4) [x, y, z, intensity]"""
    scan = np.fromfile(bin_file, dtype=np.float32)
    return scan.reshape((-1, 4))


def normalize_features_global(features, global_mean, global_std):
    """Apply global normalization (MUST match training preprocessing!)"""
    features = features.copy()
    features[:, :4] = (features[:, :4] - global_mean) / (global_std + 1e-6)
    return features


def detect_density_centers(points, eps=0.5, min_samples=50, max_centers=200):
    """
    Detect high-density regions using DBSCAN clustering.
    These likely correspond to objects or important scene structures.
    
    Args:
        points: (N, 4) [x, y, z, intensity]
        eps: DBSCAN radius parameter
        min_samples: Minimum points to form a cluster
        max_centers: Maximum number of centers to return
    
    Returns:
        centers: (M, 3) xyz coordinates of density centers
    """
    xyz = points[:, :3]
    
    # Use DBSCAN to find dense regions
    clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = clustering.fit_predict(xyz)
    
    # Get centroid of each cluster
    centers = []
    unique_labels = set(labels)
    unique_labels.discard(-1)  # Remove noise label
    
    for label in unique_labels:
        mask = labels == label
        if mask.sum() >= min_samples:
            centroid = xyz[mask].mean(axis=0)
            centers.append(centroid)
    
    centers = np.array(centers) if centers else np.empty((0, 3))
    
    # Limit number of centers if too many
    if len(centers) > max_centers:
        # Keep centers with most points
        center_sizes = []
        for label in unique_labels:
            mask = labels == label
            center_sizes.append(mask.sum())
        
        # Sort by size and keep top max_centers
        top_indices = np.argsort(center_sizes)[-max_centers:]
        centers = centers[top_indices]
    
    return centers


def preprocess_scan_density_aware(points, block_size=10.0, num_points=4096,
                                  global_mean=None, global_std=None,
                                  use_density_blocks=True,
                                  dbscan_eps=1.0, dbscan_min_samples=100):
    """
    Split raw point cloud into blocks using density-aware strategy.
    
    Strategy:
    1. Detect high-density regions (likely objects) using DBSCAN
    2. Create blocks centered on these density centers
    3. Fill remaining space with grid blocks
    4. Each point can appear in multiple blocks (overlap strategy)
    
    Returns:
        blocks: List of dicts with 'features', 'point_indices', 'block_id'
        point_to_blocks: List mapping each point to its blocks
    """
    xyz = points[:, :3]
    intensity = points[:, 3]
    
    blocks = []
    point_to_blocks = [[] for _ in range(len(points))]
    block_id = 0
    used_centers = set()  # Track which areas are covered by density blocks
    
    # Step 1: Density-based blocks (centered on high-density regions)
    if use_density_blocks:
        density_centers = detect_density_centers(
            points, 
            eps=dbscan_eps, 
            min_samples=dbscan_min_samples
        )
        
        print(f"  Found {len(density_centers)} density centers")
        
        for center in density_centers:
            # Get points within block_size/2 radius
            distances = np.linalg.norm(xyz - center, axis=1)
            mask = distances < (block_size / 2)
            indices = np.where(mask)[0]
            
            if len(indices) < 100:
                continue
            
            pts = xyz[mask]
            intens = intensity[mask]
            
            # Normalized coordinates (relative to density center)
            nx = (pts[:, 0] - center[0]) / block_size + 0.5
            ny = (pts[:, 1] - center[1]) / block_size + 0.5
            
            # Combine features
            features = np.concatenate([
                pts, 
                intens.reshape(-1, 1),
                nx.reshape(-1, 1), 
                ny.reshape(-1, 1)
            ], axis=1)
            
            # Apply global normalization
            if global_mean is not None and global_std is not None:
                features = normalize_features_global(features, global_mean, global_std)
            
            # Sample to fixed size
            if len(features) >= num_points:
                sample_idx = np.random.choice(len(features), num_points, replace=False)
            else:
                sample_idx = np.random.choice(len(features), num_points, replace=True)
            
            sampled_features = features[sample_idx]
            sampled_indices = indices[sample_idx]
            
            blocks.append({
                'features': sampled_features.astype(np.float32),
                'point_indices': sampled_indices,
                'block_id': block_id,
                'block_type': 'density',
                'center': center
            })
            
            # Track which points are in this block
            for idx in sampled_indices:
                point_to_blocks[idx].append(block_id)
            
            # Mark this region as covered
            used_centers.add(tuple(np.round(center, 1)))
            
            block_id += 1
    
    # Step 2: Grid-based blocks for coverage (fill remaining space)
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()
    
    x = x_min
    while x < x_max:
        y = y_min
        while y < y_max:
            # Check if this grid location is already covered by density blocks
            grid_center = (round(x + block_size/2, 1), round(y + block_size/2, 1))
            
            # Skip if too close to existing density block
            skip = False
            if use_density_blocks:
                for used_center in used_centers:
                    dist = np.sqrt((grid_center[0] - used_center[0])**2 + 
                                 (grid_center[1] - used_center[1])**2)
                    if dist < block_size * 0.7:  # 70% overlap threshold
                        skip = True
                        break
            
            if not skip:
                # Find points in this block
                mask = (xyz[:, 0] >= x) & (xyz[:, 0] < x + block_size) & \
                       (xyz[:, 1] >= y) & (xyz[:, 1] < y + block_size)
                
                indices = np.where(mask)[0]
                
                if len(indices) < 100:  # Skip nearly empty blocks
                    y += block_size
                    continue
                
                pts = xyz[mask]
                intens = intensity[mask]
                
                # Normalized block coordinates
                nx = (pts[:, 0] - x) / block_size
                ny = (pts[:, 1] - y) / block_size
                
                # Combine features
                features = np.concatenate([
                    pts, 
                    intens.reshape(-1, 1),
                    nx.reshape(-1, 1), 
                    ny.reshape(-1, 1)
                ], axis=1)
                
                # Apply global normalization
                if global_mean is not None and global_std is not None:
                    features = normalize_features_global(features, global_mean, global_std)
                
                # Sample to fixed size
                if len(features) >= num_points:
                    sample_idx = np.random.choice(len(features), num_points, replace=False)
                else:
                    sample_idx = np.random.choice(len(features), num_points, replace=True)
                
                sampled_features = features[sample_idx]
                sampled_indices = indices[sample_idx]
                
                blocks.append({
                    'features': sampled_features.astype(np.float32),
                    'point_indices': sampled_indices,
                    'block_id': block_id,
                    'block_type': 'grid',
                    'block_coords': (x, y)
                })
                
                # Track which points are in this block
                for idx in sampled_indices:
                    point_to_blocks[idx].append(block_id)
                
                block_id += 1
            
            y += block_size
        x += block_size
    
    return blocks, point_to_blocks


def preprocess_scan_into_blocks(points, block_size=10.0, num_points=4096,
                                global_mean=None, global_std=None):
    """
    Original grid-based block splitting (for compatibility).
    Split raw point cloud into blocks, exactly as done during training.
    
    Returns:
        blocks: List of dicts with 'features', 'point_indices', 'block_id'
        point_to_block: Array mapping each point to its block(s)
    """
    xyz = points[:, :3]
    intensity = points[:, 3]
    
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()
    
    blocks = []
    point_to_blocks = [[] for _ in range(len(points))]
    block_id = 0
    
    x = x_min
    while x < x_max:
        y = y_min
        while y < y_max:
            # Find points in this block
            mask = (xyz[:, 0] >= x) & (xyz[:, 0] < x + block_size) & \
                   (xyz[:, 1] >= y) & (xyz[:, 1] < y + block_size)
            
            indices = np.where(mask)[0]
            
            if len(indices) < 100:  # Skip nearly empty blocks
                y += block_size
                continue
            
            pts = xyz[mask]
            intens = intensity[mask]
            
            # Normalized block coordinates (relative position within block)
            nx = (pts[:, 0] - x) / block_size
            ny = (pts[:, 1] - y) / block_size
            
            # Combine features: [x, y, z, intensity, norm_x, norm_y]
            features = np.concatenate([
                pts, 
                intens.reshape(-1, 1),
                nx.reshape(-1, 1), 
                ny.reshape(-1, 1)
            ], axis=1)
            
            # Apply global normalization (critical!)
            if global_mean is not None and global_std is not None:
                features = normalize_features_global(features, global_mean, global_std)
            
            # Sample to fixed size
            if len(features) >= num_points:
                sample_idx = np.random.choice(len(features), num_points, replace=False)
            else:
                sample_idx = np.random.choice(len(features), num_points, replace=True)
            
            sampled_features = features[sample_idx]
            sampled_indices = indices[sample_idx]
            
            blocks.append({
                'features': sampled_features.astype(np.float32),
                'point_indices': sampled_indices,
                'block_id': block_id,
                'block_coords': (x, y)
            })
            
            # Track which points are in this block
            for idx in sampled_indices:
                point_to_blocks[idx].append(block_id)
            
            block_id += 1
            y += block_size
        x += block_size
    
    return blocks, point_to_blocks


def predict_blocks(model, blocks, device, batch_size=32):
    """
    Run inference on all blocks in batches.
    
    Returns:
        block_predictions: List of (block_id, predictions, point_indices)
    """
    model.eval()
    
    block_predictions = []
    
    with torch.no_grad():
        for i in range(0, len(blocks), batch_size):
            batch_blocks = blocks[i:i+batch_size]
            
            # Stack features into batch
            features_batch = torch.stack([
                torch.from_numpy(b['features']).transpose(0, 1)  # (6, 4096)
                for b in batch_blocks
            ]).to(device)  # (B, 6, 4096)
            
            # Predict
            outputs, _, _ = model(features_batch)
            predictions = outputs.argmax(dim=-1)  # (B, 4096)
            
            # Store results
            for j, block in enumerate(batch_blocks):
                block_predictions.append({
                    'block_id': block['block_id'],
                    'predictions': predictions[j].cpu().numpy(),
                    'point_indices': block['point_indices']
                })
    
    return block_predictions


def reconstruct_full_predictions(block_predictions, num_points):
    """
    Reconstruct full point cloud predictions from overlapping blocks.
    
    Strategy: If a point appears in multiple blocks, use majority vote.
    """
    # Initialize: store all predictions for each point
    point_predictions = [[] for _ in range(num_points)]
    
    for block_pred in block_predictions:
        indices = block_pred['point_indices']
        preds = block_pred['predictions']
        
        for idx, pred in zip(indices, preds):
            point_predictions[idx].append(pred)
    
    # Majority vote for each point
    final_predictions = np.zeros(num_points, dtype=np.int32)
    
    for i, pred_list in enumerate(point_predictions):
        if len(pred_list) == 0:
            # Point wasn't in any block (shouldn't happen, but handle it)
            final_predictions[i] = 0  # unlabeled
        else:
            # Majority vote
            final_predictions[i] = np.bincount(pred_list).argmax()
    
    return final_predictions


def save_predictions(predictions, output_path, config_path='config/semantic-kitti.yaml'):
    """
    Save predictions in KITTI format.
    
    CRITICAL: Converts learning labels (0-19) back to raw labels using
    the official learning_map_inv from the config file.
    
    KITTI format: uint32 with semantic label in lower 16 bits
    """
    import yaml
    
    # Load the official inverse mapping from config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    learning_map_inv = config['learning_map_inv']
    
    # Create lookup table for inverse mapping
    # learning_map_inv maps: learning_class (0-19) -> original_label
    inv_lut = np.zeros(20, dtype=np.uint32)
    for learning_class, original_label in learning_map_inv.items():
        inv_lut[int(learning_class)] = int(original_label)
    
    print(f"\n  Inverse mapping (learning -> original):")
    for i in range(20):
        print(f"    Class {i:2d} -> Label {inv_lut[i]:3d}")
    
    # Convert learning labels (0-19) -> original labels
    raw_predictions = inv_lut[predictions]
    
    # KITTI format: semantic in lower 16 bits, instance ID in upper 16 bits
    # We don't predict instances, so upper 16 bits = 0
    raw_predictions = raw_predictions.astype(np.uint32)
    raw_predictions.tofile(output_path)
    
    # Print statistics about what was saved
    unique_raw = np.unique(raw_predictions)
    print(f"\n  Saved predictions with {len(unique_raw)} unique original labels:")
    print(f"    Original labels: {sorted(unique_raw)}")


def visualize_predictions(points, predictions, save_path=None):
    """Quick visualization of predictions"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Top view
        scatter = ax1.scatter(points[:, 0], points[:, 1], 
                             c=predictions, cmap='tab20', s=0.5, vmin=0, vmax=19)
        ax1.set_title('Predictions (Top View)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.axis('equal')
        
        # Side view
        ax2.scatter(points[:, 0], points[:, 2], 
                   c=predictions, cmap='tab20', s=0.5, vmin=0, vmax=19)
        ax2.set_title('Predictions (Side View)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Z (m)')
        ax2.axis('equal')
        
        plt.colorbar(scatter, ax=[ax1, ax2], label='Class ID')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
    except ImportError:
        print("Matplotlib not available for visualization")


def display_speed_statistics(timing_data):
    """Display comprehensive speed statistics"""
    if not timing_data['total_times']:
        return
    
    print("\n" + "="*70)
    print("INFERENCE SPEED STATISTICS")
    print("="*70)
    
    # Calculate means
    mean_total = np.mean(timing_data['total_times'])
    mean_load = np.mean(timing_data['load_times'])
    mean_preprocess = np.mean(timing_data['preprocess_times'])
    mean_inference = np.mean(timing_data['inference_times'])
    mean_reconstruct = np.mean(timing_data['reconstruct_times'])
    mean_points = np.mean(timing_data['num_points'])
    mean_blocks = np.mean(timing_data['num_blocks'])
    
    # Per-scan statistics
    print(f"\nPer-Scan Performance:")
    print(f"  Mean total time:        {mean_total:.3f} s")
    print(f"  Mean loading time:      {mean_load:.3f} s ({mean_load/mean_total*100:.1f}%)")
    print(f"  Mean preprocessing:     {mean_preprocess:.3f} s ({mean_preprocess/mean_total*100:.1f}%)")
    print(f"  Mean inference:         {mean_inference:.3f} s ({mean_inference/mean_total*100:.1f}%)")
    print(f"  Mean reconstruction:    {mean_reconstruct:.3f} s ({mean_reconstruct/mean_total*100:.1f}%)")
    
    # Throughput statistics
    print(f"\nThroughput:")
    print(f"  Scans per second:       {1/mean_total:.2f}")
    print(f"  Points per second:      {mean_points/mean_total:,.0f}")
    print(f"  Blocks per second:      {mean_blocks/mean_total:.1f}")
    
    # Point cloud statistics
    print(f"\nPoint Cloud Statistics:")
    print(f"  Mean points per scan:   {mean_points:,.0f}")
    print(f"  Mean blocks per scan:   {mean_blocks:.1f}")
    print(f"  Time per 1K points:     {mean_total/(mean_points/1000):.3f} s")
    print(f"  Time per block:         {mean_total/mean_blocks:.3f} s")
    
    # Range statistics
    if len(timing_data['total_times']) > 1:
        print(f"\nRange (min/max):")
        print(f"  Total time:             {min(timing_data['total_times']):.3f} - {max(timing_data['total_times']):.3f} s")
        print(f"  Points per scan:        {min(timing_data['num_points']):,} - {max(timing_data['num_points']):,}")
        print(f"  Blocks per scan:        {min(timing_data['num_blocks'])} - {max(timing_data['num_blocks'])}")
    
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description='Run inference on raw KITTI .bin files'
    )
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                       help='Input .bin file or directory of .bin files')
    parser.add_argument('--global-stats', type=str, required=True,
                       help='Path to global_stats.json from preprocessing')
    parser.add_argument('--output', type=str, required=True,
                       help='Output path for predictions (.label or directory)')
    parser.add_argument('--block-size', type=float, default=10.0,
                       help='Block size (must match training!)')
    parser.add_argument('--num-points', type=int, default=4096,
                       help='Points per block (must match training!)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for inference')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization')
    parser.add_argument('--format', type=str, default='kitti',
                       choices=['kitti', 'numpy'],
                       help='Output format')
    parser.add_argument('--config', type=str, default='config/semantic-kitti.yaml',
                        help='Path to semantic-kitti.yaml config file')
    parser.add_argument('--density-aware', action='store_true',
                       help='Use density-aware block generation (RECOMMENDED for better mIoU)')
    parser.add_argument('--dbscan-eps', type=float, default=1.0,
                       help='DBSCAN epsilon for density detection')
    parser.add_argument('--dbscan-min-samples', type=int, default=100,
                       help='DBSCAN min_samples for density detection')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    print("="*70)
    print("SEMANTICKITTI INFERENCE PIPELINE")
    if args.density_aware:
        print("MODE: DENSITY-AWARE (Improved mIoU)")
    else:
        print("MODE: GRID-BASED (Standard)")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Input: {args.input}")
    print(f"Global stats: {args.global_stats}")
    print(f"Output: {args.output}")
    print(f"Device: {device}")
    print(f"Block size: {args.block_size}m")
    print(f"Points per block: {args.num_points}")
    if args.density_aware:
        print(f"DBSCAN eps: {args.dbscan_eps}")
        print(f"DBSCAN min_samples: {args.dbscan_min_samples}")
    print("="*70 + "\n")
    
    # Load global statistics
    print("Loading global normalization statistics...")
    with open(args.global_stats, 'r') as f:
        stats = json.load(f)
        global_mean = np.array(stats['global_mean'])
        global_std = np.array(stats['global_std'])
    print(f"  Mean: {global_mean}")
    print(f"  Std:  {global_std}\n")
    
    # Load model
    print("Loading model...")
    from pointnet_train import PointNetSegmentation
    
    checkpoint = torch.load(args.model, map_location=device)
    model = PointNetSegmentation(num_classes=20, input_channels=6)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"  Loaded from epoch {checkpoint['epoch']}")
    print(f"  Best val mIoU: {checkpoint.get('best_val_miou', 0)*100:.2f}%\n")
    
    # Determine if input is file or directory
    if input_path.is_file():
        bin_files = [input_path]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_files = [output_path]
    else:
        bin_files = sorted(input_path.glob('*.bin'))
        output_path.mkdir(parents=True, exist_ok=True)
        output_files = [
            output_path / (f.stem + ('.label' if args.format == 'kitti' else '.npy'))
            for f in bin_files
        ]
    
    print(f"Processing {len(bin_files)} file(s)...\n")
    
    # Initialize timing data collection
    timing_data = defaultdict(list)
    
    # Process each file
    for bin_file, out_file in zip(bin_files, output_files):
        print(f"Processing: {bin_file.name}")
        
        scan_start_time = time.time()
        
        # Load raw point cloud
        load_start = time.time()
        points = load_velodyne_bin(bin_file)
        load_time = time.time() - load_start
        print(f"  Loaded {len(points):,} points ({load_time:.3f}s)")
        
        # Preprocess into blocks
        print(f"  Splitting into blocks...")
        preprocess_start = time.time()
        
        if args.density_aware:
            blocks, point_to_blocks = preprocess_scan_density_aware(
                points,
                block_size=args.block_size,
                num_points=args.num_points,
                global_mean=global_mean,
                global_std=global_std,
                use_density_blocks=True,
                dbscan_eps=args.dbscan_eps,
                dbscan_min_samples=args.dbscan_min_samples
            )
            # Count block types
            density_blocks = sum(1 for b in blocks if b.get('block_type') == 'density')
            grid_blocks = len(blocks) - density_blocks
            print(f"  Created {len(blocks)} blocks ({density_blocks} density + {grid_blocks} grid)")
        else:
            blocks, point_to_blocks = preprocess_scan_into_blocks(
                points,
                block_size=args.block_size,
                num_points=args.num_points,
                global_mean=global_mean,
                global_std=global_std
            )
            print(f"  Created {len(blocks)} blocks")
        
        preprocess_time = time.time() - preprocess_start
        print(f"  Preprocessing time: {preprocess_time:.3f}s")
        
        # Predict
        print(f"  Running inference...")
        inference_start = time.time()
        block_predictions = predict_blocks(model, blocks, device, args.batch_size)
        inference_time = time.time() - inference_start
        print(f"  Inference complete ({inference_time:.3f}s)")
        
        # Reconstruct full predictions
        print(f"  Reconstructing full point cloud...")
        reconstruct_start = time.time()
        predictions = reconstruct_full_predictions(block_predictions, len(points))
        reconstruct_time = time.time() - reconstruct_start
        
        total_time = time.time() - scan_start_time
        
        # Store timing data
        timing_data['total_times'].append(total_time)
        timing_data['load_times'].append(load_time)
        timing_data['preprocess_times'].append(preprocess_time)
        timing_data['inference_times'].append(inference_time)
        timing_data['reconstruct_times'].append(reconstruct_time)
        timing_data['num_points'].append(len(points))
        timing_data['num_blocks'].append(len(blocks))
        
        # Display scan timing
        print(f"  Total scan time: {total_time:.3f}s ({len(points)/total_time:,.0f} points/s)")
        
        # Statistics
        unique, counts = np.unique(predictions, return_counts=True)
        print(f"  Predicted classes: {len(unique)}")
        print(f"  Most common: class {unique[counts.argmax()]} "
              f"({counts.max()/len(points)*100:.1f}% of points)")

        # Save predictions
        save_predictions(predictions, out_file, config_path=args.config)
        
        # Visualize
        if args.visualize:
            viz_path = out_file.parent / (out_file.stem + '_viz.png')
            visualize_predictions(points, predictions, viz_path)
        
        print()
    
    # Display speed statistics
    display_speed_statistics(timing_data)
    
    print("\n" + "="*70)
    print("INFERENCE COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()