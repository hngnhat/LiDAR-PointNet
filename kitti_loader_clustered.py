#!/usr/bin/env python3
"""
Object-Aware SemanticKITTI Preprocessing
=========================================

IMPROVED METHOD:
Instead of randomly sampling points from blocks, we:
1. First cluster points by semantic class (especially rare classes)
2. Extract complete object instances (cars, people, etc.)
3. Ensure each training sample contains COMPLETE objects
4. Add context points from surrounding area

This helps the model learn:
- Object shapes (not fragmented parts)
- Contextual relationships between objects
- Better features for rare classes

Usage:
    # Pass 1: Compute global stats (same as before)
    python kitti_loader_clustered.py compute-stats \
        --sequences dataset/sequences/00 dataset/sequences/01 \
        --output processed_data

    # Pass 2: Process with object-aware clustering
    python kitti_loader_clustered.py process \
        --sequences dataset/sequences/00 \
        --output processed_data/train \
        --use-global-stats processed_data/global_stats.json \
        --cluster-rare-classes  # NEW: Enable object clustering
"""

import numpy as np
import os
import json
import time
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
from sklearn.cluster import DBSCAN

###############################################
# CONFIGURATION (Same as before)
###############################################

RAW_LABELS = {
    0: "unlabeled", 1: "outlier", 10: "car", 11: "bicycle", 13: "bus",
    15: "motorcycle", 16: "on-rails", 18: "truck", 20: "other-vehicle",
    30: "person", 31: "bicyclist", 32: "motorcyclist", 40: "road",
    44: "parking", 48: "sidewalk", 49: "other-ground", 50: "building",
    51: "fence", 52: "other-structure", 60: "lane-marking", 70: "vegetation",
    71: "trunk", 72: "terrain", 80: "pole", 81: "traffic-sign",
    99: "other-object", 252: "moving-car", 253: "moving-bicyclist",
    254: "moving-person", 255: "moving-motorcyclist", 256: "moving-on-rails",
    257: "moving-bus", 258: "moving-truck", 259: "moving-other-vehicle"
}

LEARNING_MAP_20 = {
    0: 0, 1: 0, 10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5,
    30: 6, 31: 7, 32: 8, 40: 9, 44: 10, 48: 11, 49: 12, 50: 13,
    51: 14, 52: 0, 60: 9, 70: 15, 71: 16, 72: 17, 80: 18, 81: 19,
    99: 0, 252: 1, 253: 7, 254: 6, 255: 8, 256: 5, 257: 5, 258: 4, 259: 5
}

KITTI_CLASSES_20 = [
    'unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
    'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
    'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
    'pole', 'traffic-sign'
]

LEARNING_IGNORE = {0: True}
LEARNING_MAP_INV = {
    0: 0, 1: 10, 2: 11, 3: 15, 4: 18, 5: 20, 6: 30, 7: 31, 8: 32,
    9: 40, 10: 44, 11: 48, 12: 49, 13: 50, 14: 51, 15: 70, 16: 71,
    17: 72, 18: 80, 19: 81
}

TRAIN_SEQUENCES = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
VAL_SEQUENCES = [8]
TEST_SEQUENCES = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

# NEW: Define which classes should be clustered (rare, object-like classes)
CLUSTER_CLASSES = {
    1: {'name': 'car', 'eps': 0.7, 'min_samples': 70},
    2: {'name': 'bicycle', 'eps': 0.5, 'min_samples': 50},
    3: {'name': 'motorcycle', 'eps': 0.5, 'min_samples': 40},
    4: {'name': 'truck', 'eps': 1.0, 'min_samples': 100},
    5: {'name': 'other-vehicle', 'eps': 0.8, 'min_samples': 30},
    6: {'name': 'person', 'eps': 0.2, 'min_samples': 30},
    7: {'name': 'bicyclist', 'eps': 0.3, 'min_samples': 50},
    8: {'name': 'motorcyclist', 'eps': 0.4, 'min_samples': 50},
   10: {'name': 'parking', 'eps': 0.4, 'min_samples': 100},
   16: {'name': 'trunk', 'eps': 0.7, 'min_samples': 70},
   18: {'name': 'pole', 'eps': 0.5, 'min_samples': 50},
   19: {'name': 'traffic-sign', 'eps': 0.5, 'min_samples': 50},

}

###############################################
# CORE FUNCTIONS (Kept from original)
###############################################

def load_velodyne_bin(bin_file):
    """Load Velodyne .bin file → (N, 4) [x, y, z, intensity]"""
    scan = np.fromfile(bin_file, dtype=np.float32)
    return scan.reshape((-1, 4))


def load_label(label_file, num_classes=20):
    """Load and map labels according to official YAML"""
    label = np.fromfile(label_file, dtype=np.uint32)
    label = label.reshape((-1))
    raw = label & 0xFFFF

    learning_map = LEARNING_MAP_20
    lut = np.zeros(300, dtype=np.int32)
    for k, v in learning_map.items():
        lut[k] = v

    raw = np.clip(raw, 0, 299)
    mapped = lut[raw]

    assert mapped.min() >= 0 and mapped.max() < num_classes, \
        f"Invalid labels: min={mapped.min()}, max={mapped.max()}"
    
    return mapped.astype(np.int32)


def normalize_features_global(features, global_mean, global_std):
    """Normalize features using global statistics"""
    features = features.copy()
    features[:, :4] = (features[:, :4] - global_mean) / (global_std + 1e-6)
    return features


###############################################
# NEW: OBJECT-AWARE CLUSTERING
###############################################

class ObjectClusterer:
    """
    Cluster points by semantic class to extract complete object instances
    """
    
    def __init__(self, cluster_config=CLUSTER_CLASSES):
        self.cluster_config = cluster_config
    
    def cluster_class(self, points, labels, class_id):
        """
        Cluster points belonging to a specific class
        
        Args:
            points: (N, 3) xyz coordinates
            labels: (N,) semantic labels
            class_id: Class to cluster
        
        Returns:
            cluster_labels: (N,) cluster ID for each point (-1 = not this class)
        """
        mask = labels == class_id
        if mask.sum() < 10:
            return np.full(len(points), -1, dtype=np.int32)
        
        class_points = points[mask]
        
        # Get clustering params for this class
        config = self.cluster_config.get(class_id, {'eps': 0.5, 'min_samples': 10})
        
        # DBSCAN clustering
        clustering = DBSCAN(
            eps=config['eps'],
            min_samples=config['min_samples'],
            n_jobs=-1
        )
        cluster_ids = clustering.fit_predict(class_points)
        
        # Map back to full point cloud
        result = np.full(len(points), -1, dtype=np.int32)
        result[mask] = cluster_ids
        
        return result
    
    def extract_object_instances(self, points, labels):
        """
        Extract all object instances from point cloud
        
        Returns:
            instances: List of dicts with:
                - 'points': (M, 3) object points
                - 'labels': (M,) object labels
                - 'class_id': semantic class
                - 'cluster_id': cluster within class
                - 'centroid': (3,) object center
                - 'bbox_min': (3,) bounding box min
                - 'bbox_max': (3,) bounding box max
        """
        instances = []
        
        for class_id, config in self.cluster_config.items():
            cluster_labels = self.cluster_class(points[:, :3], labels, class_id)
            
            n_clusters = cluster_labels.max() + 1
            if n_clusters <= 0:
                continue
            
            for cluster_id in range(n_clusters):
                mask = cluster_labels == cluster_id
                if mask.sum() < 10:
                    continue
                
                obj_points = points[mask]
                obj_labels = labels[mask]
                
                centroid = obj_points[:, :3].mean(axis=0)
                bbox_min = obj_points[:, :3].min(axis=0)
                bbox_max = obj_points[:, :3].max(axis=0)
                
                instances.append({
                    'points': obj_points,
                    'labels': obj_labels,
                    'indices': np.where(mask)[0],
                    'class_id': class_id,
                    'cluster_id': cluster_id,
                    'centroid': centroid,
                    'bbox_min': bbox_min,
                    'bbox_max': bbox_max,
                    'num_points': mask.sum()
                })
        
        return instances


###############################################
# NEW: OBJECT-AWARE BLOCK GENERATION
###############################################

def split_into_blocks_with_objects(points, labels, block_size=10.0, num_points=4096,
                                   global_mean=None, global_std=None,
                                   cluster_rare_classes=True):
    """
    IMPROVED: Split point cloud ensuring complete objects in blocks
    
    Returns:
        blocks: List of block dictionaries
        timing_stats: Dictionary with timing information
    """
    timing_stats = {
        'object_blocks_time': 0.0,
        'grid_blocks_time': 0.0,
        'total_time': 0.0
    }
    
    total_start = time.time()
    
    xyz = points[:, :3]
    intensity = points[:, 3]
    
    blocks = []
    used_indices = set()  # Track which points are already in object-centered blocks
    
    # Step 1: Object-centered blocks for rare classes
    object_start = time.time()
    if cluster_rare_classes:
        clusterer = ObjectClusterer()
        instances = clusterer.extract_object_instances(points, labels)
        
        for obj in instances:
            # Create block centered on object
            center = obj['centroid']
            
            # Get points within block_size around object center
            distances = np.linalg.norm(xyz - center, axis=1)
            block_mask = distances < (block_size / 2)
            
            block_indices = np.where(block_mask)[0]
            
            if len(block_indices) < 100:
                continue
            
            # Mark these indices as used
            used_indices.update(block_indices)
            
            pts = xyz[block_indices]
            lbl = labels[block_indices]
            intens = intensity[block_indices]
            
            # Normalized coordinates (relative to object center)
            nx = (pts[:, 0] - center[0]) / block_size + 0.5
            ny = (pts[:, 1] - center[1]) / block_size + 0.5
            
            # Combine features
            features = np.concatenate([
                pts, intens.reshape(-1, 1),
                nx.reshape(-1, 1), ny.reshape(-1, 1)
            ], axis=1)
            
            # Normalize
            if global_mean is not None and global_std is not None:
                features = normalize_features_global(features, global_mean, global_std)
            
            # Sample points (ensure object points are included)
            obj_mask_in_block = np.isin(block_indices, obj['indices'])
            obj_points_in_block = np.where(obj_mask_in_block)[0]
            context_points = np.where(~obj_mask_in_block)[0]
            
            # Reserve at least 30% of points for the object itself
            n_obj = min(len(obj_points_in_block), int(num_points * 0.3))
            n_context = num_points - n_obj
            
            if len(obj_points_in_block) >= n_obj:
                obj_sample = np.random.choice(obj_points_in_block, n_obj, replace=False)
            else:
                obj_sample = np.random.choice(obj_points_in_block, n_obj, replace=True)
            
            if len(context_points) >= n_context:
                context_sample = np.random.choice(context_points, n_context, replace=False)
            else:
                context_sample = np.random.choice(context_points, n_context, replace=True)
            
            sampled = np.concatenate([obj_sample, context_sample])
            np.random.shuffle(sampled)
            
            blocks.append({
                'features': features[sampled].astype(np.float32),
                'labels': lbl[sampled].astype(np.int32),
                'type': 'object',  # Mark as object-centered block
                'class_id': obj['class_id']
            })
    
    timing_stats['object_blocks_time'] = time.time() - object_start
    
    # Step 2: Regular grid blocks for background/context
    grid_start = time.time()
    
    # Only process points not already in object-centered blocks
    unused_mask = np.ones(len(points), dtype=bool)
    if used_indices:
        unused_indices = list(used_indices)
        unused_mask[unused_indices] = False
    
    unused_points = points[unused_mask]
    unused_labels = labels[unused_mask]
    unused_xyz = xyz[unused_mask]
    unused_intensity = intensity[unused_mask]
    
    if len(unused_points) > 0:
        x_min, y_min = unused_xyz[:, 0].min(), unused_xyz[:, 1].min()
        x_max, y_max = unused_xyz[:, 0].max(), unused_xyz[:, 1].max()
        
        x = x_min
        while x < x_max:
            y = y_min
            while y < y_max:
                mask = (unused_xyz[:, 0] >= x) & (unused_xyz[:, 0] < x + block_size) & \
                       (unused_xyz[:, 1] >= y) & (unused_xyz[:, 1] < y + block_size)
                
                pts = unused_xyz[mask]
                lbl = unused_labels[mask]
                intens = unused_intensity[mask]
                
                if len(pts) < 100:
                    y += block_size
                    continue
                
                nx = (pts[:, 0] - x) / block_size
                ny = (pts[:, 1] - y) / block_size
                
                features = np.concatenate([
                    pts, intens.reshape(-1, 1),
                    nx.reshape(-1, 1), ny.reshape(-1, 1)
                ], axis=1)
                
                if global_mean is not None and global_std is not None:
                    features = normalize_features_global(features, global_mean, global_std)
                
                if len(features) >= num_points:
                    idx = np.random.choice(len(features), num_points, replace=False)
                else:
                    idx = np.random.choice(len(features), num_points, replace=True)
                
                blocks.append({
                    'features': features[idx].astype(np.float32),
                    'labels': lbl[idx].astype(np.int32),
                    'type': 'grid'  # Regular grid block
                })
                
                y += block_size
            x += block_size
    
    timing_stats['grid_blocks_time'] = time.time() - grid_start
    timing_stats['total_time'] = time.time() - total_start
    
    return blocks, timing_stats


###############################################
# GLOBAL STATISTICS (Same as before)
###############################################

def compute_global_statistics(sequence_paths, num_samples=50000):
    """Compute global mean/std from entire dataset"""
    print("\n" + "="*70)
    print("COMPUTING GLOBAL STATISTICS (Pass 1)")
    print("="*70)
    
    all_features = []
    
    for seq_path in sequence_paths:
        velodyne_dir = Path(seq_path) / 'velodyne'
        if not velodyne_dir.exists():
            print(f"Warning: {velodyne_dir} not found, skipping...")
            continue
            
        bin_files = sorted(velodyne_dir.glob('*.bin'))
        sample_size = min(len(bin_files), num_samples // len(sequence_paths))
        sampled_files = np.random.choice(bin_files, sample_size, replace=False)
        
        print(f"Sampling {sample_size} scans from {seq_path}...")
        
        for bin_file in tqdm(sampled_files, desc="Loading"):
            points = load_velodyne_bin(bin_file)
            all_features.append(points[:, :4])
    
    all_features = np.concatenate(all_features, axis=0)
    global_mean = all_features.mean(axis=0)
    global_std = all_features.std(axis=0)
    
    print("\n" + "="*70)
    print("GLOBAL STATISTICS COMPUTED")
    print("="*70)
    print(f"Total points sampled: {len(all_features):,}")
    print(f"\nGlobal Mean: {global_mean}")
    print(f"Global Std:  {global_std}")
    print("="*70 + "\n")
    
    return global_mean, global_std


###############################################
# NEW: STATISTICS EXPORT FUNCTIONS
###############################################

def export_processing_statistics(stats_data, output_path):
    """
    Export comprehensive processing statistics to a text file
    
    Args:
        stats_data: Dictionary containing all sequence/scan statistics
        output_path: Path to save the statistics file
    """
    stats_file = Path(output_path) / 'processing_statistics.txt'
    
    with open(stats_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("SEMANTICKITTI PREPROCESSING STATISTICS\n")
        f.write("="*80 + "\n\n")
        
        # Overall summary
        f.write("OVERALL SUMMARY\n")
        f.write("-"*80 + "\n")
        f.write(f"Total sequences processed: {len(stats_data['sequences'])}\n")
        f.write(f"Total scans processed: {stats_data['total_scans']}\n")
        f.write(f"Total blocks generated: {stats_data['total_blocks']}\n")
        f.write(f"  - Object-centered blocks: {stats_data['total_object_blocks']}\n")
        f.write(f"  - Grid blocks: {stats_data['total_grid_blocks']}\n")
        f.write(f"Total processing time: {stats_data['total_time']:.2f} seconds\n")
        f.write(f"Average time per scan: {stats_data['avg_time_per_scan']:.3f} seconds\n")
        f.write(f"Average blocks per scan: {stats_data['avg_blocks_per_scan']:.1f}\n\n")
        
        # Per-sequence statistics
        for seq_name, seq_stats in stats_data['sequences'].items():
            f.write("\n" + "="*80 + "\n")
            f.write(f"SEQUENCE: {seq_name}\n")
            f.write("="*80 + "\n\n")
            
            # Sequence summary
            f.write("Sequence Summary:\n")
            f.write("-"*80 + "\n")
            f.write(f"Total scans: {seq_stats['num_scans']}\n")
            f.write(f"Total blocks: {seq_stats['total_blocks']}\n")
            f.write(f"  - Object blocks: {seq_stats['total_object_blocks']}\n")
            f.write(f"  - Grid blocks: {seq_stats['total_grid_blocks']}\n")
            f.write(f"Total processing time: {seq_stats['total_time']:.2f} seconds\n")
            f.write(f"Average time per scan: {seq_stats['avg_time_per_scan']:.3f} seconds\n")
            f.write(f"Average blocks per scan: {seq_stats['avg_blocks_per_scan']:.1f}\n")
            f.write(f"Average classes per scan: {seq_stats['avg_classes_per_scan']:.1f}\n\n")
            
            # Per-scan details
            f.write("Per-Scan Details:\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Scan':>8} {'Points':>10} {'Blocks':>8} {'ObjBlk':>8} {'GridBlk':>8} "
                   f"{'Classes':>8} {'ObjTime':>10} {'GridTime':>10} {'Total':>10}\n")
            f.write("-"*80 + "\n")
            
            for scan_id, scan_stats in sorted(seq_stats['scans'].items()):
                f.write(f"{scan_id:8d} "
                       f"{scan_stats['num_points']:10,} "
                       f"{scan_stats['num_blocks']:8d} "
                       f"{scan_stats['object_blocks']:8d} "
                       f"{scan_stats['grid_blocks']:8d} "
                       f"{scan_stats['num_classes']:8d} "
                       f"{scan_stats['object_time']:10.3f} "
                       f"{scan_stats['grid_time']:10.3f} "
                       f"{scan_stats['total_time']:10.3f}\n")
            
            f.write("\n")
            
            # Class distribution
            f.write("Class Distribution (across all scans):\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Class ID':>10} {'Class Name':<20} {'Frequency':>15}\n")
            f.write("-"*80 + "\n")
            
            for class_id, count in sorted(seq_stats['class_distribution'].items()):
                class_name = KITTI_CLASSES_20[class_id] if class_id < len(KITTI_CLASSES_20) else 'unknown'
                f.write(f"{class_id:10d} {class_name:<20} {count:15d}\n")
            
            f.write("\n")
    
    print(f"\n✓ Processing statistics exported to: {stats_file}")
    return stats_file


###############################################
# MAIN PROCESSING FUNCTION (WITH STATISTICS)
###############################################

def process_kitti_sequence(sequence_path, output_dir, num_classes=20,
                           block_size=10.0, num_points=4096,
                           global_mean=None, global_std=None,
                           cluster_rare_classes=True, resume=False):
    """
    Process KITTI sequence with object-aware clustering and statistics tracking
    """
    velodyne_dir = Path(sequence_path) / 'velodyne'
    labels_dir = Path(sequence_path) / 'labels'
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not velodyne_dir.exists():
        raise RuntimeError(f"Velodyne directory not found: {velodyne_dir}")

    bin_files = sorted(velodyne_dir.glob('*.bin'))
    
    if len(bin_files) == 0:
        raise RuntimeError(f"No .bin files found in {velodyne_dir}")
    
    # Get sequence name
    seq_name = Path(sequence_path).name
    
    existing_scans = set()
    if resume:
        for npz_file in output_path.glob('scan_*.npz'):
            try:
                scan_num = int(npz_file.stem.split('_')[1])
                existing_scans.add(scan_num)
            except:
                pass
        
        if existing_scans:
            print(f"Resume mode: Found {len(existing_scans)} already processed scans")

    print("\n" + "="*70)
    print("PROCESSING KITTI SEQUENCE (OBJECT-AWARE)")
    print("="*70)
    print(f"Sequence: {seq_name}")
    print(f"Input:  {sequence_path}")
    print(f"Output: {output_path}")
    print(f"Total scans: {len(bin_files)}")
    print(f"Num classes: {num_classes}")
    print(f"Block size: {block_size}m x {block_size}m")
    print(f"Points per block: {num_points}")
    print(f"Object clustering: {cluster_rare_classes}")
    print(f"Global normalization: {global_mean is not None}")
    print("="*70 + "\n")

    # Initialize statistics tracking
    sequence_stats = {
        'num_scans': 0,
        'total_blocks': 0,
        'total_object_blocks': 0,
        'total_grid_blocks': 0,
        'total_time': 0.0,
        'scans': {},
        'class_distribution': defaultdict(int)
    }
    
    skipped = 0

    for i, bin_file in enumerate(tqdm(bin_files, desc="Processing scans")):
        if resume and i in existing_scans:
            skipped += 1
            continue
        
        scan_start_time = time.time()
        
        try:
            points = load_velodyne_bin(bin_file)

            label_file = labels_dir / (bin_file.stem + '.label')
            if label_file.exists():
                labels = load_label(label_file, num_classes=num_classes)
            else:
                print(f"\nWarning: No labels for {bin_file.name}, using unlabeled")
                labels = np.zeros(len(points), dtype=np.int32)

            # Get class statistics for this scan
            unique_classes = np.unique(labels)
            for class_id in unique_classes:
                sequence_stats['class_distribution'][int(class_id)] += int((labels == class_id).sum())
            
            # NEW: Use object-aware block generation with timing
            blocks, timing_stats = split_into_blocks_with_objects(
                points, labels, block_size, num_points,
                global_mean, global_std, cluster_rare_classes
            )

            # Count block types
            object_blocks = 0
            grid_blocks = 0
            
            # Save blocks
            for j, block_data in enumerate(blocks):
                block_type = block_data.pop('type', 'grid')
                class_id = block_data.pop('class_id', None)
                
                if block_type == 'object':
                    out = output_path / f"scan_{i:06d}_obj_{class_id:02d}_{j:03d}.npz"
                    object_blocks += 1
                else:
                    out = output_path / f"scan_{i:06d}_grid_{j:03d}.npz"
                    grid_blocks += 1
                
                np.savez_compressed(out, **block_data)
            
            scan_total_time = time.time() - scan_start_time
            
            # Record scan statistics
            sequence_stats['scans'][i] = {
                'num_points': len(points),
                'num_blocks': len(blocks),
                'object_blocks': object_blocks,
                'grid_blocks': grid_blocks,
                'num_classes': len(unique_classes),
                'object_time': timing_stats['object_blocks_time'],
                'grid_time': timing_stats['grid_blocks_time'],
                'total_time': scan_total_time
            }
            
            sequence_stats['num_scans'] += 1
            sequence_stats['total_blocks'] += len(blocks)
            sequence_stats['total_object_blocks'] += object_blocks
            sequence_stats['total_grid_blocks'] += grid_blocks
            sequence_stats['total_time'] += scan_total_time
        
        except Exception as e:
            print(f"\nError processing {bin_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Calculate averages
    if sequence_stats['num_scans'] > 0:
        sequence_stats['avg_time_per_scan'] = sequence_stats['total_time'] / sequence_stats['num_scans']
        sequence_stats['avg_blocks_per_scan'] = sequence_stats['total_blocks'] / sequence_stats['num_scans']
        sequence_stats['avg_classes_per_scan'] = np.mean([
            s['num_classes'] for s in sequence_stats['scans'].values()
        ])

    print("\n" + "="*70)
    print("PROCESSING COMPLETE")
    print("="*70)
    print(f"Processed: {sequence_stats['num_scans']} scans")
    print(f"Skipped: {skipped} scans")
    print(f"Total blocks: {sequence_stats['total_blocks']}")
    print(f"  - Object-centered: {sequence_stats['total_object_blocks']}")
    print(f"  - Grid blocks: {sequence_stats['total_grid_blocks']}")
    print(f"Total time: {sequence_stats['total_time']:.2f}s")
    print(f"Average time per scan: {sequence_stats['avg_time_per_scan']:.3f}s")
    print(f"Output directory: {output_path}")
    print("="*70 + "\n")
    
    return sequence_stats


###############################################
# METADATA & STATISTICS (Same structure)
###############################################

def save_metadata(output_path, sequence_paths, block_size, 
                 num_points, global_mean, global_std, total_blocks,
                 cluster_rare_classes=True):
    """Save metadata with clustering info"""
    
    metadata = {
        'source_sequences': [str(p) for p in sequence_paths],
        'num_blocks': total_blocks,
        'num_classes': 20,
        'num_valid_classes': 19,
        'ignore_class': 0,
        'class_mode': 'merge_moving',
        'block_size': block_size,
        'points_per_block': num_points,
        'object_clustering': cluster_rare_classes,
        'cluster_classes': list(CLUSTER_CLASSES.keys()),
        'features': ['x', 'y', 'z', 'intensity', 'norm_x', 'norm_y'],
        'num_features': 6,
        'label_range': [0, 19],
        'valid_label_range': [1, 19],
        'class_names': KITTI_CLASSES_20,
        'learning_ignore': LEARNING_IGNORE,
        'learning_map_inv': LEARNING_MAP_INV,
        'ignore_index': 0,
        'train_sequences': TRAIN_SEQUENCES,
        'val_sequences': VAL_SEQUENCES,
        'test_sequences': TEST_SEQUENCES,
        'global_mean': global_mean.tolist() if global_mean is not None else None,
        'global_std': global_std.tolist() if global_std is not None else None,
    }
    
    meta_file = output_path / 'preprocessing_metadata.json'
    with open(meta_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to: {meta_file}")


###############################################
# CLI (Same interface)
###############################################

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Object-Aware SemanticKITTI Preprocessing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Pass 1: Compute global statistics (same as before)
  python %(prog)s compute-stats \
    --sequences dataset/sequences/00 dataset/sequences/01 \
    --output processed_data
  
  # Pass 2: Process with object-aware clustering (NEW!)
  python %(prog)s process \
    --sequences dataset/sequences/00 \
    --output processed_data/train \
    --use-global-stats processed_data/global_stats.json \
    --cluster-rare-classes  # Enable object clustering
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Compute-stats command
    stats_parser = subparsers.add_parser('compute-stats', 
                                         help='Compute global statistics')
    stats_parser.add_argument('--sequences', nargs='+', required=True)
    stats_parser.add_argument('--output', required=True)
    stats_parser.add_argument('--num-samples', type=int, default=50000)
    
    # Process command
    process_parser = subparsers.add_parser('process', 
                                          help='Process sequences')
    process_parser.add_argument('--sequences', nargs='+', required=True)
    process_parser.add_argument('--output', required=True)
    process_parser.add_argument('--num-classes', type=int, default=20)
    process_parser.add_argument('--block-size', type=float, default=10.0)
    process_parser.add_argument('--num-points', type=int, default=4096)
    process_parser.add_argument('--use-global-stats', type=str)
    process_parser.add_argument('--cluster-rare-classes', action='store_true',
                               help='Enable object-aware clustering (RECOMMENDED)')
    process_parser.add_argument('--resume', action='store_true')
    
    args = parser.parse_args()
    
    if args.command == 'compute-stats':
        global_mean, global_std = compute_global_statistics(
            args.sequences, 
            num_samples=args.num_samples
        )
        
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        
        stats_file = output_path / 'global_stats.json'
        with open(stats_file, 'w') as f:
            json.dump({
                'global_mean': global_mean.tolist(),
                'global_std': global_std.tolist()
            }, f, indent=2)
        
        print(f"\nGlobal statistics saved to: {stats_file}")
    
    elif args.command == 'process':
        global_mean, global_std = None, None
        if args.use_global_stats:
            with open(args.use_global_stats, 'r') as f:
                stats = json.load(f)
                global_mean = np.array(stats['global_mean'])
                global_std = np.array(stats['global_std'])
            print(f"Loaded global statistics from: {args.use_global_stats}")
        
        # Collect statistics for all sequences
        all_sequences_stats = {
            'sequences': {},
            'total_scans': 0,
            'total_blocks': 0,
            'total_object_blocks': 0,
            'total_grid_blocks': 0,
            'total_time': 0.0
        }
        
        for seq_path in args.sequences:
            print(f"\n{'='*70}")
            print(f"Processing sequence: {seq_path}")
            print(f"{'='*70}")
            
            seq_stats = process_kitti_sequence(
                seq_path,
                args.output,
                num_classes=args.num_classes,
                block_size=args.block_size,
                num_points=args.num_points,
                global_mean=global_mean,
                global_std=global_std,
                cluster_rare_classes=args.cluster_rare_classes,
                resume=args.resume
            )
            
            # Store sequence statistics
            seq_name = Path(seq_path).name
            all_sequences_stats['sequences'][seq_name] = seq_stats
            all_sequences_stats['total_scans'] += seq_stats['num_scans']
            all_sequences_stats['total_blocks'] += seq_stats['total_blocks']
            all_sequences_stats['total_object_blocks'] += seq_stats['total_object_blocks']
            all_sequences_stats['total_grid_blocks'] += seq_stats['total_grid_blocks']
            all_sequences_stats['total_time'] += seq_stats['total_time']
        
        # Calculate overall averages
        if all_sequences_stats['total_scans'] > 0:
            all_sequences_stats['avg_time_per_scan'] = (
                all_sequences_stats['total_time'] / all_sequences_stats['total_scans']
            )
            all_sequences_stats['avg_blocks_per_scan'] = (
                all_sequences_stats['total_blocks'] / all_sequences_stats['total_scans']
            )
        
        # Save metadata
        save_metadata(
            Path(args.output),
            args.sequences,
            args.block_size,
            args.num_points,
            global_mean,
            global_std,
            all_sequences_stats['total_blocks'],
            cluster_rare_classes=args.cluster_rare_classes
        )
        
        # Export comprehensive statistics
        export_processing_statistics(all_sequences_stats, args.output)
    
    else:
        parser.print_help()