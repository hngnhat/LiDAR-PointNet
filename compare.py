#!/usr/bin/env python3
"""
Compare Old vs New Preprocessing Methods
=========================================

This script visualizes the difference between:
1. OLD: Random sampling from 10x10 blocks (fragments objects)
2. NEW: Object-aware clustering (preserves complete objects)

Usage:
    python compare_preprocessing_methods.py \
        --sequence dataset/sequences/00 --scan 0 \
        --output comparison_viz
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from sklearn.cluster import DBSCAN

# Import from the new clustered loader
import sys
sys.path.append('.')
from kitti_loader_clustered import (
    load_velodyne_bin, load_label, ObjectClusterer,
    CLUSTER_CLASSES, KITTI_CLASSES_20
)

def visualize_old_method(points, labels, block_size=10.0):
    """Simulate old method: grid-based random sampling"""
    xyz = points[:, :3]
    
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Full point cloud
    ax = axes[0]
    scatter = ax.scatter(xyz[:, 0], xyz[:, 1], c=labels, 
                        cmap='tab20', s=0.5, alpha=0.6)
    
    # Draw grid
    x = x_min
    while x < x_max:
        ax.axvline(x, color='red', linestyle='--', linewidth=0.5, alpha=0.3)
        x += block_size
    
    y = y_min
    while y < y_max:
        ax.axhline(y, color='red', linestyle='--', linewidth=0.5, alpha=0.3)
        y += block_size
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('OLD METHOD: Grid-based sampling\n(Objects get fragmented across blocks)')
    ax.set_aspect('equal')
    plt.colorbar(scatter, ax=ax, label='Class ID')
    
    # Plot 2: Example of fragmented car
    ax = axes[1]
    
    # Find a car
    car_mask = labels == 1  # Class 1 = car
    if car_mask.sum() > 0:
        car_points = xyz[car_mask]
        car_center = car_points.mean(axis=0)
        
        # Draw the car
        ax.scatter(car_points[:, 0], car_points[:, 1], 
                  c='orange', s=5, label='Car points', alpha=0.8)
        
        # Find which grid blocks contain this car
        block_x = int((car_center[0] - x_min) / block_size) * block_size + x_min
        block_y = int((car_center[1] - y_min) / block_size) * block_size + y_min
        
        # Draw 3x3 grid around the car
        for i in range(-1, 2):
            for j in range(-1, 2):
                bx = block_x + i * block_size
                by = block_y + j * block_size
                
                # Count car points in this block
                block_mask = (car_points[:, 0] >= bx) & (car_points[:, 0] < bx + block_size) & \
                           (car_points[:, 1] >= by) & (car_points[:, 1] < by + block_size)
                n_points = block_mask.sum()
                
                # Draw block
                rect = plt.Rectangle((bx, by), block_size, block_size,
                                    fill=False, edgecolor='red', linewidth=1.5)
                ax.add_patch(rect)
                
                # Annotate
                if n_points > 0:
                    ax.text(bx + block_size/2, by + block_size/2, 
                          f'{n_points}pts',
                          ha='center', va='center',
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                          fontsize=8)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('❌ Problem: Car fragmented across multiple blocks\n(Model learns parts, not whole car)')
        ax.set_aspect('equal')
        ax.legend()
        
        # Zoom to car region
        margin = block_size * 2
        ax.set_xlim(car_center[0] - margin, car_center[0] + margin)
        ax.set_ylim(car_center[1] - margin, car_center[1] + margin)
    
    plt.tight_layout()
    return fig


def visualize_new_method(points, labels):
    """Visualize new method: object-aware clustering"""
    xyz = points[:, :3]
    
    # Cluster objects
    clusterer = ObjectClusterer()
    instances = clusterer.extract_object_instances(points, labels)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: All instances with bounding boxes
    ax = axes[0]
    scatter = ax.scatter(xyz[:, 0], xyz[:, 1], c=labels, 
                        cmap='tab20', s=0.5, alpha=0.3)
    
    # Draw bounding boxes for each instance
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, obj in enumerate(instances[:20]):  # Show first 20
        bbox_min = obj['bbox_min']
        bbox_max = obj['bbox_max']
        
        width = bbox_max[0] - bbox_min[0]
        height = bbox_max[1] - bbox_min[1]
        
        rect = plt.Rectangle((bbox_min[0], bbox_min[1]), width, height,
                            fill=False, edgecolor=colors[i % 10], 
                            linewidth=2, linestyle='-')
        ax.add_patch(rect)
        
        # Draw centroid
        ax.plot(obj['centroid'][0], obj['centroid'][1], 
               'r*', markersize=10)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'NEW METHOD: Object-aware clustering\n(Found {len(instances)} complete object instances)')
    ax.set_aspect('equal')
    plt.colorbar(scatter, ax=ax, label='Class ID')
    
    # Plot 2: Focus on one instance
    ax = axes[1]
    
    if len(instances) > 0:
        # Pick first car instance
        car_instances = [obj for obj in instances if obj['class_id'] == 1]
        
        if car_instances:
            obj = car_instances[0]
            obj_points = obj['points'][:, :3]
            centroid = obj['centroid']
            
            # Draw the complete object
            ax.scatter(obj_points[:, 0], obj_points[:, 1],
                      c='orange', s=20, label=f'Complete car ({obj["num_points"]} pts)',
                      alpha=0.8, edgecolors='black', linewidth=0.5)
            
            # Draw centroid
            ax.plot(centroid[0], centroid[1], 'r*', 
                   markersize=20, label='Object center')
            
            # Draw block boundary (centered on object)
            block_size = 10.0
            rect = plt.Rectangle(
                (centroid[0] - block_size/2, centroid[1] - block_size/2),
                block_size, block_size,
                fill=False, edgecolor='green', linewidth=3,
                linestyle='--', label='Training block (centered on object)'
            )
            ax.add_patch(rect)
            
            # Add context points visualization
            margin = block_size / 2
            context_mask = (xyz[:, 0] >= centroid[0] - margin) & \
                          (xyz[:, 0] <= centroid[0] + margin) & \
                          (xyz[:, 1] >= centroid[1] - margin) & \
                          (xyz[:, 1] <= centroid[1] + margin)
            
            context_points = xyz[context_mask]
            context_labels = labels[context_mask]
            
            # Show context points (not the car)
            context_not_car = context_labels != 1
            ax.scatter(context_points[context_not_car, 0],
                      context_points[context_not_car, 1],
                      c=context_labels[context_not_car],
                      cmap='tab20', s=5, alpha=0.3,
                      label=f'Context ({context_not_car.sum()} pts)')
            
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_title('✅ Solution: Complete car + context in one block\n(Model learns whole object shape)')
            ax.set_aspect('equal')
            ax.legend(loc='upper right')
            
            # Zoom to object region
            margin = block_size
            ax.set_xlim(centroid[0] - margin, centroid[0] + margin)
            ax.set_ylim(centroid[1] - margin, centroid[1] + margin)
    
    plt.tight_layout()
    return fig


def print_statistics(points, labels):
    """Print statistics comparing both methods"""
    xyz = points[:, :3]
    
    print("\n" + "="*70)
    print("PREPROCESSING METHOD COMPARISON")
    print("="*70)
    
    # Find objects
    clusterer = ObjectClusterer()
    instances = clusterer.extract_object_instances(points, labels)
    
    # Group by class
    class_instances = {}
    for obj in instances:
        cid = obj['class_id']
        if cid not in class_instances:
            class_instances[cid] = []
        class_instances[cid].append(obj)
    
    print("\nObject instances found:")
    print(f"{'Class':<5} {'Name':<18} {'Instances':>10} {'Avg Points':>12} {'Size Range (m)'}")
    print("-"*70)
    
    for cid in sorted(class_instances.keys()):
        objs = class_instances[cid]
        name = KITTI_CLASSES_20[cid]
        n_instances = len(objs)
        avg_points = np.mean([o['num_points'] for o in objs])
        
        sizes = []
        for o in objs:
            size = np.linalg.norm(o['bbox_max'] - o['bbox_min'])
            sizes.append(size)
        
        size_min, size_max = np.min(sizes), np.max(sizes)
        
        print(f"{cid:<5} {name:<18} {n_instances:>10} {avg_points:>11.0f} {size_min:>5.2f}-{size_max:.2f}")
    
    # Analyze fragmentation in old method
    print("\n" + "="*70)
    print("OLD METHOD FRAGMENTATION ANALYSIS")
    print("="*70)
    
    block_size = 10.0
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    
    fragmentations = []
    
    for cid, objs in class_instances.items():
        for obj in objs:
            obj_points = obj['points'][:, :3]
            
            # Count how many grid blocks this object spans
            block_xs = np.unique(((obj_points[:, 0] - x_min) // block_size).astype(int))
            block_ys = np.unique(((obj_points[:, 1] - y_min) // block_size).astype(int))
            
            n_blocks = len(block_xs) * len(block_ys)
            
            if n_blocks > 1:
                fragmentations.append({
                    'class': cid,
                    'name': KITTI_CLASSES_20[cid],
                    'num_points': obj['num_points'],
                    'num_blocks': n_blocks
                })
    
    if fragmentations:
        # Sort by fragmentation severity
        fragmentations.sort(key=lambda x: x['num_blocks'], reverse=True)
        
        print(f"\nFragmented objects (top 10 worst):")
        print(f"{'Class':<18} {'Points':>8} {'Blocks':>8} {'Problem'}")
        print("-"*70)
        
        for frag in fragmentations[:10]:
            problem = "❌ SEVERE" if frag['num_blocks'] > 4 else "⚠️  Moderate"
            print(f"{frag['name']:<18} {frag['num_points']:>8} {frag['num_blocks']:>8} {problem}")
        
        print(f"\nTotal fragmented objects: {len(fragmentations)}")
        print(f"Average blocks per object: {np.mean([f['num_blocks'] for f in fragmentations]):.1f}")
    
    print("\n" + "="*70)
    print("NEW METHOD ADVANTAGES")
    print("="*70)
    print("✅ Each object instance is kept complete (no fragmentation)")
    print("✅ Model sees full object shape in single sample")
    print("✅ Context points added for spatial understanding")
    print("✅ Rare classes get more complete training samples")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Compare old vs new preprocessing methods'
    )
    parser.add_argument('--sequence', type=str, required=True,
                       help='Path to KITTI sequence')
    parser.add_argument('--scan', type=int, default=0,
                       help='Scan number to analyze')
    parser.add_argument('--output', type=str, default='comparison_viz',
                       help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading scan {args.scan:06d} from {args.sequence}...")
    
    bin_file = Path(args.sequence) / 'velodyne' / f'{args.scan:06d}.bin'
    label_file = Path(args.sequence) / 'labels' / f'{args.scan:06d}.label'
    
    if not bin_file.exists():
        print(f"Error: {bin_file} not found")
        return
    
    if not label_file.exists():
        print(f"Error: {label_file} not found")
        return
    
    points = load_velodyne_bin(bin_file)
    labels = load_label(label_file)
    
    print(f"Loaded {len(points):,} points")
    
    # Print statistics
    print_statistics(points, labels)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    print("1. Old method (grid-based)...")
    fig_old = visualize_old_method(points, labels)
    old_path = output_dir / f'old_method_scan_{args.scan:06d}.png'
    fig_old.savefig(old_path, dpi=150, bbox_inches='tight')
    print(f"   Saved: {old_path}")
    plt.close(fig_old)
    
    print("2. New method (object-aware)...")
    fig_new = visualize_new_method(points, labels)
    new_path = output_dir / f'new_method_scan_{args.scan:06d}.png'
    fig_new.savefig(new_path, dpi=150, bbox_inches='tight')
    print(f"   Saved: {new_path}")
    plt.close(fig_new)
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE")
    print("="*70)
    print(f"\nVisualization files saved to: {output_dir}")
    print(f"\nView with:")
    print(f"  xdg-open {old_path}")
    print(f"  xdg-open {new_path}")


if __name__ == '__main__':
    main()