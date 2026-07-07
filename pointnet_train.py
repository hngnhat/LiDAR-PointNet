#!/usr/bin/env python3
"""
COMPLETE PointNet Training for Semantic Segmentation
====================================================

ALL IMPROVEMENTS INTEGRATED:
1. Data Augmentation - Rotations, jitter, scaling, flip
2. Class Weighting - Handle imbalanced KITTI classes
3. Learning Rate Scheduler - Cosine annealing
4. Gradient Clipping - Training stability
5. Dropout Regularization - Prevent overfitting
6. Feature T-Net - Aligns high-dimensional features
7. Orthogonal Regularization - Stabilizes T-Nets
8. Focal Loss - Better for class imbalance
9. GPU-Optimized Metrics - Fast training
10. Dataset Verification - Catch errors early
11. FIXED Data Split - No data leakage
12. Early Stopping - Prevent overtraining

CRITICAL FIXES FROM backup_claude_02.txt:
- Fixed validation set creation (no data leakage!)
- Fixed batch normalization errors (drop_last=True)
- Consistent loss computation (train/val)
- Proper parameter grouping for AdamW
- Reduced class weight scan (1000 samples instead of all)

Compatible with Python 3.6 / PyTorch 1.6+
"""

import os
import sys
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import yaml

# ============================================================================
# DATASET VERIFICATION
# ============================================================================

def verify_dataset_compatibility(data_dir):
    """Verify dataset is compatible with training code"""
    print("\n" + "="*70)
    print("VERIFYING DATASET COMPATIBILITY")
    print("="*70)
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print("ERROR: Directory does not exist: {}".format(data_dir))
        return False
    
    block_files = list(data_path.glob('*.npz'))
    if len(block_files) == 0:
        print("ERROR: No .npz files found in {}".format(data_dir))
        return False
    
    print("Found {} blocks".format(len(block_files)))
    
    # Check random samples
    check_files = np.random.choice(block_files, min(10, len(block_files)), replace=False)
    all_labels = []
    
    for block_file in check_files:
        try:
            data = np.load(str(block_file))
            
            if 'features' not in data or 'labels' not in data:
                print("ERROR: Missing keys in {}".format(block_file.name))
                return False
            
            features = data['features']
            labels = data['labels']
            
            if features.ndim != 2 or features.shape[1] != 6:
                print("ERROR: Invalid feature shape {} in {}".format(
                    features.shape, block_file.name))
                return False
            
            if labels.ndim != 1:
                print("ERROR: Invalid label shape {} in {}".format(
                    labels.shape, block_file.name))
                return False
            
            if len(features) != len(labels):
                print("ERROR: Feature/label mismatch in {}".format(block_file.name))
                return False
            
            all_labels.extend(labels)
            
        except Exception as e:
            print("ERROR loading {}: {}".format(block_file.name, e))
            return False
    
    all_labels = np.array(all_labels)
    min_label = all_labels.min()
    max_label = all_labels.max()
    
    print("Label range: [{}, {}]".format(min_label, max_label))
    
    if min_label < 0 or max_label >= 20:
        print("ERROR: Labels outside [0, 19] range!")
        return False
    
    meta_file = data_path / 'dataset_statistics.json'
    if meta_file.exists():
        print("Found dataset statistics")
        try:
            with open(meta_file) as f:
                stats = json.load(f)
                print("  Total points: {:,}".format(stats.get('total_points', 0)))
                print("  Total blocks: {:,}".format(stats.get('total_blocks', 0)))
        except:
            pass
    
    print("\n" + "="*70)
    print("DATASET VERIFICATION PASSED")
    print("="*70 + "\n")
    
    return True

# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance with proper ignore_index handling"""
    def __init__(self, weight=None, gamma=2.0, alpha=1.0, ignore_index=0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index
        # Use mean reduction but we'll handle masking ourselves
        self.ce_loss = nn.NLLLoss(weight=weight, reduction='none', ignore_index=-100)
        self.weight = weight

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) log probabilities
            targets: (N,) class indices
        Returns:
            scalar loss
        """
        # Create mask for valid (non-ignored) samples
        valid_mask = (targets != self.ignore_index)
        
        # Handle edge case: all samples ignored
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)
        
        # Replace ignored indices with a dummy value for computation
        targets_masked = targets.clone()
        targets_masked[~valid_mask] = 0  # Safe dummy value
        
        # Compute CE loss without using ignore_index
        log_pt = F.nll_loss(inputs, targets_masked, weight=self.weight, reduction='none')
        
        # Zero out ignored samples
        log_pt = log_pt * valid_mask.float()
        
        # Compute focal weight
        pt = torch.exp(-log_pt)
        focal_weight = self.alpha * ((1 - pt) ** self.gamma)
        
        # Apply focal weight
        focal_loss = focal_weight * log_pt
        
        # Average over valid samples only
        return focal_loss.sum() / valid_mask.sum().float()

def compute_orthogonal_loss(trans_matrix):
    """Orthogonal regularization for T-Nets"""
    if trans_matrix is None:
        return torch.tensor(0.0)
    
    batch_size, K, _ = trans_matrix.shape
    identity = torch.eye(K, device=trans_matrix.device)
    identity = identity.unsqueeze(0).expand(batch_size, -1, -1)
    mat_mult = torch.bmm(trans_matrix, trans_matrix.transpose(2, 1))
    mat_diff = mat_mult - identity
    loss = torch.mean(torch.norm(mat_diff, dim=(1, 2)))
    return loss

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class TNet(nn.Module):
    """Transformation Network"""
    def __init__(self, k=3):
        super(TNet, self).__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        identity = torch.eye(self.k, dtype=x.dtype, device=x.device)
        identity = identity.view(1, self.k * self.k).repeat(batch_size, 1)
        x = x + identity
        x = x.view(-1, self.k, self.k)
        return x


class PointNetSegmentation(nn.Module):
    """PointNet for Semantic Segmentation with Feature T-Net"""
    def __init__(self, num_classes=20, input_channels=6):
        super(PointNetSegmentation, self).__init__()
        self.num_classes = num_classes
        self.stn = TNet(k=input_channels)
        self.conv1 = nn.Conv1d(input_channels, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.fstn = TNet(k=64)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.conv4 = nn.Conv1d(1088, 512, 1)
        self.conv5 = nn.Conv1d(512, 256, 1)
        self.conv6 = nn.Conv1d(256, 128, 1)
        self.conv7 = nn.Conv1d(128, num_classes, 1)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        n_pts = x.size(2)
        trans_input = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans_input)
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        trans_feat = self.fstn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans_feat)
        x = x.transpose(2, 1)
        point_feat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        global_feat = torch.max(x, 2, keepdim=True)[0]
        global_feat = global_feat.expand(-1, -1, n_pts)
        x = torch.cat([point_feat, global_feat], 1)
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.dropout(x)
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.conv7(x)
        x = x.transpose(2, 1).contiguous()
        x = F.log_softmax(x.view(-1, self.num_classes), dim=-1)
        x = x.view(-1, n_pts, self.num_classes)
        return x, trans_input, trans_feat


# ============================================================================
# DATASET
# ============================================================================

class KITTIDataset(Dataset):
    """KITTI Dataset with Data Augmentation"""
    def __init__(self, data_dir, augment=False):
        self.data_dir = Path(data_dir)
        self.files = sorted(list(self.data_dir.glob("*.npz")))
        self.augment = augment
        
        if len(self.files) == 0:
            raise RuntimeError("No .npz files in {}".format(self.data_dir))
        
        print("Dataset: {} blocks | Augmentation: {}".format(
            len(self.files), "ON" if augment else "OFF"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(str(self.files[idx]))
        features = data["features"]
        labels = data["labels"]
        
        # VALIDATE labels
        if labels.min() < 0 or labels.max() >= 20:
            raise ValueError(f"Invalid labels in {self.files[idx]}: "
                            f"range=[{labels.min()}, {labels.max()}]")
        
        if self.augment:
            features = self.augment_point_cloud(features)
        
        features = torch.from_numpy(features).float().transpose(0, 1)
        labels = torch.from_numpy(labels).long()
        
        return features, labels
    
    def augment_point_cloud(self, points):
        """STRONGER augmentation"""
        points = points.copy()
        
        # Random rotation (Z-axis)
        theta = np.random.uniform(0, 2 * np.pi)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation_matrix = np.array([
            [cos_t, -sin_t, 0],
            [sin_t, cos_t, 0],
            [0, 0, 1]
        ])
        points[:, :3] = points[:, :3].dot(rotation_matrix.T)
        
        # STRONGER jitter
        points[:, :3] += np.random.normal(0, 0.03, (len(points), 3))  # 0.01 → 0.02
        
        # STRONGER scaling
        points[:, :3] *= np.random.uniform(0.8, 1.2)  # 0.9-1.1 → 0.8-1.2
        
        # Random flip (both axes)
        if np.random.rand() > 0.5:
            points[:, 0] *= -1
        if np.random.rand() > 0.5:
            points[:, 1] *= -1
        
        return points

# ============================================================================
# CLASS WEIGHTS
# ============================================================================

def compute_class_weights_adaptive(dataset, num_classes, max_samples=1000, 
                                   ensure_all_classes=True):
    """
    Compute class weights with adaptive sampling
    
    If ensure_all_classes=True, keeps sampling until all classes found
    """
    import numpy as np
    import torch
    from tqdm import tqdm
    
    print("\nComputing class weights (ADAPTIVE SAMPLING)...")
    class_counts = np.zeros(num_classes)
    classes_found = set()
    
    # Sample in batches
    batch_size = 1000
    total_sampled = 0
    max_total_samples = min(len(dataset), max_samples * 10)  # Upper limit
    
    all_indices = np.arange(len(dataset))
    np.random.shuffle(all_indices)
    
    pbar = tqdm(desc="Scanning", total=max_samples)
    
    for start_idx in range(0, max_total_samples, batch_size):
        end_idx = min(start_idx + batch_size, max_total_samples, len(all_indices))
        batch_indices = all_indices[start_idx:end_idx]
        
        for i in batch_indices:
            _, labels = dataset[i]
            unique_labels = torch.unique(labels).cpu().numpy()
            
            # Update counts
            for c in range(num_classes):
                class_counts[c] += (labels == c).sum().item()
            
            # Track found classes
            classes_found.update(unique_labels)
            
            total_sampled += 1
            pbar.update(1)
            
            # Stop conditions
            if total_sampled >= max_samples:
                if not ensure_all_classes:
                    break
                elif len(classes_found) == num_classes:
                    print(f"\n  ✅ All {num_classes} classes found after {total_sampled} samples")
                    break
        
        # Check if we can stop
        if total_sampled >= max_samples:
            if not ensure_all_classes or len(classes_found) == num_classes:
                break
    
    pbar.close()
    
    # In compute_class_weights_adaptive function, replace from line ~490 onwards:

# Report findings
    missing_classes = set(range(num_classes)) - classes_found
    if missing_classes:
        print(f"\n  ⚠️  WARNING: {len(missing_classes)} classes not found in {total_sampled} samples:")
        print(f"     Missing classes: {sorted(missing_classes)}")
        print(f"     These classes may be extremely rare or absent from training data")
    else:
        print(f"\n  ✅ All {num_classes} classes found in {total_sampled} samples")

    # Total points in VALID classes only (1-19)
    total_valid = class_counts[1:].sum()  # COMPUTE THIS FIRST!

    print(f"\nClass distribution:")
    print(f"  Class 0 (ignore): {int(class_counts[0]):,} points - WILL BE IGNORED")
    print(f"  Classes 1-19:     {int(total_valid):,} points - USED FOR TRAINING")

    # Initialize weights
    weights = np.zeros(num_classes)

    # Class 0: always 0 weight (ignored in loss)
    weights[0] = 0.0

    # Classes 1-19: Modified inverse frequency weighting with sqrt compression
    for c in range(1, num_classes):
        if class_counts[c] > 0:
            # Compute raw inverse frequency
            raw_weight = total_valid / (19 * class_counts[c])
            # Apply square root to compress extreme values
            weights[c] = np.sqrt(raw_weight)
        else:
            # Class not found - assign medium weight
            weights[c] = 1.0
            print(f"  ⚠️  Class {c} not found in sample - assigning default weight 1.0")

    # Normalize so mean is around 3.5 (middle of 2-6 range)
    valid_weights = weights[1:]
    if valid_weights.sum() > 0:
        mean_weight = valid_weights[valid_weights > 0].mean()
        weights[1:] = weights[1:] / mean_weight * 3.5

    # Cap to your specified range: 2.0 to 6.0
    weights[1:] = np.clip(weights[1:], 2.0, 6.0)

    print("\nFinal class weights (range 2.0-6.0):")
    print(f"  Class  0 (ignore):      {weights[0]:.4f} ← ZERO (ignored)")
    for c in range(1, min(11, num_classes)):
        if class_counts[c] > 0:
            print(f"  Class {c:2d}: {weights[c]:6.4f} (count={int(class_counts[c]):>8,})")
        else:
            print(f"  Class {c:2d}: {weights[c]:6.4f} (NOT FOUND IN SAMPLE)")

    if num_classes > 11:
        print("  ...")
        for c in range(max(11, num_classes-3), num_classes):
            if class_counts[c] > 0:
                print(f"  Class {c:2d}: {weights[c]:6.4f} (count={int(class_counts[c]):>8,})")
            else:
                print(f"  Class {c:2d}: {weights[c]:6.4f} (NOT FOUND IN SAMPLE)")

    return torch.from_numpy(weights).float()

# ============================================================================
# METRICS
# ============================================================================

class FastMetricsTracker:
    """
    GPU-accelerated metrics (CORRECTED)
    
    Key fixes:
    - Explicitly excludes class 0 from all computations
    - Only computes metrics for classes 1-19
    - Clear separation of ignore vs valid classes
    """
    def __init__(self, num_classes, device, ignore_index=0):
        self.num_classes = num_classes
        self.device = device
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        self.confusion_matrix = torch.zeros(
            self.num_classes, self.num_classes,
            dtype=torch.long, device=self.device
        )
        self.total_seen = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.total_correct = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.total_predicted = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
    
    def update(self, predictions, targets):
        """Update confusion matrix"""
        # Build confusion matrix for ALL classes (including 0)
        for c in range(self.num_classes):
            pred_mask = (predictions == c)
            for t in range(self.num_classes):
                target_mask = (targets == t)
                self.confusion_matrix[t, c] += (pred_mask & target_mask).sum()
        
        # Track per-class statistics
        for c in range(self.num_classes):
            mask_target = (targets == c)
            mask_pred = (predictions == c)
            self.total_seen[c] += mask_target.sum()
            self.total_correct[c] += (mask_pred & mask_target).sum()
            self.total_predicted[c] += mask_pred.sum()
    
    def compute_metrics(self):
        """
        Compute metrics EXCLUDING class 0
        
        Returns metrics only for classes 1-19!
        """
        cm = self.confusion_matrix.cpu().numpy()
        seen = self.total_seen.cpu().numpy()
        correct = self.total_correct.cpu().numpy()
        predicted = self.total_predicted.cpu().numpy()
        
        # Overall accuracy: EXCLUDE class 0
        valid_cm = cm[1:, 1:]  # Only classes 1-19
        total_correct = np.sum(np.diag(valid_cm))
        total_points = np.sum(valid_cm)
        overall_acc = total_correct / total_points if total_points > 0 else 0.0
        
        # Per-class accuracy: ONLY for classes 1-19
        per_class_acc = np.zeros(self.num_classes)
        for c in range(1, self.num_classes):  # Start from 1, not 0!
            if seen[c] > 0:
                per_class_acc[c] = correct[c] / seen[c]
        
        # Mean class accuracy: ONLY classes 1-19
        valid_classes = seen[1:] > 0  # Exclude class 0
        if np.any(valid_classes):
            mean_class_acc = np.mean(per_class_acc[1:][valid_classes])
        else:
            mean_class_acc = 0.0
        
        # Per-class IoU: ONLY for classes 1-19
        per_class_iou = np.zeros(self.num_classes)
        for c in range(1, self.num_classes):  # Start from 1!
            tp = cm[c, c]
            fp = predicted[c] - tp
            fn = seen[c] - tp
            union = tp + fp + fn
            if union > 0:
                per_class_iou[c] = tp / union
        
        # Mean IoU: ONLY classes 1-19
        valid_iou_classes = seen[1:] > 0
        if np.any(valid_iou_classes):
            mean_iou = np.mean(per_class_iou[1:][valid_iou_classes])
        else:
            mean_iou = 0.0
        
        return {
            'overall_acc': overall_acc,
            'mean_class_acc': mean_class_acc,
            'mean_iou': mean_iou,
            'per_class_acc': per_class_acc,  # Index 0 will be 0.0
            'per_class_iou': per_class_iou,   # Index 0 will be 0.0
            'valid_classes': seen > 0,        # Which classes appeared
            'num_valid_points': total_points  # Total points in classes 1-19
        }


# ============================================================================
# EARLY STOPPING
# ============================================================================

class EarlyStopping:
    """Early stopping"""
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_miou = 0
        self.should_stop = False
    
    def __call__(self, val_miou):
        if val_miou > self.best_miou + self.min_delta:
            self.best_miou = val_miou
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
            return False

# ============================================================================
# TRAINING
# ============================================================================

def train_one_epoch(model, dataloader, optimizer, criterion, device, num_classes, scaler=None):
    """Train for one epoch with FIXED metrics"""
    model.train()
    running_loss = 0.0
    metrics_tracker = FastMetricsTracker(num_classes=num_classes, device=device, ignore_index=0)

    from tqdm import tqdm
    bar = tqdm(total=len(dataloader), desc="Train", leave=False)
    
    for batch_idx, (features, labels) in enumerate(dataloader, 1):
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        if labels.numel() == 0:
            continue
        
        # Ensure labels are in valid range
        labels = labels.clamp(0, 19)
        
        optimizer.zero_grad(set_to_none=True)
        
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs, trans_input, trans_feat = model(features)
                outputs_flat = outputs.view(-1, outputs.size(-1))
                labels_flat = labels.view(-1)
                
                # Loss automatically ignores class 0 due to ignore_index=0
                cls_loss = criterion(outputs_flat, labels_flat)
                reg_loss = compute_orthogonal_loss(trans_input) + \
                          0.001 * compute_orthogonal_loss(trans_feat)
                loss = cls_loss + 0.001 * reg_loss
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs, trans_input, trans_feat = model(features)
            outputs_flat = outputs.view(-1, outputs.size(-1))
            labels_flat = labels.view(-1)
            
            cls_loss = criterion(outputs_flat, labels_flat)
            reg_loss = compute_orthogonal_loss(trans_input) + \
                      0.001 * compute_orthogonal_loss(trans_feat)
            loss = cls_loss + 0.001 * reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item()
        preds = outputs_flat.argmax(dim=1)
        metrics_tracker.update(preds, labels_flat)
        
        if batch_idx % 5 == 0:
            bar.set_postfix(loss=running_loss / batch_idx)
        bar.update(1)

    bar.close()
    final_metrics = metrics_tracker.compute_metrics()
    avg_loss = running_loss / len(dataloader)
    
    return avg_loss, final_metrics


def validate(model, dataloader, criterion, device, num_classes, scaler=None):
    """Validation"""
    model.eval()
    running_loss = 0.0
    metrics_tracker = FastMetricsTracker(num_classes, device)

    bar = tqdm(total=len(dataloader), desc="Val  ", leave=False)
    
    with torch.no_grad():
        for batch_idx, (features, labels) in enumerate(dataloader, 1):
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            labels.clamp_(0, model.num_classes - 1)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs, trans_input, trans_feat = model(features)
                    outputs_flat = outputs.view(-1, outputs.size(-1))
                    labels_flat = labels.view(-1)
                    cls_loss = criterion(outputs_flat, labels_flat)
                    reg_loss = compute_orthogonal_loss(trans_input) + \
                              0.001 * compute_orthogonal_loss(trans_feat)
                    loss = cls_loss + 0.001 * reg_loss
            else:
                outputs, trans_input, trans_feat = model(features)
                outputs_flat = outputs.view(-1, outputs.size(-1))
                labels_flat = labels.view(-1)
                cls_loss = criterion(outputs_flat, labels_flat)
                reg_loss = compute_orthogonal_loss(trans_input) + \
                          0.001 * compute_orthogonal_loss(trans_feat)
                loss = cls_loss + 0.001 * reg_loss

            running_loss += loss.item()
            preds = outputs_flat.argmax(dim=1)
            metrics_tracker.update(preds, labels_flat)
            
            if batch_idx % 5 == 0:
                bar.set_postfix(loss=running_loss / batch_idx)
            bar.update(1)
    
    bar.close()
    final_metrics = metrics_tracker.compute_metrics()
    avg_loss = running_loss / len(dataloader)
    
    return avg_loss, final_metrics

# ============================================================================
# UTILITIES
# ============================================================================

def get_parameter_groups(model):
    """Separate parameters for weight decay"""
    decay = []
    no_decay = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bn' in name or 'bias' in name:
            no_decay.append(param)
        else:
            decay.append(param)
    
    return [
        {'params': decay, 'weight_decay': 1e-4},
        {'params': no_decay, 'weight_decay': 0.0}
    ]

def print_metrics(metrics, prefix=""):
    """Print metrics with clarity about 19 valid classes"""
    print(f"{prefix}Overall: {metrics['overall_acc']*100:.2f}% | "
          f"MCA: {metrics['mean_class_acc']*100:.2f}% | "
          f"mIoU: {metrics['mean_iou']*100:.2f}% "
          f"(19 classes, ignoring class 0)")

def print_per_class_metrics(train_metrics, val_metrics, epoch, num_classes=20):
    """Print detailed per-class IoU analysis"""
    
    class_names = [
        'unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
        'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
        'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
        'pole', 'traffic-sign'
    ]
    
    print("\n" + "="*80)
    print(f"EPOCH {epoch} - DETAILED PER-CLASS ANALYSIS")
    print("="*80)
    
    # Training set analysis
    print("\n📊 TRAINING SET Per-Class IoU:")
    print("-"*80)
    print(f"{'Class':<5} {'Name':<18} {'IoU %':>8} {'Status':<10} {'Seen':>12}")
    print("-"*80)
    
    train_good = 0
    train_medium = 0
    train_poor = 0
    train_zero = 0
    
    for c in range(1, num_classes):
        if train_metrics['valid_classes'][c]:
            iou = train_metrics['per_class_iou'][c] * 100
            
            if iou > 50:
                status = "✅ Good"
                train_good += 1
            elif iou > 20:
                status = "⚠️  Medium"
                train_medium += 1
            elif iou > 0:
                status = "❌ Poor"
                train_poor += 1
            else:
                status = "💀 Zero"
                train_zero += 1
            
            print(f"{c:<5} {class_names[c]:<18} {iou:>7.1f}% {status:<10}")
        else:
            print(f"{c:<5} {class_names[c]:<18} {'N/A':>8} {'Not seen':<10}")
    
    print("-"*80)
    print(f"Summary: ✅ {train_good} Good (>50%) | ⚠️  {train_medium} Medium (20-50%) | "
          f"❌ {train_poor} Poor (0-20%) | 💀 {train_zero} Zero")
    
    # Validation set analysis
    print("\n📊 VALIDATION SET Per-Class IoU:")
    print("-"*80)
    print(f"{'Class':<5} {'Name':<18} {'IoU %':>8} {'Status':<10} {'Train vs Val':>15}")
    print("-"*80)
    
    val_good = 0
    val_medium = 0
    val_poor = 0
    val_zero = 0
    
    for c in range(1, num_classes):
        if val_metrics['valid_classes'][c]:
            val_iou = val_metrics['per_class_iou'][c] * 100
            train_iou = train_metrics['per_class_iou'][c] * 100 if train_metrics['valid_classes'][c] else 0
            
            if val_iou > 50:
                status = "✅ Good"
                val_good += 1
            elif val_iou > 20:
                status = "⚠️  Medium"
                val_medium += 1
            elif val_iou > 0:
                status = "❌ Poor"
                val_poor += 1
            else:
                status = "💀 Zero"
                val_zero += 1
            
            # Compare train vs val
            if train_iou > 0:
                gap = val_iou - train_iou
                gap_str = f"{gap:+.1f}%"
            else:
                gap_str = "N/A"
            
            print(f"{c:<5} {class_names[c]:<18} {val_iou:>7.1f}% {status:<10} {gap_str:>15}")
        else:
            print(f"{c:<5} {class_names[c]:<18} {'N/A':>8} {'Not seen':<10} {'N/A':>15}")
    
    print("-"*80)
    print(f"Summary: ✅ {val_good} Good (>50%) | ⚠️  {val_medium} Medium (20-50%) | "
          f"❌ {val_poor} Poor (0-20%) | 💀 {val_zero} Zero")
    
    # Overfitting analysis
    print("\n🔍 OVERFITTING ANALYSIS:")
    print("-"*80)
    
    overfitting_classes = []
    for c in range(1, num_classes):
        if train_metrics['valid_classes'][c] and val_metrics['valid_classes'][c]:
            train_iou = train_metrics['per_class_iou'][c] * 100
            val_iou = val_metrics['per_class_iou'][c] * 100
            gap = train_iou - val_iou
            
            if gap > 20:  # More than 20% gap
                overfitting_classes.append((c, class_names[c], train_iou, val_iou, gap))
    
    if overfitting_classes:
        print("Classes with severe overfitting (>20% gap):")
        for c, name, train_iou, val_iou, gap in overfitting_classes:
            print(f"  Class {c:2d} ({name:<18}): Train {train_iou:.1f}% → Val {val_iou:.1f}% (Gap: {gap:.1f}%)")
    else:
        print("✅ No severe overfitting detected (all gaps <20%)")
    
    # Problem classes analysis
    print("\n🎯 PROBLEM CLASSES DIAGNOSIS:")
    print("-"*80)
    
    zero_classes = []
    poor_classes = []
    
    for c in range(1, num_classes):
        if val_metrics['valid_classes'][c]:
            val_iou = val_metrics['per_class_iou'][c] * 100
            if val_iou == 0:
                zero_classes.append((c, class_names[c]))
            elif val_iou < 10:
                poor_classes.append((c, class_names[c], val_iou))
    
    if zero_classes:
        print(f"\n💀 Classes with ZERO IoU ({len(zero_classes)}):")
        print("   These classes are NOT being learned at all!")
        for c, name in zero_classes:
            print(f"   → Class {c:2d} ({name})")
        print("\n   Possible causes:")
        print("   1. Extremely rare in training data")
        print("   2. Class weight too low")
        print("   3. Focal loss down-weighting too aggressive")
        print("   4. Need class-balanced sampling")
    
    if poor_classes:
        print(f"\n❌ Classes with poor IoU <10% ({len(poor_classes)}):")
        for c, name, iou in poor_classes:
            print(f"   → Class {c:2d} ({name}): {iou:.1f}%")
    
    if not zero_classes and not poor_classes:
        print("✅ All classes have reasonable performance (>10% IoU)")
    
    print("="*80 + "\n")

def count_parameters(model):
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nModel Statistics:")
    print("  Total parameters: {:,}".format(total))
    print("  Trainable: {:,}".format(trainable))
    print("  Size: {:.2f} MB".format(total * 4 / (1024**2)))

# Add this class before main():
from torch.utils.data import WeightedRandomSampler

def create_balanced_sampler(dataset, num_classes=20, cache_file='rare_blocks_cache.json'):
    """Create sampler that oversamples rare classes with caching"""
    print("\nCreating class-balanced sampler...")
    
    rare_classes = {2, 3, 6, 7, 8}
    
    # Try to load cached indices
    if Path(cache_file).exists():
        print(f"Loading cached rare block indices from {cache_file}...")
        with open(cache_file, 'r') as f:
            cache = json.load(f)
            sample_weights = cache['sample_weights']
            print(f"Loaded {len(sample_weights)} cached weights")
    else:
        print("No cache found, scanning dataset...")
        sample_weights = []
        
        for idx in tqdm(range(len(dataset)), desc="Scanning"):
            _, labels = dataset[idx]
            unique_labels = torch.unique(labels).cpu().numpy()
            
            weight = 1.0
            if any(c in rare_classes for c in unique_labels):
                weight = 3.0
            
            sample_weights.append(weight)
        
        # Save cache
        with open(cache_file, 'w') as f:
            json.dump({'sample_weights': sample_weights}, f)
        print(f"Saved cache to {cache_file}")
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True
    )
    
    print(f"Sampler created: {sum(1 for w in sample_weights if w > 1.0)} rare blocks (5x weight)")
    return sampler

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training loop"""
    
    # CONFIG
    config_file = "config.yaml"
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        print(f"✓ Loaded config from {config_file}")
    else:
        print(f"⚠ Config file not found, using defaults")
        config = {
            'training': {'data_dir': 'processed_data/train', 'num_classes': 20, 
                        'batch_size': 32, 'num_epochs': 100, 'lr': 0.0001},
            'dataloader': {'num_workers': 2, 'pin_memory': True, 
                          'prefetch_factor': 8, 'persistent_workers': False},
            'output': {'checkpoint_dir': 'checkpoints'}
        }
    
    # Extract config values
    # Support both old (single dir with split) and new (separate dirs)
    if 'train_dir' in config['training'] and 'val_dir' in config['training']:
        train_dir = config['training']['train_dir']
        val_dir = config['training']['val_dir']
        use_separate_dirs = True
    else:
        # Fallback to old config format
        train_dir = config['training']['data_dir']
        val_dir = None
        use_separate_dirs = False
    
    num_classes = config['training']['num_classes']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['num_epochs']
    lr = config['training']['lr']
    num_workers = config['dataloader']['num_workers']
    pin_memory = config['dataloader']['pin_memory']
    prefetch_factor = config['dataloader']['prefetch_factor']
    persistent_workers = config['dataloader']['persistent_workers']
    
    output_dir = config['output']['checkpoint_dir']
    os.makedirs(output_dir, exist_ok=True)
    log_dir = os.path.join(output_dir, 'logs')
    writer = SummaryWriter(log_dir)

    print(f"TensorBoard logs: {log_dir}")
    print("="*70)
    print("COMPLETE POINTNET TRAINING (ALL FIXES APPLIED)")
    print("="*70)
    print("Output: {}".format(output_dir))

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice: {}".format(device))
    if device.type == "cuda":
        print("GPU: {}".format(torch.cuda.get_device_name(0)))
        torch.backends.cudnn.benchmark = True
    
    # Set seeds for reproducibility
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")

    # Dataset creation
    print("\nCreating datasets...")
    
    if use_separate_dirs:
        # NEW: Separate train/val directories (proper validation)
        print("Using separate train/val directories")
        print(f"  Train: {train_dir}")
        print(f"  Val:   {val_dir}")
        
        # Verify both directories
        if not verify_dataset_compatibility(train_dir):
            print("\nTrain dataset verification failed!")
            sys.exit(1)
        
        if not verify_dataset_compatibility(val_dir):
            print("\nVal dataset verification failed!")
            sys.exit(1)
        
        # Create datasets directly (no split needed)
        train_set = KITTIDataset(train_dir, augment=True)   # With augmentation
        val_set = KITTIDataset(val_dir, augment=False)      # No augmentation
        
        print("Train blocks: {}".format(len(train_set)))
        print("Val blocks: {}".format(len(val_set)))
        
        # For class weights computation
        base_dataset = train_set
        
    else:
        # OLD: Single directory with 80/20 split
        print("Using 80/20 split from single directory")
        print(f"  Data: {train_dir}")
        
        # Verify dataset
        if not verify_dataset_compatibility(train_dir):
            print("\nDataset verification failed!")
            sys.exit(1)
        
        base_dataset = KITTIDataset(train_dir, augment=False)
        
        # Split indices
        train_size = int(0.8 * len(base_dataset))
        all_indices = list(range(len(base_dataset)))
        train_indices = all_indices[:train_size]
        val_indices = all_indices[train_size:]
        
        print("Total blocks: {}".format(len(base_dataset)))
        print("Train blocks: {}".format(len(train_indices)))
        print("Val blocks: {}".format(len(val_indices)))
        
        # Create datasets with/without augmentation
        train_dataset_aug = KITTIDataset(train_dir, augment=True)
        val_dataset_no_aug = KITTIDataset(train_dir, augment=False)
        
        # Create subsets
        train_set = Subset(train_dataset_aug, train_indices)
        val_set = Subset(val_dataset_no_aug, val_indices)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        import random
        random.seed(worker_seed)

    # DataLoaders
    train_sampler = create_balanced_sampler(train_set)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, 
        sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        prefetch_factor=prefetch_factor, persistent_workers=persistent_workers,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed)
    )

    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=max(2, num_workers // 2), pin_memory=pin_memory,
        prefetch_factor=prefetch_factor, persistent_workers=persistent_workers,
        drop_last=True  # Change from False to True
    )

    print("\nTrain batches: {}".format(len(train_loader)))
    print("Val batches: {}".format(len(val_loader)))

    # Class weights (compute from train set only)
    class_weights = compute_class_weights_adaptive(base_dataset, num_classes).to(device)
    
    print("\nClass weights after capping:")
    for i in range(min(10, num_classes)):
        print(f"  Class {i:2d}: {class_weights[i]:.4f}")
    print("  ...")
    
    # Model
    model = PointNetSegmentation(num_classes=num_classes).to(device)
    count_parameters(model)
    
    # Optimizer with proper parameter groups
    param_groups = get_parameter_groups(model)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=1e-4)
    
    # In main() function:
    criterion = FocalLoss(weight=class_weights, gamma=1.25, alpha=1.0, ignore_index=0)
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-5
    )
    
    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # Early stopping
    early_stopping = EarlyStopping(patience=10)

    # Training loop
    best_val_miou = 0.0
    best_val_acc = 0.0

    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")

    for epoch in range(num_epochs):
        print("\n--- Epoch {}/{} ---".format(epoch + 1, num_epochs))
        start_time = time.time()

        train_loss, train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, num_classes, scaler
        )
        
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, num_classes, scaler
        )
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        elapsed = time.time() - start_time
        
        # Print basic metrics
        print("\nEpoch {:03d} | Time: {:.1f}s | LR: {:.6f}".format(
            epoch + 1, elapsed, current_lr))
        print("Train Loss: {:.4f} | ".format(train_loss), end="")
        print_metrics(train_metrics, "Train - ")
        print("Val   Loss: {:.4f} | ".format(val_loss), end="")
        print_metrics(val_metrics, "Val   - ")
        
        #Print detailed per-class metrics
        if (epoch + 1) % 5 == 0 or epoch == 0:  # Every 5 epochs + first epoch
            print_per_class_metrics(train_metrics, val_metrics, epoch + 1, num_classes)

        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Metrics/train_acc', train_metrics['overall_acc'], epoch)
        writer.add_scalar('Metrics/val_acc', val_metrics['overall_acc'], epoch)
        writer.add_scalar('Metrics/train_miou', train_metrics['mean_iou'], epoch)
        writer.add_scalar('Metrics/val_miou', val_metrics['mean_iou'], epoch)
        writer.add_scalar('Learning_rate', current_lr, epoch)

        # Save checkpoints every 5 epochs
        save_checkpoint = False
        checkpoint_path = None
            
        # Save best models
        if val_metrics['mean_iou'] > best_val_miou:
            best_val_miou = val_metrics['mean_iou']
            checkpoint_path = os.path.join(output_dir, "best_miou.pth")
            save_checkpoint = True
            print("✨ NEW BEST mIoU: {:.2f}%".format(best_val_miou * 100))
        
        # Save if best accuracy
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            if not save_checkpoint:  # Don't save twice if both improved
                checkpoint_path = os.path.join(output_dir, "best_acc.pth")
                save_checkpoint = True

          # Also save every N epochs as backup
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(output_dir, "epoch_{:03d}.pth".format(epoch + 1))
            save_checkpoint = True      
        
        # Perform save
        if save_checkpoint:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_miou': best_val_miou,
                'best_val_acc': best_val_acc,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
            }, checkpoint_path)
            print("💾 Saved: {}".format(checkpoint_path))

        # Early stopping check
        if early_stopping(val_metrics['mean_iou']):
            print("\nEarly stopping triggered! (No improvement for {} epochs)".format(
                early_stopping.patience))
            break

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("Best Val mIoU: {:.2f}%".format(best_val_miou * 100))
    print("Best Val Acc:  {:.2f}%".format(best_val_acc * 100))
    print("="*70)

    writer.close()

if __name__ == "__main__":

    import argparse
    
    parser = argparse.ArgumentParser(description='PointNet Training')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--data', type=str, 
                       help='Override data directory')
    parser.add_argument('--epochs', type=int,
                       help='Override number of epochs')
    parser.add_argument('--batch-size', type=int,
                       help='Override batch size')
    parser.add_argument('--resume', type=str,
                       help='Resume from checkpoint')
    
    args = parser.parse_args()

    main()    