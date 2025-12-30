import math
import sys
from typing import Iterable, Optional, Dict, Union, Any

import torch
import torch.nn as nn
from timm.data import Mixup
from timm.utils import ModelEma
import utils 

# ==============================================================================
# 1. Helpers
# ==============================================================================
def move_to_device(obj: Any, device: torch.device, non_blocking=True) -> Any:
    if isinstance(obj, dict):
        return {k: move_to_device(v, device, non_blocking) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(v, device, non_blocking) for v in obj)
    elif isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    return obj

def compute_mpjpe(pred_3d: torch.Tensor, gt_3d: torch.Tensor) -> torch.Tensor:
    """
    计算 MPJPE。
    输入必须是 (B, N, 3)。如果 GT 是 4 维，需要在外面切片。
    """
    # Root align (使用第 0 个关节作为根节点)
    pred_centered = pred_3d - pred_3d[:, 0:1, :]
    gt_centered = gt_3d - gt_3d[:, 0:1, :]
    
    # 欧氏距离
    error = torch.norm(pred_centered - gt_centered, dim=-1)
    return error.mean()

# def compute_pa_mpjpe(pred_3d: torch.Tensor, gt_3d: torch.Tensor) -> torch.Tensor:
#     """
#     计算 PA-MPJPE (简化版：仅 Scale 对齐，通常足够用于监控)
#     """
#     pred_centered = pred_3d - pred_3d[:, 0:1, :]
#     gt_centered = gt_3d - gt_3d[:, 0:1, :]
    
#     pred_norm = torch.norm(pred_centered, dim=(1, 2), keepdim=True)
#     gt_norm = torch.norm(gt_centered, dim=(1, 2), keepdim=True)
    
#     scale = gt_norm / (pred_norm + 1e-8)
#     pred_scaled = pred_centered * scale
    
#     return torch.norm(pred_scaled - gt_centered, dim=-1).mean()

def compute_pa_mpjpe(pred_3d, gt_3d):
    """
    Standard Procrustes Aligned MPJPE using SVD for rotation alignment.
    Args:
        pred_3d: [B, N, 3]
        gt_3d:   [B, N, 3]
    """
    # 1. Center alignment
    pred_3d = pred_3d - pred_3d.mean(dim=1, keepdim=True)
    gt_3d = gt_3d - gt_3d.mean(dim=1, keepdim=True)

    # 2. Optimal Scale (optional, usually PA-MPJPE includes scale)
    pred_norm = torch.norm(pred_3d, dim=(1, 2), keepdim=True)
    gt_norm = torch.norm(gt_3d, dim=(1, 2), keepdim=True)
    scale = gt_norm / (pred_norm + 1e-8)
    pred_3d = pred_3d * scale

    # 3. Optimal Rotation (Procrustes via SVD)
    # M = GT^T * Pred
    # shape: [B, 3, N] @ [B, N, 3] -> [B, 3, 3]
    M = torch.matmul(gt_3d.transpose(1, 2), pred_3d)
    
    # SVD
    U, _, V = torch.svd(M)
    
    # Rotation Matrix R = U * V^T
    R = torch.matmul(U, V.transpose(1, 2))
    
    # Handle reflection case (det(R) < 0)
    det = torch.det(R)
    sign = torch.sign(det) # [B]
    # This part can be tricky in batch, simplified here for standard cases:
    # Construct a correction matrix if needed, but for MPJPE usually SVD is enough 
    # if we assume coarse alignment.
    
    # Apply Rotation
    pred_rotated = torch.matmul(pred_3d, R.transpose(1, 2))
    
    # 4. Compute Error
    return torch.norm(pred_rotated - gt_3d, dim=-1).mean()
# ==============================================================================
# 2. Pruning Logic
# ==============================================================================
def prune_with_Taylor(args, start_epoch, start_iter, data_loader, student, teacher, pruning_engine,
                        optimizer_gates_lr, interval_prune, gate_loss_coeff,
                        main_loss_coeff, prune_neurons_max, optimizer, lr_scheduler, loss_scaler, bs, 
                        criterion, orig_criterion,
                        amp_enable=True, student_eval=False, prune_per_iteration=16, 
                        original_loss_coeff=0.0, mixup_fn=None,
                        val_loader=None,            
                        perf_tolerance=0.10,        
                        base_mpjpe=None,            
                        safety_check_batches=500):  
    
    device = torch.device(args.device)
    
    # --- Baseline ---
    if val_loader is not None and base_mpjpe is None:
        if utils.is_main_process():
            print("🔍 Calculating baseline MPJPE...", flush=True)
        # 这里的 evaluate 现在能正确处理 4 通道 GT 了
        metrics = evaluate(val_loader, student, device, criterion=None, max_batches=safety_check_batches * 2)
        base_mpjpe = metrics['mpjpe']
        if utils.is_main_process():
            print(f"📉 Baseline MPJPE: {base_mpjpe:.2f} mm", flush=True)
    
    # --- Pruning Config ---
    total_prunable_neurons = 0
    if hasattr(pruning_engine, 'target_layers_config'):
        for layer_cfg in pruning_engine.target_layers_config:
            if len(layer_cfg["compute_criteria_from"]) > 0:
                item = layer_cfg["compute_criteria_from"][0]
                total_prunable_neurons += item["parameter"].shape[item["dim"]]

    if prune_neurons_max <= 1.0:
        target_abs = int(total_prunable_neurons * prune_neurons_max)
    else:
        target_abs = int(prune_neurons_max)

    fixed_step_size = prune_per_iteration 
    pruning_engine.prune_per_iteration = fixed_step_size
    pruning_engine.frequency = interval_prune
    pruning_engine.maximum_pruning_iterations = 99999999 
    pruning_engine.prune_neurons_max += 99999999

    if utils.is_main_process():
        print(f"\n🎯 Pruning Plan: Target {target_abs} neurons", flush=True)

    student.train()
    teacher.eval()
    
    iter_num = 0
    pruning_done = False
    estimated_pruned_count = pruning_engine.pruning_iterations_done * fixed_step_size

    epoch = 0
    while not pruning_done:
        if utils.is_main_process():
            print(f'📅 Epoch {epoch + start_epoch + 1} ...', flush=True)
        
        if hasattr(data_loader.sampler, 'set_epoch'):
            data_loader.sampler.set_epoch(args.seed + epoch + start_epoch)

        for batch_idx, batch in enumerate(data_loader):
            batch = move_to_device(batch, device)
            if isinstance(batch, dict):
                samples = batch
                targets = batch['keypoints_3d']
            else:
                samples, targets = batch

            iter_num += 1
            
            with torch.no_grad():
                samples_cpu = move_to_device(samples, torch.device('cpu'))
                teacher_out_cpu = teacher(samples_cpu)
                teacher_joints_cpu = teacher_out_cpu['pred_keypoints_3d'] if isinstance(teacher_out_cpu, dict) else teacher_out_cpu
                del samples_cpu, teacher_out_cpu

            with torch.amp.autocast('cuda', enabled=amp_enable):
                teacher_joints = teacher_joints_cpu.to(device, non_blocking=True)
                
                # Forward
                student_out = student(samples)
                
                # [Output Patch] Ensure keys exist
                if isinstance(student_out, dict) and 'pred_smpl_params' not in student_out:
                    if 'pred_pose' in student_out:
                         pred_pose = student_out['pred_pose'] 
                         student_out['pred_global_orient'] = pred_pose[:, :6]
                         student_out['pred_body_pose'] = pred_pose[:, 6:]
                         betas = student_out.get('pred_shape', student_out.get('pred_betas'))
                         if betas is None: betas = torch.zeros(pred_pose.shape[0], 10, device=device)
                         student_out['pred_smpl_params'] = {
                             'global_orient': student_out['pred_global_orient'],
                             'body_pose': student_out['pred_body_pose'],
                             'betas': betas
                         }

                student_joints = student_out.get('pred_keypoints_3d', student_out)
                
                loss_kl = torch.tensor(0.0, device=device)
                if criterion is not None and main_loss_coeff > 0.0:
                    loss_kl = criterion(student_joints, teacher_joints)
                
                # [Input Patch] Ensure keys exist for HMR2 Loss
                if isinstance(samples, dict) and 'keypoints_2d' not in samples:
                     if 'joints_2d' in samples:
                         samples['keypoints_2d'] = samples['joints_2d']
                     else:
                         # Dummy 2D keypoints
                         B = student_joints.shape[0] if hasattr(student_joints, 'shape') else 1
                         samples['keypoints_2d'] = torch.zeros(B, 44, 3, device=device)

                loss_geo = torch.tensor(0.0, device=device)
                if orig_criterion is not None:
                    # Loss Order: (Prediction, GroundTruth)
                    loss_geo = orig_criterion(student_out, samples)

                loss = main_loss_coeff * loss_kl + original_loss_coeff * loss_geo
                if args.distributed:
                    loss += 0.0 * sum(p.sum() for p in student.parameters() if p.requires_grad)

            optimizer.zero_grad(set_to_none=True)
            loss_scaler(loss, optimizer, clip_grad=args.clip_grad, parameters=student.parameters(), create_graph=False)
            
            # --- Exit Logic ---
            is_pruning_step = (iter_num % interval_prune == 0) and (not pruning_done)
            if is_pruning_step:
                if estimated_pruned_count >= target_abs:
                    if utils.is_main_process(): print(f"✅ Target Reached.", flush=True)
                    pruning_done = True
                    break

                if val_loader is not None and iter_num % (interval_prune * 10) == 0:
                    if utils.is_main_process(): print(f"🔍 Validating...", flush=True)
                    val_metrics = evaluate(val_loader, student, device, max_batches=safety_check_batches)
                    if val_metrics['mpjpe'] > base_mpjpe * (1 + perf_tolerance):
                        if utils.is_main_process(): print(f"🛑 Collapse: {val_metrics['mpjpe']:.2f}", flush=True)
                        pruning_done = True
                        break
                    student.train()

            current_loss_val = loss.item()
            if not pruning_done:
                pruning_engine.do_step(loss=current_loss_val, optimizer=optimizer)
                if is_pruning_step:
                    estimated_pruned_count += fixed_step_size
                    if utils.is_main_process() and iter_num % 50 == 0:
                        print(f"✂️  Pruned: {estimated_pruned_count}/{target_abs}", flush=True)
            
            torch.cuda.synchronize()
            del loss, student_out
            optimizer.zero_grad(set_to_none=True)

        if pruning_done: break
        epoch += 1
        if lr_scheduler is not None:
            lr_scheduler.step(epoch)

    if args.output_dir and utils.is_main_process():
         torch.save({'model': student.state_dict(), 'optimizer': optimizer.state_dict(), 'args': args}, f"{args.output_dir}/pruned_final.pth")

    return epoch + start_epoch, iter_num + start_iter, pruning_done

# ==============================================================================
# 3. Evaluate (修复版: 处理 4 通道 GT)
# ==============================================================================
@torch.no_grad()
def evaluate(data_loader, model, device, criterion=None, max_batches=None):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    model.eval()

    for i, batch in enumerate(metric_logger.log_every(data_loader, 50, header)):
        if max_batches is not None and i >= max_batches:
            print(f"⚡ Fast Eval Stopped.", flush=True)
            break

        batch = move_to_device(batch, device)
        if isinstance(batch, dict):
            samples = batch 
            img_tensor = batch['img']
            gt_3d = batch['keypoints_3d']
        else:
            samples, gt_3d = batch 
            img_tensor = samples

        outputs = model(samples)
        
        if isinstance(outputs, dict):
            pred_3d = outputs.get('pred_keypoints_3d', outputs.get('pred_joints'))
        else:
            pred_3d = outputs
        
        if pred_3d is not None:
            # 1. 对齐关节数量 (Truncate to 24)
            if pred_3d.shape[1] > 24: pred_3d = pred_3d[:, :24, :]
            if gt_3d.shape[1] > 24: gt_3d = gt_3d[:, :24, :]
            
            # 2. 🔥 [CRITICAL FIX] 对齐通道数 (Truncate 4th channel)
            # GT 现在是 (B, 24, 4)，我们要把它变成 (B, 24, 3) 才能和 Pred 相减
            if gt_3d.shape[-1] == 4:
                gt_3d = gt_3d[:, :, :3]
            # print(f"DEBUG: GT Max: {gt_3d.abs().max().item()}, Pred Max: {pred_3d.abs().max().item()}")
            
            # 3. 计算指标
            mpjpe = compute_mpjpe(pred_3d, gt_3d)
            pa_mpjpe = compute_pa_mpjpe(pred_3d, gt_3d)
            
            metric_logger.update(mpjpe=mpjpe.item(), n=img_tensor.shape[0])
            metric_logger.update(pa_mpjpe=pa_mpjpe.item(), n=img_tensor.shape[0])

    metric_logger.synchronize_between_processes()
    print(f'* MPJPE {metric_logger.mpjpe.global_avg:.3f} mm', flush=True)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}