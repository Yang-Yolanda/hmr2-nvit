import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path
import torch.distributed as dist

# --- 基础库 ---
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler
import utils 

# --- 业务库 ---
from datasets_3dpw import create_dataset
from hmr2.models import load_hmr2
# 引入修复后的 engine
from engine_4d import prune_with_Taylor, evaluate 

# --- ✨ 新引入的模块 ---
from custom_losses import GeometricConsistencyLoss, HMR2LossWrapper
from pruning_setup import create_pruning_structure_vit, scan_pruning_targets, setup_pruning_engine_wrapper

def get_args_parser():
    parser = argparse.ArgumentParser('4D Humans Pruning Script', add_help=False)

    # 1. System & DDP
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.set_defaults(pin_mem=True)
    
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument('--sync_bn', action='store_true')
    parser.set_defaults(sync_bn=True)

    # 2. Data & Paths
    parser.add_argument('--data-path', type=str, default='/home/yangz/4D-Humans/data')
    parser.add_argument('--data_set', type=str, default='3DPW')
    parser.add_argument('--output_dir', type=str, default='./output/hmr2_ddp_v1')

    # 3. Model
    parser.add_argument('--model', default='hmr2_vit_transformer', type=str)
    parser.add_argument('--checkpoint_path', type=str, 
                        default="/home/yangz/.cache/4DHumans/logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt")

    # 4. Training
    parser.add_argument('--batch-size', default=1, type=int)
    parser.add_argument('--epochs', default=5, type=int)
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--clip-grad', type=float, default=None)
    parser.add_argument('--opt', default='adamw')
    parser.add_argument('--lr', type=float, default=1e-5) 
    parser.add_argument('--weight-decay', type=float, default=0.05)
    
    parser.add_argument('--sched', default='cosine')
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=0)
    parser.add_argument('--warmup-lr', type=float, default=1e-6)

    # 5. Pruning Config
    parser.add_argument("--pruning_config", type=str, default="/home/yangz/NViT-master/nvit/configs/hmr2_pruning.json")
    parser.add_argument('--prune_dict', type=str, default='{"Global": 0.2}')
    parser.add_argument('--interval_prune', nargs='+', type=int, default=[10])
    parser.add_argument('--prune_per_iter', default=256, type=int)
    
    # Loss Coefficients
    parser.add_argument('--kl_loss_coeff', default=0.0, type=float, help="Distillation Loss Coeff")
    parser.add_argument('--original_loss_coeff', default=1.0, type=float, help="HMR2 Loss Coeff")

    # 🔥 Safety / Exit Strategy
    parser.add_argument('--perf_tolerance', default=0.10, type=float, help='Allow MPJPE to degrade by 10% before stopping')

    parser.add_argument("--pruning", action='store_true')
    parser.add_argument("--prune_train", action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')

    parser.set_defaults(pruning=True, prune_train=True, amp=True)

    return parser

def hmr2_collate_fn(batch):
    if not batch: return {}
    batched = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]
        batched[key] = torch.stack(values, dim=0) if isinstance(values[0], torch.Tensor) else values
    return batched

def load_student_model(args):
    if utils.is_main_process():
        print(f"Loading HMR2 model from: {args.checkpoint_path}")
    model, _ = load_hmr2(args.checkpoint_path)

    # Gradient Checkpointing Monkey Patch
    try:
        import torch.utils.checkpoint
        def make_checkpointed_forward(original_forward):
            def forward(*args, **kwargs):
                if torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(
                        original_forward, *args, use_reentrant=False, **kwargs
                    )
                else:
                    return original_forward(*args, **kwargs)
            return forward

        backbone = getattr(model, 'backbone', None)
        blocks = getattr(backbone, 'blocks', None)
        
        if blocks is not None and len(blocks) > 0:
            count = 0
            for i, block in enumerate(blocks):
                block.forward = make_checkpointed_forward(block.forward)
                count += 1
            if utils.is_main_process():
                print(f"✅ Monkey-patched {count} Transformer Blocks with Checkpointing!")
    except Exception as e:
        if utils.is_main_process():
            print(f"❌ Checkpoint injection failed: {e}")

    return model

# ==============================================================================
# Main Loop
# ==============================================================================
def main(args):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    if args.output_dir and utils.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # --- 1. Data ---
    if utils.is_main_process():
        print(f"Loading Dataset: {args.data_set}")
        
    dataset_train = create_dataset(args, split='train')
    dataset_val = create_dataset(args, split='test')
    
    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False
        )
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size, num_workers=args.num_workers, 
        pin_memory=args.pin_mem, collate_fn=hmr2_collate_fn, drop_last=True
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size, num_workers=args.num_workers, 
        pin_memory=args.pin_mem, collate_fn=hmr2_collate_fn, drop_last=False
    )
    
    args.iters_per_epoch = len(data_loader_train)

    # --- 2. Model ---
    if utils.is_main_process():
        print("Creating Models...")
        
    student_model = load_student_model(args)
    student_model.to(device)
    
    teacher_model = load_student_model(args)
    teacher_model.to('cpu') 
    teacher_model.eval()
    for p in teacher_model.parameters(): p.requires_grad = False
    
    model_without_ddp = student_model

    if args.distributed:
        if args.sync_bn:
            student_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student_model)
        
        # HMR2 uses complex outputs, ensure unused parameters are found
        student_model = torch.nn.parallel.DistributedDataParallel(
            student_model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = student_model.module

    optimizer = create_optimizer(args, model_without_ddp)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    loss_scaler = utils.NativeScaler()

    # --- 3. Loss Setup (FIXED) ---
    geo_criterion = GeometricConsistencyLoss().to(device)
    
    # 🔥 HMR2 Wrapper 是主 Loss，它包含了 2D/3D Keypoints loss, SMPL params loss 等
    # 它期望的输入是 (batch, output)
    hmr_loss_wrapper = HMR2LossWrapper(student_model, geo_criterion)

    # --- 4. Pruning Setup ---
    if utils.is_main_process():
        print("..............INITIALIZE PRUNING..............")
        
    target_module = model_without_ddp.backbone if hasattr(model_without_ddp, 'backbone') else model_without_ddp
    
    create_pruning_structure_vit(target_module, prune_qk=True, prune_v=True, prune_MLP=True, prune_head=False)
    
    formatted_params = scan_pruning_targets(model_without_ddp, target_prefix="backbone.")
    pruning_engine = setup_pruning_engine_wrapper(args, student_model, model_without_ddp, formatted_params)

    # --- 5. Training Loop ---
    if args.pruning:
        prune_dict = json.loads(args.prune_dict)
        total_epoch = 0
        idx = 0
        base_mpjpe = None 
        
        for key, target_sparsity in prune_dict.items():
            frequency = args.interval_prune[min(idx, len(args.interval_prune)-1)]
            idx += 1
            
            if utils.is_main_process():
                print(f"\n⚡ Start pruning phase: {key}, Target: {target_sparsity}, Freq: {frequency}")
            
            if args.distributed:
                data_loader_train.sampler.set_epoch(total_epoch)

            epoch, _, _ = prune_with_Taylor(
                args, 
                start_epoch=total_epoch, 
                start_iter=0, 
                data_loader=data_loader_train, 
                student=student_model, 
                teacher=teacher_model, 
                pruning_engine=pruning_engine, 
                optimizer_gates_lr=0.0, 
                interval_prune=frequency, 
                gate_loss_coeff=0.0, 
                main_loss_coeff=args.kl_loss_coeff, 
                prune_neurons_max=target_sparsity, 
                optimizer=optimizer, 
                lr_scheduler=lr_scheduler, 
                loss_scaler=loss_scaler, 
                bs=args.batch_size,
                
                # 🔥 [CRITICAL FIX] 正确绑定 Loss
                criterion=None,                   # 本次不计算蒸馏 Loss (或者设为 nn.MSELoss())
                orig_criterion=hmr_loss_wrapper,  # 主 Loss
                
                amp_enable=args.amp, 
                prune_per_iteration=args.prune_per_iter, 
                original_loss_coeff=args.original_loss_coeff,
                
                # --- Safety Parameters ---
                val_loader=data_loader_val,
                perf_tolerance=args.perf_tolerance,
                base_mpjpe=base_mpjpe,
                safety_check_batches=500  # 快速验证 500 个 batch
            )
            total_epoch += epoch
            
            # Phase completion evaluation
            if utils.is_main_process():
                print("🔍 Phase complete. Saving...")
            
            if args.output_dir:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': total_epoch,
                    'args': args,
                }, Path(args.output_dir) / f'checkpoint_sparsity_{key}.pth')
            
            if args.distributed:
                dist.barrier()

if __name__ == '__main__':
    parser = argparse.ArgumentParser('4D Humans Pruning', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)