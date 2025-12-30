import argparse
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path

# --- 基础库 ---
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler
import utils

# --- 业务库 ---
from datasets_3dpw import create_dataset
from hmr2.models import load_hmr2
from engine_4d import train_one_epoch, evaluate # 复用现有的训练/验证函数

# --- ✨ 新引入模块 ---
from custom_losses import GeometricConsistencyLoss, HMR2LossWrapper, HMR2DistillationLoss
from compression_setup import analyze_and_compress_hmr2 # 刚才创建的函数

def get_args_parser():
    parser = argparse.ArgumentParser('HMR2 Compressed Finetuning', add_help=False)
    
    # =====================================================
    # 1. 核心路径与系统配置
    # =====================================================
    # ⚠️ 关键：这里要填入上一阶段 (4d_humans.py) 生成的 pruned_checkpoint.pth
    parser.add_argument('--checkpoint-path', default='', type=str, required=True,
                        help='Path to the SPARSE/PRUNED HMR2 checkpoint')
    
    parser.add_argument('--output_dir', default='./output/hmr2_finetuned',
                        help='Where to save the finetuned (dense) model')
    
    parser.add_argument('--data-path', default='/home/yangz/4D-Humans/data', type=str)
    parser.add_argument('--data-set', default='3DPW', type=str)
    
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin-mem', action='store_true', default=True)

    # =====================================================
    # 2. 训练超参数 (Training Hyperparams)
    # =====================================================
    parser.add_argument('--batch-size', default=32, type=int)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--input-size', default=224, type=int)
    
    # EMA (Exponential Moving Average) - 只有微调时才需要
    parser.add_argument('--model-ema', action='store_true', default=True)
    parser.add_argument('--model-ema-decay', type=float, default=0.99996)
    parser.add_argument('--model-ema-force-cpu', action='store_true', default=False)

    # =====================================================
    # 3. 优化器与学习率 (Optimizer & Scheduler)
    # =====================================================
    parser.add_argument('--opt', default='adamw', type=str)
    parser.add_argument('--opt-eps', default=1e-8, type=float)
    parser.add_argument('--clip-grad', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    
    parser.add_argument('--sched', default='cosine', type=str)
    parser.add_argument('--lr', type=float, default=1e-4)      # 微调通常用较小LR
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)

    # =====================================================
    # 4. 蒸馏与损失系数 (Distillation & Loss)
    # =====================================================
    # alpha=0.5 表示 50% 几何Loss + 50% 老师蒸馏Loss
    parser.add_argument('--distillation-alpha', default=0.5, type=float)
    parser.add_argument('--distillation-tau', default=3.0, type=float)
    
    # 几何损失内部权重
    parser.add_argument('--kl_loss_coeff', type=float, default=1.0)
    parser.add_argument('--geo_loss_coeff', type=float, default=1.0)

    # =====================================================
    # 5. 分布式与混合精度 (DDP & AMP)
    # =====================================================
    parser.add_argument('--amp', action='store_true', default=False)
    parser.add_argument('--native-amp', action='store_true', default=False)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument('--dist_url', default='env://')

    # =====================================================
    # 6. [新增] 兼容性参数 (防止部分旧代码报错)
    # =====================================================
    parser.add_argument('--model', default='hmr2', type=str)
    parser.add_argument('--drop', type=float, default=0.0)
    parser.add_argument('--drop-path', type=float, default=0.1)
    # 如果你有 scratch 训练的需求
    parser.add_argument('--scratch', action='store_true', default=False) 
    # 如果原来的代码依赖 finetune 参数读取路径，保留它
    parser.add_argument('--finetune', default='', help='(Legacy) finetune from checkpoint')

    return parser
def main(args):
    # 1. 环境初始化
    utils.init_distributed_mode(args)
    device = torch.device(args.device)
    cudnn.benchmark = True
    if utils.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 2. 准备数据
    print(f"Loading 3D Dataset: {args.data_set}")
    dataset_train = create_dataset(args, split='train')
    dataset_val = create_dataset(args, split='test')
    
    # DataLoader
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, 
        sampler=torch.utils.data.DistributedSampler(dataset_train) if args.distributed else torch.utils.data.RandomSampler(dataset_train),
        batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, 
        sampler=torch.utils.data.DistributedSampler(dataset_val) if args.distributed else torch.utils.data.SequentialSampler(dataset_val),
        batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    # 3. 准备模型 (压缩与蒸馏)
    print(f"Loading Sparse HMR2 from: {args.checkpoint_path}")
    
    # 3.1 加载稀疏大模型 (Student)
    sparse_model, _ = load_hmr2(args.checkpoint_path)
    sparse_model.to(device)
    
    # 3.2 转换为稠密小模型 (Student)
    # 这一步把几百行逻辑压缩成了一行调用！
    student_model = analyze_and_compress_hmr2(sparse_model, args.checkpoint_path, device=device)
    
    # 3.3 加载教师模型 (Teacher - 也是原始模型，但不做压缩)
    print("Loading Teacher Model...")
    teacher_model, _ = load_hmr2(args.checkpoint_path)
    teacher_model.to(device).eval()
    for p in teacher_model.parameters(): p.requires_grad = False

    # 4. 优化器与 Loss
    optimizer = create_optimizer(args, student_model)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    # 几何 Loss
    geo_criterion = GeometricConsistencyLoss(
        mpjpe_coeff=1.0, bone_coeff=0.5, twist_coeff=0.05
    ).to(device)
    
    # 包装 Loss (Loss Wrapper + Distillation)
    # 先把 HMR2 原始 Loss 和 Geo Loss 包起来
    base_wrapper = HMR2LossWrapper(student_model, geo_criterion)
    # 再包一层蒸馏
    criterion = HMR2DistillationLoss(
        base_wrapper, 
        teacher_model, 
        alpha=args.distillation_alpha
    )

    # 5. 训练循环
    print(f"🚀 Start Finetuning for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        if args.distributed: data_loader_train.sampler.set_epoch(epoch)
        
        train_stats = train_one_epoch(
            model=student_model,
            teacher_model=teacher_model, # engine 可能会用到
            criterion=criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=None, # 如果用 native amp 需要加
            pruning_engine=None # 微调不需要剪枝引擎
        )
        
        lr_scheduler.step(epoch)
        
        # 验证
        val_stats = evaluate(data_loader_val, student_model, device, base_wrapper) # 验证时只看基础 Loss
        print(f"Epoch {epoch}: Val MPJPE: {val_stats.get('mpjpe', 'N/A'):.2f}")
        
        # 保存
        if args.output_dir:
            utils.save_on_master({
                'model': student_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'args': args
            }, Path(args.output_dir) / 'ft_checkpoint.pth')

if __name__ == '__main__':
    parser = argparse.ArgumentParser('HMR2 Finetuning', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)