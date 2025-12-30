import torch
import torch.nn as nn
import os
from torch.utils.tensorboard import SummaryWriter
from pruning_core.pruning_engine_general import pytorch_pruning

def create_pruning_structure_vit(model, prune_qk=True, prune_v=True, prune_MLP=True, prune_head=False):
    """为 ViT backbone 打上剪枝标记"""
    prunable_count = 0
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear): continue
        should_prune = False
        
        if 'attn' in name and 'qkv' in name:
            if prune_qk or prune_v: should_prune = True
        elif 'attn' in name and 'proj' in name:
            should_prune = True
        elif 'mlp' in name and ('fc1' in name or 'fc2' in name):
            if prune_MLP: should_prune = True
        
        if not prune_head and ('head' in name or 'smpl' in name.lower() or 'decoder' in name):
            should_prune = False
            
        if should_prune:
            module.is_prunable = True
            module.pruning_dim = 0
            prunable_count += 1
            
    print(f"✅ [Structure] Marked {prunable_count} layers for pruning.")
    return prunable_count

def scan_pruning_targets(model, target_prefix="backbone."):
    """自动扫描 Linear 层并生成配置"""
    formatted_params = []
    count = 0
    print(f"🛠️  [Config] Auto-detecting targets in '{target_prefix}'...")

    for name, module in model.named_modules():
        if name.startswith(target_prefix) and isinstance(module, nn.Linear):
            layer_config = {
                "compute_criteria_from": [{"parameter": module.weight, "parameter_name": f"{name}.weight", "dim": 0, "fix": False, "type": "linear"}],
                "set_to_zero": [{"parameter": module.weight, "parameter_name": f"{name}.weight", "dim": 0, "shift": 0}]
            }
            if module.bias is not None:
                layer_config["set_to_zero"].append({"parameter": module.bias, "parameter_name": f"{name}.bias", "dim": 0, "shift": 0})
            formatted_params.append(layer_config)
            count += 1
            
    print(f"✅ [Config] Found {count} Linear layers.")
    return formatted_params

def setup_pruning_engine_wrapper(args, model, model_without_ddp, formatted_params):
    """初始化外部剪枝引擎 (已修复 AttributeError)"""
    
    # 1. 基础配置
    base_settings = {
        "pruning_momentum": 0.9,
        "prune_per_iteration": args.prune_per_iter,
        "start_pruning_after_n_iterations": 0,
        "pruning_threshold": -1.0, 
        "group_size": 16,
    }
    
    # 2. Tensorboard 初始化
    train_writer = None
    if args.output_dir:
        tb_dir = os.path.join(args.output_dir, 'tensorboard')
        os.makedirs(tb_dir, exist_ok=True)
        train_writer = SummaryWriter(log_dir=tb_dir)

    print("🚀 [Engine] Initializing PyTorch Pruning Engine...")
    
    # 3. 引擎初始化
    engine = pytorch_pruning(
        for_pruning_parameters=formatted_params,
        pruning_settings=base_settings,
        log_folder=args.output_dir,
        latency_regularization=0.0,
        latency_target=-1.0,
        latency_look_up_table=""
    )
    
    # 4. 强制参数覆盖 (✨ 修复点在这里)
    engine.prune_per_iteration = args.prune_per_iter
    engine.method = 22
    engine.train_writer = train_writer
    engine.prune_neurons_max = 0
    engine.maximum_pruning_iterations = 0
    
    # 🔥 [新增] 手动初始化计数器，解决 AttributeError
    engine.pruning_iterations_done = 0 

    # 5. Helper 初始化
    target = model_without_ddp.backbone if hasattr(model_without_ddp, 'backbone') else model_without_ddp
    engine.init_pruning_helper(target, None, skip_pass=True)
    
    return engine