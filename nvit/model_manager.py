#!/usr/bin/env python3
"""
模型管理模块 - 简化版
目标：基于配置文件加载模型，不再需要 rebuild 逻辑
"""

import torch
import torch.nn as nn
import os
from typing import Dict, Any, Optional, List
from pathlib import Path
import warnings

class ModelManager:
    def __init__(self, config: dict):
        """初始化模型管理器"""
        self.current_dir = Path(__file__).parent
        project_dir = self.current_dir.parent.parent
        
        # 设置路径
        import sys
        sys.path.append(str(project_dir))
        sys.path.append(str(project_dir.joinpath('PHALP-master')))
        sys.path.append(str(project_dir.joinpath('detectron2')))
        sys.path.append(str(project_dir.joinpath('hmr2')))

        from hmr2.configs import CACHE_DIR_4DHUMANS
        DEFAULT_CHECKPOINT = f'{CACHE_DIR_4DHUMANS}/logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt'

        self.model_path = config.get('model_path', DEFAULT_CHECKPOINT)
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        self.config = {
            'device': self.device,
            'model_path': self.model_path,
            'model_name': 'baseline',
            'save_json': str(self.current_dir.joinpath('quantizers/result_json.json')),
            'inference_mode': True,
            'use_amp': False,
            'amp_dtype': 'fp32',
            'activation_to_cpu': True,
            'activation_cast_fp16': True,
            'clear_cache_every': 0,
            'is_pruned': False
        }
        self.config.update(config)
        
        self.model = None
        self.model_cfg = None
        self.detector = None
        self.enable_detector = config.get('enable_detector', True)
        self.quantized_model = None
        self.hooks = []
        self.activations = {}


        print(f"✅ 模型管理器初始化完成 - 路径: {self.model_path}, 设备: {self.device}")
    
    def _setup_paths(self):
        """设置Python路径"""
        base_dir = Path('/home/yangz/4D-Humans')
        
        try:
            from hmr2.configs import CACHE_DIR_4DHUMANS
            default_ckpt = Path(CACHE_DIR_4DHUMANS) / 'logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt'
        except Exception:
            default_ckpt = base_dir / 'hmr2/checkpoints/epoch=35-step=1000000.ckpt'
        
        self.model_cfg_path = str(default_ckpt.parent.parent / 'model_config.yaml')
        self.save_path = str(default_ckpt.parent)
        from hmr2.models import load_hmr2
        from hmr2.models.hmr2 import HMR2
        from hmr2.configs import get_config

                                # 方法2：跳过版本检查
        self.model_cfg = get_config(self.model_cfg_path)
        
        if (self.model_cfg.MODEL.BACKBONE.TYPE == 'vit') and ('BBOX_SHAPE' not in self.model_cfg.MODEL):
            self.model_cfg.defrost()
            assert self.model_cfg.MODEL.IMAGE_SIZE == 256
            self.model_cfg.MODEL.BBOX_SHAPE = [192, 256]
            self.model_cfg.freeze()

    def load_model(self, checkpoint_path: str = None, config_path: str = None):
        """
        🔧 简化版加载：配置文件 + 权重
        
        流程：
        1. 自动查找或使用指定的配置文件
        2. 用配置文件构建模型（维度已经正确）
        3. 加载权重（直接匹配）
        
        Args:
            checkpoint_path: 权重文件路径（.pth / .ckpt）
            config_path: 配置文件路径（.yaml，可选）
        """
        from hmr2.models import load_hmr2
        from hmr2.models.hmr2 import HMR2
        from hmr2.configs import get_config
        self._setup_paths()
        
        if checkpoint_path is None:
            checkpoint_path = self.model_path
        
        print(f"📂 加载模型: {checkpoint_path}")
        
        # 检查模型文件是否存在
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")
        
        if self.enable_detector:
            self._setup_detector()
        
        if self.config['is_pruned']:
            self.model = self._load_pruned_hmr2(checkpoint_path)
        else:
            self.model = self._load_original_hmr2(checkpoint_path)

        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ 模型加载完成 - 设备: {self.device}")
        return self.model

    def _load_original_hmr2(self, checkpoint_path: str):
        """
        原有的加载逻辑（未剪枝模型）
        """        
        from hmr2.models import load_hmr2
        from hmr2.models.hmr2 import HMR2
        from hmr2.configs import get_config
        try:
            # 方法1：标准加载
            model, model_cfg = load_hmr2(checkpoint_path)
            self.model_cfg = model_cfg
            return model
        except Exception as e:
            try:
                # 方法2：跳过版本检查
                self.model_cfg = get_config(self.model_cfg_path)
                
                if (self.model_cfg.MODEL.BACKBONE.TYPE == 'vit') and ('BBOX_SHAPE' not in self.model_cfg.MODEL):
                    self.model_cfg.defrost()
                    assert self.model_cfg.MODEL.IMAGE_SIZE == 256
                    self.model_cfg.MODEL.BBOX_SHAPE = [192, 256]
                    self.model_cfg.freeze()
                
                model = HMR2.load_from_checkpoint(
                    checkpoint_path,
                    strict=False,
                    map_location='cpu',
                    cfg=self.model_cfg,
                    init_renderer=False,
                )
                print('   使用方法2加载')
                return model
            except Exception as e2:
                try:
                    # 方法3：手动加载
                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    model = HMR2(self.model_cfg, init_renderer=False)
                    model.load_state_dict(checkpoint['state_dict'], strict=False)
                    print('   使用方法3加载')
                    return model
                except Exception as e3:
                    raise RuntimeError(f"所有加载方法都失败: {e3}")
    
    def _load_pruned_hmr2(self, checkpoint_path: str):
        """加载剪枝模型（自动调整结构）"""
        from hmr2.models import load_hmr2
        from hmr2.models.hmr2 import HMR2
        from hmr2.configs import get_config
        # 1. 加载 checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 2. 加载原始模型
        model, _ = load_hmr2(checkpoint['original_model_path'])
        
        # 3. 🔥 根据 pruned_structure 调整所有层
        pruned_structure = checkpoint['pruned_structure']
        blocks_info = pruned_structure['backbone']['blocks']
        print(pruned_structure)
        
        for i, block_info in enumerate(blocks_info):
            block = model.backbone.blocks[i]
            mlp_info = block_info['mlp']
            
            # 创建新层
            block.mlp.fc1 = nn.Linear(
                mlp_info['in_features'],
                mlp_info['hidden_features'],
                bias=True
            )
            block.mlp.fc2 = nn.Linear(
                mlp_info['hidden_features'],
                mlp_info['out_features'],
                bias=True
            )
        
        # 4. 加载权重
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        
        return model

    def _adjust_backbone_structure(self, model, backbone_structure: Dict):
        """调整 Backbone 结构"""
        
        if 'num_blocks' not in backbone_structure:
            print(f"   ⚠️  没有 num_blocks 信息，跳过调整")
            return
        
        num_blocks = backbone_structure['num_blocks']
        blocks_info = backbone_structure.get('blocks', [])
        
        print(f"   📋 Backbone:")
        print(f"      块数: {num_blocks}")
        
        if not blocks_info:
            print(f"      ⚠️  没有 blocks 详细信息")
            return
        
        # 🔥 调整每个 block
        for i, block_info in enumerate(blocks_info):
            if i >= len(model.backbone.blocks):
                print(f"      ⚠️  Block {i} 不存在，跳过")
                continue
            
            block = model.backbone.blocks[i]
            
            # 调整 MLP
            if 'mlp' in block_info:
                mlp_info = block_info['mlp']
                self._adjust_mlp(block.mlp, mlp_info, i)
            
            # 调整 Attention（如果有剪枝）
            if 'attn' in block_info:
                attn_info = block_info['attn']
                self._adjust_attention(block.attn, attn_info, i)
                
                # 同时调整 LayerNorm
                embed_dim = attn_info['embed_dim']
                if hasattr(block, 'norm1'):
                    self._adjust_layernorm(block, 'norm1', embed_dim, i)
                if hasattr(block, 'norm2'):
                    self._adjust_layernorm(block, 'norm2', embed_dim, i)
        
        print(f"      ✅ Backbone 调整完成")

    def _adjust_mlp(self, mlp: nn.Module, mlp_info: Dict, block_idx: int):
        """调整 MLP 层"""
        in_features = mlp_info['in_features']
        hidden_features = mlp_info['hidden_features']
        out_features = mlp_info['out_features']
        
        # 获取设备和数据类型
        device = mlp.fc1.weight.device
        dtype = mlp.fc1.weight.dtype
        
        # 检查是否需要调整
        if (mlp.fc1.in_features == in_features and 
            mlp.fc1.out_features == hidden_features and
            mlp.fc2.out_features == out_features):
            # 结构已经正确，不需要调整
            return
        
        # 创建新的 fc1
        new_fc1 = nn.Linear(
            in_features,
            hidden_features,
            bias=mlp.fc1.bias is not None
        ).to(device=device, dtype=dtype)
        
        # 创建新的 fc2
        new_fc2 = nn.Linear(
            hidden_features,
            out_features,
            bias=mlp.fc2.bias is not None
        ).to(device=device, dtype=dtype)
        
        # 替换
        mlp.fc1 = new_fc1
        mlp.fc2 = new_fc2
        
        if block_idx == 0:
            print(f"      Block 0 MLP: {in_features} → {hidden_features} → {out_features}")

    def _adjust_attention(self, attn: nn.Module, attn_info: Dict, block_idx: int):
        """调整 Attention 层"""
        embed_dim = attn_info['embed_dim']
        qkv_out = attn_info.get('qkv_out', embed_dim * 3)
        num_heads = attn_info.get('num_heads', attn.num_heads)
        
        # 获取设备和数据类型
        device = attn.qkv.weight.device
        dtype = attn.qkv.weight.dtype
        
        # 检查是否需要调整
        if (attn.qkv.in_features == embed_dim and 
            attn.qkv.out_features == qkv_out and
            attn.proj.in_features == embed_dim and
            attn.proj.out_features == embed_dim):
            # 结构已经正确
            return
        
        # 创建新的 QKV
        new_qkv = nn.Linear(
            embed_dim,
            qkv_out,
            bias=attn.qkv.bias is not None
        ).to(device=device, dtype=dtype)
        
        # 创建新的 Projection
        new_proj = nn.Linear(
            embed_dim,
            embed_dim,
            bias=attn.proj.bias is not None
        ).to(device=device, dtype=dtype)
        
        # 替换
        attn.qkv = new_qkv
        attn.proj = new_proj
        
        # 🔥 更新 num_heads（如果需要）
        if hasattr(attn, 'num_heads'):
            attn.num_heads = num_heads
        
        # 🔥 更新 head_dim
        if hasattr(attn, 'head_dim'):
            attn.head_dim = embed_dim // num_heads
        
        if block_idx == 0:
            print(f"      Block 0 Attention: embed_dim={embed_dim}, num_heads={num_heads}")

    def _adjust_layernorm(self, block: nn.Module, norm_name: str, 
                        normalized_shape: int, block_idx: int):
        """调整 LayerNorm"""
        if not hasattr(block, norm_name):
            return
        
        norm = getattr(block, norm_name)
        
        if not isinstance(norm, nn.LayerNorm):
            return
        
        # 检查是否需要调整
        if norm.normalized_shape[0] == normalized_shape:
            return
        
        # 获取设备和数据类型
        device = norm.weight.device
        dtype = norm.weight.dtype
        
        # 创建新的 LayerNorm
        new_norm = nn.LayerNorm(normalized_shape).to(device=device, dtype=dtype)
        
        # 替换
        setattr(block, norm_name, new_norm)

    def _adjust_head_structure(self, model, head_structure: Dict):
        """调整 Head 结构"""
        
        if 'num_layers' not in head_structure:
            print(f"   ⚠️  没有 num_layers 信息，跳过 Head 调整")
            return
        
        num_layers = head_structure['num_layers']
        
        print(f"   📋 Head:")
        print(f"      Transformer 层数: {num_layers}")
        
        # 🔥 裁剪 Transformer 层
        try:
            if hasattr(model, 'smpl_head'):
                if hasattr(model.smpl_head, 'transformer'):
                    if hasattr(model.smpl_head.transformer, 'transformer'):
                        current_layers = len(model.smpl_head.transformer.transformer.layers)
                        
                        if num_layers < current_layers:
                            model.smpl_head.transformer.transformer.layers = \
                                model.smpl_head.transformer.transformer.layers[:num_layers]
                            print(f"      ✅ Transformer 层裁剪: {current_layers} → {num_layers}")
                        else:
                            print(f"      ℹ️  Transformer 层数已经是 {num_layers}")
            
        except Exception as e:
            print(f"      ⚠️  调整 Head 失败: {e}")
        
        print(f"      ✅ Head 调整完成")

    def _load_weights(self, model, checkpoint_path: str):
        """
        🆕 加载权重到模型
        
        Args:
            model: 已构建的模型
            checkpoint_path: 权重文件路径
        """
        warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_lightning")
        warnings.filterwarnings("ignore", category=FutureWarning, module="pytorch_lightning")
        
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 提取 state_dict
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # 加载权重
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        # 🔹 报告加载结果
        if not missing_keys and not unexpected_keys:
            print(f"   ✅ 权重完美匹配！")
        else:
            if missing_keys:
                print(f"   ⚠️  缺失的键: {len(missing_keys)} 个")
                if len(missing_keys) <= 5:
                    for key in missing_keys:
                        print(f"      - {key}")
                else:
                    print(f"      - {missing_keys[0]}")
                    print(f"      - ...")
                    print(f"      - {missing_keys[-1]}")
            
            if unexpected_keys:
                print(f"   ⚠️  多余的键: {len(unexpected_keys)} 个")
                if len(unexpected_keys) <= 5:
                    for key in unexpected_keys:
                        print(f"      - {key}")
                else:
                    print(f"      - {unexpected_keys[0]}")
                    print(f"      - ...")
                    print(f"      - {unexpected_keys[-1]}")
        
        # 🔹 显示剪枝信息（如果有）
        if checkpoint.get('is_pruned', False):
            print(f"   ℹ️ 剪枝模型统计:")
            print(f"      剪枝层数: {len(checkpoint.get('pruned_structure', {}))} 个")
            
            block_dims = checkpoint.get('block_embed_dims', {})
            if block_dims:
                unique_dims = set(block_dims.values())
                if len(unique_dims) == 1:
                    print(f"      所有 block 维度: {list(unique_dims)[0]}")
                else:
                    print(f"      block 维度分布: {sorted(unique_dims)}")

    def _setup_detector(self, detector='vitdet'):
        """初始化检测器"""
        from hmr2.utils.utils_detectron2 import DefaultPredictor_Lazy
        
        if detector == 'vitdet':
            from detectron2.config import LazyConfig
            import hmr2
            
            cfg_path = Path(hmr2.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
            detectron2_cfg = LazyConfig.load(str(cfg_path))
            detectron2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
            
            for i in range(3):
                detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
            
            self.detector = DefaultPredictor_Lazy(detectron2_cfg)

    def _register_hooks(self):
        """注册Hook收集激活值"""
        self.hooks = []
        self.activations = {}
        
        def hook_fn(module, input, output, name):
            x = input[0].detach()
            try:
                if self.config.get('activation_cast_fp16', True):
                    x = x.half()
                if self.config.get('activation_to_cpu', True):
                    x = x.to('cpu', non_blocking=True)
            except Exception:
                pass
            
            if name not in self.activations:
                self.activations[name] = []
            self.activations[name].append(x)
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hook = module.register_forward_hook(
                    lambda m, i, o, n=name: hook_fn(m, i, o, n)
                )
                self.hooks.append(hook)

    def _remove_hooks(self):
        """移除Hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        try:
            self.activations.clear()
        except Exception:
            pass

    def cleanup_memory(self):
        """显存/内存清理"""
        import gc
        self._remove_hooks()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def get_model(self):
        """获取模型"""
        if self.model is None:
            print("⚠️  警告: 模型未加载，正在加载...")
            self.load_model()
        return self.model

    def get_model_size(self, model=None):
        """计算模型大小（MB）"""
        if model is None:
            model = self.quantized_model if self.quantized_model is not None else self.model
        
        num_params = sum(p.numel() for p in model.parameters())
        
        if self.config['model_name'] != 'baseline':
            size_mb = num_params / 1024 / 1024  # INT8
        else:
            size_mb = num_params * 4 / 1024 / 1024  # FP32
        
        return size_mb

    def predict(self, samples, benchmarker=True):
        """模型推理"""
        
        import cv2
        from hmr2.datasets.vitdet_dataset import ViTDetDataset
        from hmr2.utils import recursive_to
        import numpy as np
        import time
        import json
        from scipy.spatial import procrustes
        
        start = time.time()
        statics = np.zeros((3 * len(samples), 2), dtype=float)
        i = 0
        
        use_inference_mode = bool(self.config.get('inference_mode', True))
        infer_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        
        with infer_ctx():
            sample_cnt = 0
            for sample in samples:
                i += 1
                try:
                    img_path = Path(sample['image_path'])
                except Exception as e:
                    print(f'出错啦{e}')
                    continue
                
                if not img_path.exists() or img_path.stat().st_size == 0:
                    continue
                
                img_cv2 = cv2.imread(str(sample['image_path']))
                frame_idx = sample['frame_idx']
                
                try:
                    # 检测人体
                    det_out = self.detector(img_cv2)
                    det_instances = det_out['instances']
                    valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
                    boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()

                    # 运行 HMR2
                    dataset = ViTDetDataset(self.model_cfg, img_cv2, boxes)
                    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

                    for batch in dataloader:
                        batch = recursive_to(batch, self.device)
                        out = self.model(batch)
                except Exception as e:
                    print(f'出错啦{e}')
                    continue
                
                if benchmarker:
                    all_pred_3d_joints = np.array(out['pred_keypoints_3d'][:, :24, :].cpu().numpy())
                    x = all_pred_3d_joints[:, 0, 0]
                    sorted_indices = np.argsort(x)
                    all_pred_3d_joints = all_pred_3d_joints[sorted_indices]

                    npz_path = sample['npz_path']
                    data = np.load(npz_path)
                    
                    try:
                        gt_joints_72 = data['jointPositions'][:, frame_idx]
                        gt_joints = gt_joints_72.reshape(-1, 24, 3).astype(np.float32)
                        x = gt_joints[:, 0, 0]
                        sorted_indices = np.argsort(x)
                        gt_joints = gt_joints[sorted_indices]
                    except Exception as e:
                        print(f'三维坐标出错了{e}')
                        continue
                    
                    try:
                        for num_person in range(len(gt_joints)):
                            _all_pred_3d_joints = all_pred_3d_joints[num_person, :, :]
                            _gt_joints = gt_joints[num_person, :, :]
                            
                            errors = np.sqrt(np.sum((_all_pred_3d_joints - _gt_joints) ** 2, axis=1))
                            mpjpe = np.mean(errors)
                            
                            _, aligned_pred, disparity = procrustes(_gt_joints, _all_pred_3d_joints)
                            errors = np.sqrt(np.sum((aligned_pred - _gt_joints) ** 2, axis=1))
                            pa_mpjpe = np.mean(errors)
                            
                            statics[i] = [mpjpe, pa_mpjpe]
                    except Exception as e:
                        print(f'三维坐标出错了{e}')
                        continue

                sample_cnt += 1
                clear_every = int(self.config.get('clear_cache_every', 0) or 0)
                if clear_every > 0 and (sample_cnt % clear_every == 0) and torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                
                try:
                    del out, batch, dataset, dataloader, det_out
                except Exception:
                    pass

        if benchmarker:
            result_dict = {}
            mask1 = np.any(statics != 0, axis=1)
            statics = statics[mask1]
            
            end = time.time()
            avg = (end - start) / len(samples)
            mean_mpjpe, mean_pajpe = np.mean(statics, axis=0)

            self.quantized_model_size = self.get_model_size()

            result_dict[self.config['model_name']] = {
                'model_size': self.quantized_model_size,
                'time': avg,
                'mean_mpjpe': mean_mpjpe,
                'mean_pajpe': mean_pajpe
            }

            with open(self.config['save_json'], 'a+') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
                print('✅ 结果已保存到:', self.config['save_json'])
            
            return result_dict

    def save_model(self, save_path: str, is_pruned: bool = False, 
                   pruned_structure: Dict = None, 
                   block_embed_dims: Dict = None):
        """
        保存模型
        
        Args:
            save_path: 保存路径
            is_pruned: 是否是剪枝模型
            pruned_structure: 剪枝结构配置
            block_embed_dims: 每个 block 的 embed_dim
        """
        save_path = Path(self.save_path) / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            model_to_save = self.quantized_model if self.quantized_model is not None else self.model
            model_to_save.cpu()
            model_to_save.eval()
            
            import pytorch_lightning as pl
            
            checkpoint = {
                'state_dict': model_to_save.state_dict(),
                'pytorch-lightning_version': pl.__version__,
                'hyper_parameters': getattr(self, 'model_cfg', {}),
                'epoch': 0,
                'global_step': 0,
                'model_cfg': getattr(self, 'model_cfg', None),
            }
            
            if is_pruned:
                if pruned_structure is None:
                    raise ValueError("剪枝模型必须提供 pruned_structure")
                
                checkpoint['is_pruned'] = True
                checkpoint['pruned_structure'] = pruned_structure
                checkpoint['block_embed_dims'] = block_embed_dims
                
                print(f"   💾 保存剪枝模型（包含结构配置）")
                if block_embed_dims:
                    print(f"      Block 维度: {len(block_embed_dims)} 个")
            else:
                checkpoint['is_pruned'] = False
                print(f"   💾 保存普通模型")
            
            torch.save(checkpoint, save_path)
            print(f"   保存到: {save_path}")
            print(f"   🎉 模型保存完成！")
            
            return save_path
            
        except Exception as e:
            print(f'❌ 保存失败: {e}')
            raise

    def export_qdq_onnx_from_awq(self, output_path: str, quant_params_path: str = None):
        """
        从 AWQ 量化模型直接导出 QDQ ONNX
        不需要校准数据集！
        
        Args:
            output_path: 输出 ONNX 路径
            quant_params_path: 量化参数 JSON 路径（可选）
        """
        import torch.onnx
        import onnx
        from pathlib import Path
        
        if self.quantized_model is None:
            self.quantized_model = self.model
            # raise RuntimeError("请先运行 AWQ 量化")
        
        # 如果没有提供量化参数，从模型中提取
        if quant_params_path is None:
            quant_params = self._extract_quant_params_from_model()
        else:
            with open(quant_params_path, 'r') as f:
                quant_params = json.load(f)
        
        # # 🔹 关键修改：创建包装模型，接受 Tensor 而非 Dict
        # class HMR2Wrapper(nn.Module):
        #     """包装 HMR2 模型，使其接受 Tensor 输入"""
        #     def __init__(self, hmr2_model):
        #         super().__init__()
        #         self.model = hmr2_model
            
        #     def forward(self, img):
        #         """
        #         Args:
        #             img: Tensor [batch_size, 3, 256, 192]
        #         Returns:
        #             输出结果
        #         """
        #         # 构造 HMR2 期望的输入格式
        #         batch = {'img': img}
        #         return self.model.forward_step(batch, train=False)
        
        # # 包装模型
        # wrapped_model = HMR2Wrapper(self.quantized_model).cpu().eval()
        
            # 🔹 关键修改：创建 TensorRT 友好的包装器
        class HMR2WrapperForTensorRT(nn.Module):
            """
            TensorRT 友好的 HMR2 包装器
            
            特点：
            1. 输入：Tensor [B, 3, H, W]
            2. 输出：Tuple[Tensor, Tensor, Tensor]（而不是字典）
            3. 移除不必要的后处理
            """
            
            def __init__(self, hmr2_model):
                super().__init__()
                self.model = hmr2_model
            
            def forward(self, img):
                """
                Args:
                    img: [B, 3, 256, 192] Tensor
                
                Returns:
                    Tuple[Tensor, Tensor, Tensor]:
                        - pred_keypoints_3d: [B, 24, 3]
                        - pred_vertices: [B, 6890, 3]
                        - pred_cam: [B, 3]
                """
                # 🔑 构造 HMR2 期望的输入格式
                batch = {
                    'img': img,
                    # 'img_size': torch.tensor([[256, 192]] * img.shape[0], 
                    #                         device=img.device, dtype=torch.float32)
                }
                
                # 调用模型
                try:
                    # 尝试使用 forward_step
                    output = self.model.forward_step(batch, train=False)
                except:
                    # 如果失败，直接调用 forward
                    output = self.model(batch)
                
                # 🔑 提取关键输出并转换为 Tuple
                pred_keypoints_3d = output['pred_keypoints_3d'][:, :24, :]  # 只取前 24 个关节
                pred_vertices = output['pred_vertices']
                pred_cam = output['pred_cam']
                
                # 🔑 确保输出是连续的（TensorRT 要求）
                pred_keypoints_3d = pred_keypoints_3d.contiguous()
                pred_vertices = pred_vertices.contiguous()
                pred_cam = pred_cam.contiguous()
                
                return pred_keypoints_3d, pred_vertices, pred_cam
        
        # 包装模型
        wrapped_model = HMR2WrapperForTensorRT(self.quantized_model).cpu().eval()
        # 创建输入
        dummy_input = torch.randn(1, 3, 256, 256, dtype=torch.float32)
        
        temp_onnx = str(Path(output_path).with_suffix('.temp.onnx'))
        
        print(f"   导出基础 ONNX...")
        
        try:
            torch.onnx.export(
                wrapped_model,           # 🔹 使用包装后的模型
                dummy_input,             # 🔹 直接传入 Tensor
                temp_onnx,
                export_params=True, 
                opset_version=13,
                do_constant_folding=True,
                input_names=['input'],   # 输入名称
                output_names=['output'], # 输出名称（可能需要调整）
                dynamic_axes={
                    'input': {0: 'batch_size'}, 
                    'output': {0: 'batch_size'}
                },
                verbose=False
            )
            
            print(f"✅ 基础 ONNX 已导出: {temp_onnx}")

            # 5. 自检：确认 Base ONNX 正常
            model_check = onnx.load(temp_onnx)
            if len(model_check.graph.output) == 0:
                raise RuntimeError("Base ONNX 依然没有输出。需检查 HMR2AnchorWrapper。")
            print(f"   自检通过: Base ONNX 包含 {len(model_check.graph.output)} 个输出。")
            
        except Exception as e:
            print(f"❌ ONNX 导出失败: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # 插入 QDQ 节点
        print(f"   插入 QDQ 节点...")
        self._insert_qdq_nodes_inplace(temp_onnx, output_path, quant_params)
        
        # 7. 再次自检：确认 QDQ 插入后输出还在
        final_check = onnx.load(output_path)
        if len(final_check.graph.output) == 0:
            print("❌ 警告: _insert_qdq_nodes_inplace 弄丢了输出节点！")
        else:
            print(f"   最终自检通过: ONNX 包含 {len(final_check.graph.output)} 个输出。")

        # 删除临时文件
        Path(temp_onnx).unlink()
        
        print(f"✅ QDQ ONNX 已保存: {output_path}")
        return output_path

    def _extract_quant_params_from_model(self) -> Dict:
        """从量化模型中提取量化参数"""
        quant_params = {}
        
        for name, module in self.quantized_model.named_modules():
            if not getattr(module, 'is_quantized', False):
                continue
            
            params = {'module_type': type(module).__name__}
            
            # 提取所有量化参数
            for attr in ['weight_scale', 'weight_scales', 'weight_zero_point',
                        'activation_scale', 'activation_zero_point', 'activation_abs_max']:
                if hasattr(module, attr):
                    val = getattr(module, attr)
                    if isinstance(val, torch.Tensor):
                        if val.numel() == 1:
                            params[attr] = float(val.item())
                        else:
                            params[attr] = val.cpu().tolist()
                    else:
                        params[attr] = val
            
            quant_params[name] = params
        
        return quant_params

    # def _insert_qdq_nodes_inplace(self, input_onnx: str, output_onnx: str, quant_params: Dict):
    #     """
    #     在 ONNX 模型中插入 QDQ 节点
        
    #     核心：使用 AWQ 已经计算好的 scale/zero_point
    #     """
    #     import onnx
    #     from onnx import helper, numpy_helper
    #     import numpy as np
        
    #     model = onnx.load(input_onnx)
    #     graph = model.graph
        
    #     new_nodes = []
    #     new_initializers = list(graph.initializer)
        
    #     for node in graph.node:
    #         node_name = node.name
            
    #         if node_name not in quant_params:
    #             new_nodes.append(node)
    #             continue
            
    #         params = quant_params[node_name]
            
    #         # 🔹 插入激活值 QDQ
    #         if 'activation_scale' in params:
    #             input_name = node.input[0]
                
    #             # QuantizeLinear
    #             act_scale_name = f'{node_name}_act_scale'
    #             act_zp_name = f'{node_name}_act_zp'
                
    #             new_initializers.append(
    #                 numpy_helper.from_array(
    #                     np.array([params['activation_scale']], dtype=np.float32),
    #                     name=act_scale_name
    #                 )
    #             )
    #             new_initializers.append(
    #                 numpy_helper.from_array(
    #                     np.array([params['activation_zero_point']], dtype=np.uint8),
    #                     name=act_zp_name
    #                 )
    #             )
                
    #             quant_input = input_name + '_quant'
    #             new_nodes.append(helper.make_node(
    #                 'QuantizeLinear',
    #                 inputs=[input_name, act_scale_name, act_zp_name],
    #                 outputs=[quant_input],
    #                 name=f'{node_name}_input_Q'
    #             ))
                
    #             # DequantizeLinear
    #             dequant_input = quant_input + '_dequant'
    #             new_nodes.append(helper.make_node(
    #                 'DequantizeLinear',
    #                 inputs=[quant_input, act_scale_name, act_zp_name],
    #                 outputs=[dequant_input],
    #                 name=f'{node_name}_input_DQ'
    #             ))
                
    #             # 修改原节点输入
    #             modified_inputs = [dequant_input] + list(node.input[1:])
    #         else:
    #             modified_inputs = list(node.input)
            
    #         # 🔹 插入权重 QDQ
    #         if params['module_type'] == 'Linear' and 'weight_scale' in params:
    #             weight_name = node.input[1]
                
    #             # 权重 scale/zp
    #             w_scale_name = f'{node_name}_w_scale'
    #             w_zp_name = f'{node_name}_w_zp'
                
    #             new_initializers.append(
    #                 numpy_helper.from_array(
    #                     np.array([params['weight_scale']], dtype=np.float32),
    #                     name=w_scale_name
    #                 )
    #             )
    #             new_initializers.append(
    #                 numpy_helper.from_array(
    #                     np.array([params['weight_zero_point']], dtype=np.uint8),
    #                     name=w_zp_name
    #                 )
    #             )
                
    #             quant_weight = weight_name + '_quant'
    #             new_nodes.append(helper.make_node(
    #                 'QuantizeLinear',
    #                 inputs=[weight_name, w_scale_name, w_zp_name],
    #                 outputs=[quant_weight],
    #                 name=f'{node_name}_weight_Q'
    #             ))
                
    #             dequant_weight = quant_weight + '_dequant'
    #             new_nodes.append(helper.make_node(
    #                 'DequantizeLinear',
    #                 inputs=[quant_weight, w_scale_name, w_zp_name],
    #                 outputs=[dequant_weight],
    #                 name=f'{node_name}_weight_DQ'
    #             ))
                
    #             modified_inputs[1] = dequant_weight
            
    #         elif params['module_type'] == 'Conv2d' and 'weight_scales' in params:
    #             # Per-channel 量化（类似处理）
    #             weight_name = node.input[1]
                
    #             w_scales_name = f'{node_name}_w_scales'
    #             w_zp_name = f'{node_name}_w_zp'
                
    #             scales = np.array(params['weight_scales'], dtype=np.float32)
    #             new_initializers.append(
    #                 numpy_helper.from_array(scales, name=w_scales_name)
    #             )
    #             new_initializers.append(
    #                 numpy_helper.from_array(
    #                     np.array([params['weight_zero_point']], dtype=np.uint8),
    #                     name=w_zp_name
    #                 )
    #             )
                
    #             quant_weight = weight_name + '_quant'
    #             new_nodes.append(helper.make_node(
    #                 'QuantizeLinear',
    #                 inputs=[weight_name, w_scales_name, w_zp_name],
    #                 outputs=[quant_weight],
    #                 name=f'{node_name}_weight_Q',
    #                 axis=0
    #             ))
                
    #             dequant_weight = quant_weight + '_dequant'
    #             new_nodes.append(helper.make_node(
    #                 'DequantizeLinear',
    #                 inputs=[quant_weight, w_scales_name, w_zp_name],
    #                 outputs=[dequant_weight],
    #                 name=f'{node_name}_weight_DQ',
    #                 axis=0
    #             ))
                
    #             modified_inputs[1] = dequant_weight
            
    #         # 添加修改后的原节点
    #         modified_node = helper.make_node(
    #             node.op_type,
    #             inputs=modified_inputs,
    #             outputs=list(node.output),
    #             name=node.name,
    #             domain=node.domain
    #         )
    #         for attr in node.attribute:
    #             modified_node.attribute.append(attr)
            
    #         new_nodes.append(modified_node)
        
    #     # 更新图
    #     del graph.node[:]
    #     graph.node.extend(new_nodes)
    #     del graph.initializer[:]
    #     graph.initializer.extend(new_initializers)
        
    #     # 保存
    #     onnx.save(model, output_onnx)
    #     print(f"   ✅ 插入 {len(quant_params)} 个层的 QDQ 节点")

    def deploy_to_tensorrt_from_awq(self, output_dir="./tensorrt_output"):
        """
        从 AWQ 量化模型直接部署到 TensorRT
        ✅ 不需要校准数据集！
        """
        from pathlib import Path
        import subprocess
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 步骤 1：导出 QDQ ONNX
        print("\n📦 步骤 1/2: 导出 QDQ ONNX（使用 AWQ 参数）...")
        qdq_onnx = output_dir / "hmr2_awq_qdq.onnx"
        self.export_qdq_onnx_from_awq(str(qdq_onnx))
        
        # 步骤 2：转换 TensorRT（不需要校准！）
        print("📦 步骤 2/2: 转换 TensorRT INT8...")

        engine_path = output_dir / "hmr2_awq_int8_protect_fencengzishiying_v10.6.engine"
        
        cmd = [
            '/home/yangz/TensorRT-10.6.0.26/bin/trtexec',
            f'--onnx={qdq_onnx}',
            '--int8',  # ✅ 启用 INT8
            f'--saveEngine={engine_path}',
            '--verbose',
            '--memPoolSize=workspace:4096M' 
        ]
        
        print(f"   执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"❌ TensorRT 转换失败:")
            print(result.stderr)
            raise RuntimeError("TensorRT 转换失败")
        
        print(f"✅ TensorRT 引擎已保存: {engine_path}")
        
        # 统计
        onnx_size = qdq_onnx.stat().st_size / (1024**2)
        engine_size = engine_path.stat().st_size / (1024**2)
        
        print(f"\n📊 部署完成:")
        print(f"   ONNX:   {onnx_size:.2f} MB")
        print(f"   Engine: {engine_size:.2f} MB")
        print(f"   压缩比: {onnx_size/engine_size:.2f}x")
        
        return {
            'qdq_onnx': str(qdq_onnx),
            'engine': str(engine_path),
            'onnx_size_mb': onnx_size,
            'engine_size_mb': engine_size
        }

    def analyze_layer_sensitivity(self, samples, num_samples=100):
        """
        🆕 分析每层对 3D 误差的敏感度
        
        Returns:
            Dict[str, float]: {layer_name: sensitivity_score}
        """
        from scipy.spatial import procrustes
        import numpy as np
        
        print(f"📊 开始敏感度分析（{num_samples} 个样本）...")
        
        # 1. 计算基线误差
        baseline_errors = []
        
        with torch.no_grad():
            for i, sample in enumerate(samples[:num_samples]):
                try:
                    # 运行推理（复用你的 predict 逻辑）
                    result = self._inference_single_sample(sample)
                    
                    # 计算 MPJPE
                    pred_joints = result['pred_keypoints_3d'][:, :24, :].cpu().numpy()
                    gt_joints = self._load_gt_joints(sample)
                    
                    errors = np.sqrt(np.sum((pred_joints - gt_joints) ** 2, axis=2))
                    baseline_errors.append(np.mean(errors))
                except:
                    continue
        
        baseline_mpjpe = np.mean(baseline_errors)
        print(f"   基线 MPJPE: {baseline_mpjpe:.2f} mm")
        
        # 2. 逐层"归零"，测试敏感度
        sensitivity_scores = {}
        
        for name, module in self.model.named_modules():
            if not isinstance(module, (nn.Linear, nn.Conv2d)):
                continue
            
            # 保存原始权重
            original_weight = module.weight.data.clone()
            
            # 归零该层权重
            module.weight.data.zero_()
            
            # 重新计算误差
            perturbed_errors = []
            with torch.no_grad():
                for sample in samples[:num_samples]:
                    try:
                        result = self._inference_single_sample(sample)
                        pred_joints = result['pred_keypoints_3d'][:, :24, :].cpu().numpy()
                        gt_joints = self._load_gt_joints(sample)
                        
                        errors = np.sqrt(np.sum((pred_joints - gt_joints) ** 2, axis=2))
                        perturbed_errors.append(np.mean(errors))
                    except:
                        continue
            
            perturbed_mpjpe = np.mean(perturbed_errors)
            
            # 敏感度 = 误差增加量
            sensitivity = perturbed_mpjpe - baseline_mpjpe
            sensitivity_scores[name] = sensitivity
            
            # 恢复权重
            module.weight.data.copy_(original_weight)
            
            print(f"   [{name}] 敏感度: {sensitivity:.2f} mm")
        
        # 3. 保存结果
        sensitivity_path = Path(self.current_dir) / 'quantizers' / 'layer_sensitivity.json'
        with open(sensitivity_path, 'w') as f:
            import json
            json.dump(sensitivity_scores, f, indent=2)
        
        print(f"✅ 敏感度分析完成，已保存: {sensitivity_path}")
        return sensitivity_scores

    def _inference_single_sample(self, sample):
        """单样本推理（内部辅助函数）"""
        import cv2
        from hmr2.datasets.vitdet_dataset import ViTDetDataset
        from hmr2.utils import recursive_to
        
        img_cv2 = cv2.imread(str(sample['image_path']))
        
        det_out = self.detector(img_cv2)
        det_instances = det_out['instances']
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        
        dataset = ViTDetDataset(self.model_cfg, img_cv2, boxes)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
        
        for batch in dataloader:
            batch = recursive_to(batch, self.device)
            return self.model(batch)

    def _load_gt_joints(self, sample):
        """加载真值关节位置"""
        import numpy as np
        
        npz_path = sample['npz_path']
        frame_idx = sample['frame_idx']
        
        data = np.load(npz_path)
        gt_joints_72 = data['jointPositions'][:, frame_idx]
        gt_joints = gt_joints_72.reshape(-1, 24, 3).astype(np.float32)
        
        return gt_joints


    def _insert_qdq_nodes_inplace(self, input_onnx: str, output_onnx: str, quant_params: Dict):
        """
        在 ONNX 模型中插入 QDQ 节点
        修正：开启 save_as_external_data 以支持 >2GB 的大模型
        """
        import onnx
        from onnx import helper, numpy_helper
        import numpy as np
        from pathlib import Path
        
        print(f"   正在加载基础 ONNX: {input_onnx}")
        model = onnx.load(input_onnx)
        graph = model.graph
        
        new_nodes = []
        new_initializers = list(graph.initializer)
        
        # 建立名字到参数的映射，加速查找
        # 注意：这里我们只处理参数字典中有的节点
        
        for node in graph.node:
            node_name = node.name
            
            if node_name not in quant_params:
                new_nodes.append(node)
                continue
            
            params = quant_params[node_name]
            
            # 1. 插入激活值 QDQ
            if 'activation_scale' in params:
                input_name = node.input[0]
                
                # QuantizeLinear
                act_scale_name = f'{node_name}_act_scale'
                act_zp_name = f'{node_name}_act_zp'
                
                new_initializers.append(
                    numpy_helper.from_array(
                        np.array([params['activation_scale']], dtype=np.float32),
                        name=act_scale_name
                    )
                )
                new_initializers.append(
                    numpy_helper.from_array(
                        np.array([params['activation_zero_point']], dtype=np.uint8),
                        name=act_zp_name
                    )
                )
                
                quant_input = input_name + '_quant'
                new_nodes.append(helper.make_node(
                    'QuantizeLinear',
                    inputs=[input_name, act_scale_name, act_zp_name],
                    outputs=[quant_input],
                    name=f'{node_name}_input_Q'
                ))
                
                # DequantizeLinear
                dequant_input = quant_input + '_dequant'
                new_nodes.append(helper.make_node(
                    'DequantizeLinear',
                    inputs=[quant_input, act_scale_name, act_zp_name],
                    outputs=[dequant_input],
                    name=f'{node_name}_input_DQ'
                ))
                
                # 修改原节点输入
                modified_inputs = [dequant_input] + list(node.input[1:])
            else:
                modified_inputs = list(node.input)
            
            # 2. 插入权重 QDQ
            # 线性层
            if params['module_type'] == 'Linear' and 'weight_scale' in params:
                if len(node.input) > 1: # 确保有权重输入
                    weight_name = node.input[1]
                    
                    w_scale_name = f'{node_name}_w_scale'
                    w_zp_name = f'{node_name}_w_zp'
                    
                    new_initializers.append(
                        numpy_helper.from_array(
                            np.array([params['weight_scale']], dtype=np.float32),
                            name=w_scale_name
                        )
                    )
                    new_initializers.append(
                        numpy_helper.from_array(
                            np.array([params['weight_zero_point']], dtype=np.uint8),
                            name=w_zp_name
                        )
                    )
                    
                    quant_weight = weight_name + '_quant'
                    new_nodes.append(helper.make_node(
                        'QuantizeLinear',
                        inputs=[weight_name, w_scale_name, w_zp_name],
                        outputs=[quant_weight],
                        name=f'{node_name}_weight_Q'
                    ))
                    
                    dequant_weight = quant_weight + '_dequant'
                    new_nodes.append(helper.make_node(
                        'DequantizeLinear',
                        inputs=[quant_weight, w_scale_name, w_zp_name],
                        outputs=[dequant_weight],
                        name=f'{node_name}_weight_DQ'
                    ))
                    
                    modified_inputs[1] = dequant_weight
            
            # 卷积层 (Per-Channel)
            elif params['module_type'] == 'Conv2d' and 'weight_scales' in params:
                if len(node.input) > 1:
                    weight_name = node.input[1]
                    
                    w_scales_name = f'{node_name}_w_scales'
                    w_zp_name = f'{node_name}_w_zp'
                    
                    scales = np.array(params['weight_scales'], dtype=np.float32)
                    new_initializers.append(
                        numpy_helper.from_array(scales, name=w_scales_name)
                    )
                    new_initializers.append(
                        numpy_helper.from_array(
                            np.array([params['weight_zero_point']], dtype=np.uint8),
                            name=w_zp_name
                        )
                    )
                    
                    quant_weight = weight_name + '_quant'
                    new_nodes.append(helper.make_node(
                        'QuantizeLinear',
                        inputs=[weight_name, w_scales_name, w_zp_name],
                        outputs=[quant_weight],
                        name=f'{node_name}_weight_Q',
                        axis=0 # Per-channel axis
                    ))
                    
                    dequant_weight = quant_weight + '_dequant'
                    new_nodes.append(helper.make_node(
                        'DequantizeLinear',
                        inputs=[quant_weight, w_scales_name, w_zp_name],
                        outputs=[dequant_weight],
                        name=f'{node_name}_weight_DQ',
                        axis=0
                    ))
                    
                    modified_inputs[1] = dequant_weight
            
            # 重建节点
            modified_node = helper.make_node(
                node.op_type,
                inputs=modified_inputs,
                outputs=list(node.output),
                name=node.name,
                domain=node.domain
            )
            # 复制属性
            for attr in node.attribute:
                modified_node.attribute.append(attr)
            
            new_nodes.append(modified_node)
        
        # 更新图
        del graph.node[:]
        graph.node.extend(new_nodes)
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        
        # =========================================================
        # 🔥 核心修复：使用 External Data 保存大模型
        # =========================================================
        print(f"   💾 检测到大模型，正在使用外部数据存储模式保存到: {output_onnx}")
        try:
            if Path(output_onnx).exists():
                Path(output_onnx).unlink()
            
            onnx.save(
                model, 
                output_onnx, 
                save_as_external_data=True, 
                all_tensors_to_one_file=True, 
                location=f"{Path(output_onnx).name}.data", 
                size_threshold=1024, 
                convert_attribute=False
            )
            print(f"   ✅ 保存成功 (External Data)")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
            raise

        print(f"   ✅ 插入 {len(quant_params)} 个层的 QDQ 节点")