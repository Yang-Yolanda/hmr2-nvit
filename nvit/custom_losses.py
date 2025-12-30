import torch
import torch.nn as nn

class GeometricConsistencyLoss(nn.Module):
    def __init__(self, 
                 mpjpe_coeff=1.0,
                 bone_coeff=0.5,
                 pa_mpjpe_coeff=1.0,      
                 velocity_coeff=0.1,      
                 twist_coeff=0.5,
                 symmetry_coeff=0.05,      
                 contact_coeff=0.1):       
        super().__init__()
        
        self.mpjpe_coeff = mpjpe_coeff
        self.bone_coeff = bone_coeff
        self.pa_mpjpe_coeff = pa_mpjpe_coeff
        self.velocity_coeff = velocity_coeff
        self.twist_coeff = twist_coeff
        self.symmetry_coeff = symmetry_coeff
        self.contact_coeff = contact_coeff
        
        # 1. SMPL 骨骼连接
        indices = [
            [0, 1], [0, 2], [1, 4], [2, 5], [4, 7], [5, 8],  # 下肢
            [0, 3], [3, 6], [6, 9], [9, 12], [12, 15],       # 躯干
            [9, 13], [9, 14], [13, 16], [14, 17],            # 肩部
            [16, 18], [17, 19], [18, 20], [19, 21],          # 上肢
            [20, 22], [21, 23]                               # 手部
        ]
        self.register_buffer('bone_indices', torch.tensor(indices).long())
        
        # 2. 对称关节对
        symmetric_pairs = [
            (1, 2), (4, 5), (7, 8),       # 腿
            (13, 14), (16, 17), (18, 19), # 臂
            (20, 21), (22, 23)            # 手
        ]
        self.register_buffer('symmetric_pairs', torch.tensor(symmetric_pairs).long())

        # 3. 角度三元组
        angle_triplets = [
            [1, 4, 7],   # 左膝
            [2, 5, 8],   # 右膝
            [16, 18, 20],# 左肘
            [17, 19, 21],# 右肘
            [0, 3, 6],   # 脊柱
            [9, 12, 15]  # 颈部
        ]
        self.register_buffer('angle_triplets', torch.tensor(angle_triplets).long())

    def compute_bone_loss(self, pred, gt):
        parents = self.bone_indices[:, 0]
        children = self.bone_indices[:, 1]
        n_joints = pred.shape[1]
        valid_mask = (parents < n_joints) & (children < n_joints)
        parents = parents[valid_mask]
        children = children[valid_mask]

        pred_bones = pred[:, parents] - pred[:, children]
        gt_bones = gt[:, parents] - gt[:, children]
        return torch.mean(torch.abs(torch.norm(pred_bones, dim=-1) - torch.norm(gt_bones, dim=-1)))
    
    def compute_twist_loss(self, pred, gt):
        p_idx = self.angle_triplets[:, 0]
        c_idx = self.angle_triplets[:, 1]
        ch_idx = self.angle_triplets[:, 2]
        
        n_joints = pred.shape[1]
        valid_mask = (p_idx < n_joints) & (c_idx < n_joints) & (ch_idx < n_joints)
        p_idx, c_idx, ch_idx = p_idx[valid_mask], c_idx[valid_mask], ch_idx[valid_mask]

        def get_normals(joints):
            u = torch.nn.functional.normalize(joints[:, p_idx] - joints[:, c_idx], dim=-1)
            v = torch.nn.functional.normalize(joints[:, ch_idx] - joints[:, c_idx], dim=-1)
            normal = torch.cross(u, v, dim=-1)
            return torch.nn.functional.normalize(normal, dim=-1)

        loss = 1.0 - (get_normals(pred) * get_normals(gt)).sum(dim=-1)
        return torch.nan_to_num(loss, nan=0.0).mean()

    def compute_pa_mpjpe(self, pred, gt):
        pred_centered = pred - pred.mean(dim=1, keepdim=True)
        gt_centered = gt - gt.mean(dim=1, keepdim=True)
        scale = torch.norm(gt_centered, dim=(1, 2), keepdim=True) / (torch.norm(pred_centered, dim=(1, 2), keepdim=True) + 1e-8)
        return torch.norm(pred_centered * scale - gt_centered, dim=-1).mean()

    def compute_symmetry_loss(self, pred):
        n_joints = pred.shape[1]
        total_loss = 0.0
        count = 0
        for l, r in self.symmetric_pairs:
            if l < n_joints and r < n_joints:
                left, right = pred[:, l], pred[:, r].clone()
                right[:, 0] = -right[:, 0]
                total_loss += torch.norm(left - right, dim=-1).mean()
                count += 1
        return total_loss / count if count > 0 else torch.tensor(0.0, device=pred.device)

    def forward(self, samples, outputs, targets):
        pred = outputs.get('pred_keypoints_3d', outputs.get('pred_joints')) if isinstance(outputs, dict) else outputs[0]
        gt = targets.get('keypoints_3d', targets.get('joints_3d')) if isinstance(targets, dict) else targets
        
        pred, gt = pred.float(), gt.float()
        n_joints = min(pred.shape[1], gt.shape[1])
        pred, gt = pred[:, :n_joints, :], gt[:, :n_joints, :]
        
        # Root-Relative
        pred_rel = pred - pred[:, 0:1, :]
        gt_rel = gt - gt[:, 0:1, :]

        loss = (self.mpjpe_coeff * torch.norm(pred_rel - gt_rel, dim=-1).mean() +
                self.bone_coeff * self.compute_bone_loss(pred_rel, gt_rel) +
                self.twist_coeff * self.compute_twist_loss(pred_rel, gt_rel) +
                self.pa_mpjpe_coeff * self.compute_pa_mpjpe(pred_rel, gt_rel) +
                self.symmetry_coeff * self.compute_symmetry_loss(pred_rel))
        
        return loss

# ... (上面是之前的 GeometricConsistencyLoss 和 HMR2LossWrapper) ...

class HMR2LossWrapper(nn.Module):
    def __init__(self, hmr2_model_instance, geometric_loss_fn):
        super().__init__()
        self.hmr2_model = hmr2_model_instance
        self.geometric_loss_fn = geometric_loss_fn

    def forward(self, outputs, targets):
        # 1. 安全处理 targets (防止 List 导致的 TypeError)
        real_targets = targets
        if isinstance(targets, (list, tuple)):
            # 寻找包含 smpl 信息的字典
            for item in targets:
                if isinstance(item, dict) and ('smpl_params' in item or 'body_pose' in item):
                    real_targets = item
                    break

        # 2. 映射 3DPW 的嵌套结构到 HMR2 标准格式
        # 如果 body_pose 藏在 smpl_params 里，提取到顶层
        if 'smpl_params' in real_targets and 'body_pose' not in real_targets:
            for k, v in real_targets['smpl_params'][0]:
                real_targets[k] = v

        # 3. 获取真正的模型实例（处理 DDP 包装）
        real_model = self.hmr2_model.module if hasattr(self.hmr2_model, 'module') else self.hmr2_model
        
        # 4. 计算组合损失
        loss_hmr2 = real_model.compute_loss(real_targets, outputs, train=True)
        # 注意：geometric_loss_fn 的 forward 签名通常是 (samples, outputs, targets)
        loss_geo = self.geometric_loss_fn(None, outputs, real_targets)
        
        return loss_hmr2 + loss_geo

class HMR2DistillationLoss(torch.nn.Module):
    def __init__(self, base_criterion, teacher_model, alpha=0.5):
        super().__init__()
        self.base_criterion = base_criterion
        self.teacher_model = teacher_model
        self.teacher_model.eval() # 确保教师模型始终处于 eval 模式
        self.alpha = alpha
    
    def forward(self, batch, student_outputs, targets):
        """
        batch: 原始 batch 字典 (包含 'img')
        student_outputs: 学生模型输出
        targets: 真值标签
        """
        # 1. 学生模型基础损失 (包含 HMR2 Loss + Geo Loss)
        student_base_loss = self.base_criterion(student_outputs, targets)
        
        # 2. 教师模型预测
        with torch.no_grad():
            img = batch['img'] if isinstance(batch, dict) else batch[0]
            teacher_outputs = self.teacher_model(img)
        
        # 3. 蒸馏损失计算
        s_kpts = student_outputs.get('pred_keypoints_3d')
        t_kpts = teacher_outputs.get('pred_keypoints_3d')
        
        # 🔥 重要：进行 Root-Relative 对齐
        # 否则学生如果位移偏了一点点，MSE 会爆炸，导致无法学到姿态
        s_kpts_rel = s_kpts - s_kpts[:, 0:1, :3] # 假设 index 0 是 Pelvis
        t_kpts_rel = t_kpts - t_kpts[:, 0:1, :3]
        
        distill_loss = torch.nn.functional.mse_loss(s_kpts_rel, t_kpts_rel)
        
        # 4. 加权总 Loss
        return (1.0 - self.alpha) * student_base_loss + self.alpha * distill_loss
    def __init__(self, hmr2_model_instance, geometric_loss_fn):
        super().__init__()
        self.hmr2_model = hmr2_model_instance
        self.geometric_loss_fn = geometric_loss_fn

    def forward(self, outputs, targets):
        real_model = self.hmr2_model.module if hasattr(self.hmr2_model, 'module') else self.hmr2_model
        return real_model.compute_loss(targets, outputs, train=True) + self.geometric_loss_fn(targets, outputs, targets)