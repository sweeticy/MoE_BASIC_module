import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os


# 针对门控网络添加LoRA
class LoRAGate(nn.Module):
    def __init__(self, in_features, num_experts, rank=8):
        super().__init__()
        # 冻结原始预训练门控权重
        self.gate_original = nn.Linear(in_features, num_experts)
        self.gate_original.weight.requires_grad = False
        self.gate_original.bias.requires_grad = False
        
        # 添加LoRA低秩矩阵
        self.rank = rank
        self.W_A = nn.Linear(in_features, rank, bias=False)  # 降维
        self.W_B = nn.Linear(rank, num_experts, bias=False)  # 升维
        
        # 初始化低秩矩阵（通常用高斯分布）
        nn.init.normal_(self.W_A.weight, std=0.01)
        nn.init.zeros_(self.W_B.weight)
        
    def forward(self, x):
        # 原始门控输出 + LoRA修正量
        original_logits = self.gate_original(x)
        lora_logits = self.W_B(self.W_A(x))
        return original_logits + lora_logits  # 合并输出
    



# 对专家网络添加LoRA
class LoRAExpert(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, rank=8):
        super().__init__()
        # 冻结原始专家网络参数
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.activation = nn.ReLU()
        self.fc2_original = nn.Linear(hidden_features, out_features)
        for param in self.fc1.parameters():
            param.requires_grad = False
        self.fc2_original.weight.requires_grad = False
        self.fc2_original.bias.requires_grad = False
        
        # 对专家输出层添加LoRA
        self.W_A = nn.Linear(hidden_features, rank, bias=False)
        self.W_B = nn.Linear(rank, out_features, bias=False)
        nn.init.normal_(self.W_A.weight, std=0.01)
        nn.init.zeros_(self.W_B.weight)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        # 原始输出 + LoRA修正量
        original_out = self.fc2_original(x)
        lora_out = self.W_B(self.W_A(x))
        return original_out + lora_out
    





class LoRAMoELayer(nn.Module):
    def __init__(self, num_experts, in_features, hidden_features, out_features, 
                 top_k=2, lora_rank=8):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.out_features = out_features  # 保存输出特征维度
        
        # 门控网络替换为LoRA版本
        self.gate = LoRAGate(in_features, num_experts, rank=lora_rank)
        
        # 专家网络替换为LoRA版本
        self.experts = nn.ModuleList([
            LoRAExpert(in_features, hidden_features, out_features, rank=lora_rank)
            for _ in range(num_experts)
        ])
        
        self.temperature = nn.Parameter(torch.tensor(1.0))  # 可继续微调温度参数
        
    def forward(self, x):
        # 门控逻辑（与之前相同）
        batch_size = x.shape[0]
        gate_logits = self.gate(x) / self.temperature
        top_k_scores, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_scores, dim=-1)
        
        # 专家计算与输出融合（与之前相同）
        final_output = torch.zeros(batch_size, self.out_features, device=x.device)
        expert_load = torch.zeros(self.num_experts, device=x.device)

        for i in range(batch_size):
            for k in range(self.top_k):
                expert_idx = top_k_indices[i, k]
                weight = top_k_weights[i, k]
                expert_output = self.experts[expert_idx](x[i:i+1])
                final_output[i:i+1] += weight * expert_output
                expert_load[expert_idx] += 1
        
        # 计算负载均衡损失
        expert_usage = expert_load / (batch_size * self.top_k)
        uniform_dist = torch.ones_like(expert_usage) / self.num_experts
        load_balance_loss = F.kl_div(
            expert_usage.log(),
            uniform_dist,
            reduction='sum'
        )
        
        return final_output, load_balance_loss
    


# 示例使用
if __name__ == "__main__":
    save_dir = "model_save"
    os.makedirs(save_dir, exist_ok=True)
    # 超参数设置
    input_size = 16
    hidden_size = 32  # 新增：专家网络隐藏层大小
    output_size = 8
    num_experts = 8
    top_k = 2  # 每个输入激活2个专家（标准MoE通常取1或2）
    batch_size = 16
    lora_rank = 8  # LoRA低秩矩阵的秩
    epochs = 10
    resume_from = "model_save/moe_lora_epoch_10.pth"  # 从第10轮继续训练（None表示从头开始）
    
    # 创建模型
    model = LoRAMoELayer(
        num_experts=num_experts,
        in_features=input_size,
        hidden_features=hidden_size,  # 传入隐藏层大小
        out_features=output_size,
        top_k=top_k,  # 指定稀疏激活数量
        lora_rank=lora_rank  # 指定LoRA的秩
    )
    
    # 生成随机输入
    demo_input = torch.randn(batch_size, input_size)
    demo_labels = torch.randint(0, output_size, (batch_size,))  # 随机生成分类标签
    
    # #前向传播，同时获取输出和负载均衡损失
    # output, load_loss = model(demo_input)
    # print(f"输出形状: {output.shape}")  # 应输出 torch.Size([16, 8])
    # print(f"负载均衡损失: {load_loss.item()}")  # 新增：打印负载均衡损失值



    # 测试训练过程
    criterion = nn.CrossEntropyLoss()  # 分类任务损失函数
    optimizer = optim.Adam(model.parameters(), lr=1e-3)  # 仅优化LoRA参数和温度参数


    # # 恢复训练状态（如果指定了恢复路径）--------------------
    # start_epoch = 10  # 默认从第1轮开始
    # if resume_from and os.path.exists(resume_from):
    #     checkpoint = torch.load(resume_from)
    #     # 恢复模型参数
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     # 恢复优化器状态（保证学习率等参数连续）
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     # 恢复开始轮数（从上一次结束的下一轮开始）
    #     start_epoch = checkpoint['epoch'] + 1
    #     print(f"已从 {resume_from} 恢复训练，将从第 {start_epoch} 轮开始")
    # elif resume_from:
    #     print(f"警告：未找到 {resume_from}，将从头开始训练")
    
    # 查看可训练参数数量（验证LoRA的参数效率）
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable_params} / {total_params} ({trainable_params/total_params:.2%})")
    
    # 执行一次训练迭代
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # 前向传播
        outputs, load_loss = model(demo_input)
        
        # 计算总损失
        task_loss = criterion(outputs, demo_labels)
        total_loss = task_loss + 0.01 * load_loss  # 结合负载均衡损失
        print(f"----------输出维度: {outputs.shape}")  # 应输出 torch.Size([16, 8])
        print(f"负载均衡损失: {load_loss.item()}")  
        print(f"任务损失: {task_loss.item()}")
        
        # 反向传播和参数更新
        total_loss.backward()
        optimizer.step()
        

        # 打印训练信息
        print(f"Epoch [{epoch+1}/{epochs}], Total Loss: {total_loss.item():.4f}")
        
        # 保存每轮的模型参数
        save_path = os.path.join(save_dir, f"moe_lora_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': total_loss.item(),
        }, save_path)
        print(f"模型参数已保存至: {save_path}")




    print("LoRA MoE模型测试完成")