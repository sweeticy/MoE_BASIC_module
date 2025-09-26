import torch
import torch.nn as nn
import torch.nn.functional as F


'''
1、专家网络增强
从单层线性层改为双层线性网络加激活函数
增加隐藏层提升特征提取能力，更接近实际应用中的专家设计
2、稀疏激活机制
通过top_k参数控制每次激活的专家数量
仅计算被选中的专家，大幅减少计算量（原始版本计算所有专家）
使用torch.topk实现专家选择逻辑
3、负载均衡机制
新增温度参数控制门控分布的陡峭程度
计算专家负载情况并生成负载均衡损失
使用 KL 散度惩罚专家使用率不均衡的情况
4、输出改进
同时返回模型输出和负载均衡损失
在训练时可将负载均衡损失加入总损失，引导模型均衡使用所有专家

'''



# 1. 改进专家网络结构 - 从单层线性变为双层带激活的网络
class Expert(nn.Module):
    """专家网络，采用两层线性层加激活函数的结构，比单层更具表达能力"""
    def __init__(self, in_features, hidden_features, out_features):
        super(Expert, self).__init__()
        # 新增第一层线性变换
        self.fc1 = nn.Linear(in_features, hidden_features)
        # 新增第二层线性变换
        self.fc2 = nn.Linear(hidden_features, out_features)
        # 新增激活函数，增强非线性表达能力
        self.activation = nn.ReLU()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)  # 应用激活函数
        x = self.fc2(x)
        return x
    
class MoELayer(nn.Module):
    # 2. 新增参数：hidden_features(专家网络隐藏层大小)和top_k(稀疏激活数量)
    def __init__(self, num_experts, in_features, hidden_features, out_features, top_k=2):
        super(MoELayer, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k  # 新增：稀疏激活的专家数量，标准MoE关键特性---------------
        self.in_features = in_features
        self.out_features = out_features
        
        # 3. 使用改进后的Expert类创建专家网络列表
        self.experts = nn.ModuleList([
            Expert(in_features, hidden_features, out_features)  # 每个专家为双层结构
            for _ in range(num_experts)
        ])
        
        # 门控网络 - 决定每个专家的权重。后续的load_balance_loss会引导其均衡使用所有专家
        self.gate = nn.Linear(in_features, num_experts)
        
        # 4. 新增：用于负载均衡的温度参数（可学习）----------------
        # 控制门控分布的陡峭程度，温度越低分布越陡峭，选择越集中。初始值设为 1.0，意味着初始状态下不改变门控网络的输出分布。
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        # 5. 改进门控计算：添加温度参数--------------------
        # 温度参数使门控选择更灵活，有助于负载均衡
        gate_logits = self.gate(x) / self.temperature  # 除以温度参数。维度: [batch_size, num_experts]
        
        # 6. 新增：稀疏激活机制 - 只选择Top-K个专家
        # 获取Top-K的分数和对应的专家索引
        top_k_scores, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        # 结果形状: top_k_scores [batch_size, top_k], top_k_indices [batch_size, top_k]
        
        # 对Top-K分数应用softmax，得到归一化权重——针对单个样本所选的专家内部归一化
        top_k_weights = F.softmax(top_k_scores, dim=-1)  # 形状: [batch_size, top_k]
        
        # 7. 改进专家计算：只激活被选中的专家（而非全部专家）
        # 初始化输出张量，存储最终结果
        final_output = torch.zeros(batch_size, self.out_features, device=x.device)  #创建一个全为 0 的张量，形状为[batch_size, out_features]。device=x.device）确保初始化的final_output与输入张量x位于同一计算设备（CPU 或 GPU）上，否则会导致计算错误
        
        # 8. 新增：记录每个专家的负载情况——使用次数（用于负载均衡损失计算）
        expert_load = torch.zeros(self.num_experts, device=x.device)    
        
        # 被选中的专家处理对应的各个样本
        for i in range(batch_size):
            for k in range(self.top_k):
                # 获取第i个样本的第k个选中专家的索引
                expert_idx = top_k_indices[i, k]
                # 获取对应的权重
                weight = top_k_weights[i, k]
                
                # 只有被选中的专家才进行计算（稀疏激活的核心）
                expert_output = self.experts[expert_idx](x[i:i+1])  # 保持批次维度  x[i:i+1]选取第i个样本到选中的专家网络中计算
                
                # 累加加权结果到最终输出
                final_output[i:i+1] += weight * expert_output
                
                # 更新专家负载计数，记录该专家被使用的次数
                expert_load[expert_idx] += 1
        


        # 9. 新增：计算负载均衡损失（辅助损失）
        # 计算每个专家的使用率（占总激活次数的比例）
        expert_usage = expert_load / (batch_size * self.top_k)

        # 定义均匀分布作为目标（理想状态下每个专家被平等使用），torch.ones_like(...) 会创建一个与 expert_usage 形状完全相同、数据类型和设备一致的张量，且所有元素值为 1
        uniform_dist = torch.ones_like(expert_usage) / self.num_experts

        # 使用KL散度计算与均匀分布的差异，作为负载均衡损失。该损失会惩罚过度集中使用某些专家的情况
        load_balance_loss = F.kl_div(
            expert_usage.log(),  # 输入分布的对数
            uniform_dist,       # 目标均匀分布
            reduction='sum'     # 求和所有元素的损失：表示将所有专家的 KL 散度贡献累加。总和越大，说明整体分布与均匀分布差异越大，惩罚力度越强
        )#在模型训练时，这个 load_balance_loss 会被加入总损失（通常乘以一个小系数，如 0.01，避免过度影响主任务）。通过反向传播，损失会引导门控网络调整参数
        
        # 10. 新增：返回主输出和负载均衡损失
        return final_output, load_balance_loss

# 示例使用
if __name__ == "__main__":
    # 超参数设置
    input_size = 16
    hidden_size = 32  # 新增：专家网络隐藏层大小
    output_size = 8
    num_experts = 8
    top_k = 2  # 每个输入激活2个专家（标准MoE通常取1或2）
    batch_size = 16
    
    # 创建模型
    model = MoELayer(
        num_experts=num_experts,
        in_features=input_size,
        hidden_features=hidden_size,  # 传入隐藏层大小
        out_features=output_size,
        top_k=top_k  # 指定稀疏激活数量
    )
    
    # 生成随机输入
    demo_input = torch.randn(batch_size, input_size)
    
    # 前向传播，同时获取输出和负载均衡损失
    output, load_loss = model(demo_input)
    
    print(f"输出形状: {output.shape}")  # 应输出 torch.Size([16, 8])
    print(f"负载均衡损失: {load_loss.item()}")  # 新增：打印负载均衡损失值
    