import torch
import torch.nn as nn
import torch.nn.functional as F

class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super(Linear, self).__init__() #初始化了父类 nn.Module
        self.fc = nn.Linear(in_features, out_features)# 创建全连接层,nn.Linear 是 PyTorch 内置的线性层类，用于实现线性变换运算
    
    def forward(self, x):   # 通过 self.fc(x) 调用fc全连接层，实现对输入 x 的线性变换[batch_size, 5] 的输入转换为 [batch_size, 3] 的输出
        return self.fc(x)
    
class MoELayer(nn.Module):
    def __init__(self, num_experts, in_features, out_features):
        super(MoELayer, self).__init__()
        self.num_experts = num_experts #专家网络数量
        self.experts = nn.ModuleList([Linear(in_features, out_features) for _ in range(num_experts)])   # nn.ModuleList 会自动将其中的子模块注册到当前模块中。创建 num_experts 个 Linear 类的实例（即多个线性层专家网络）
        self.gate = nn.Linear(in_features, num_experts) # 实现从输入到门控分数的线性变换
    
    def forward(self, x):
        #gate_score 维度：[batch_size, num_experts]
        gate_score = F.softmax(self.gate(x), dim=-1)    # dim=-1 表示对张量的最后一个维度进行 softmax 运算
        # expert_outputs 维度：[batch_size, num_experts, out_features]
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1) # 包含 num_experts 个专家网络（每个都是 Linear 层）。输出列表会包含 num_experts 个形状为 [batch_size, out_features] 的张量。dim=1 表示在第 1 个维度（从 0 开始计数）插入新维度
        output = torch.bmm(gate_score.unsqueeze(1), expert_outputs).squeeze(1)
        return output



if __name__ == "__main__":
    input_size = 5
    output_size = 3
    num_experts = 4
    batch_size = 10

    model = MoELayer(num_experts, input_size, output_size)

    demo = torch.randn(batch_size, input_size)

    output = model(demo)

    print(output.shape)  # 输出: torch.Size([10, 3])