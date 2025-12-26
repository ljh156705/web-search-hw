# model.py

import torch
import torch.nn as nn
import numpy as np


class PointWiseFeedForward(nn.Module):
    # ... (这部分代码与您提供的完全相同，无需修改)
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)
        outputs += inputs
        return outputs


class SASRec(nn.Module):
    # ====================================================================
    # ======================= 核心修改部分 ===============================
    # ====================================================================
    def __init__(self, num_items, hidden_units, num_heads, num_blocks, max_length, dropout_rate, device,
                 pretrained_embeddings=None):
        super(SASRec, self).__init__()
        self.num_items = num_items
        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.max_length = max_length
        self.dropout_rate = dropout_rate
        self.device = device

        # --- 修改点 1: 初始化嵌入层 ---
        self.item_emb = nn.Embedding(self.num_items, self.hidden_units, padding_idx=0)

        # --- 修改点 2: 加载预训练的Gemma向量 ---
        if pretrained_embeddings is not None:
            print("正在使用Gemma预训练向量初始化物品嵌入层...")
            self.item_emb.weight.data.copy_(torch.from_numpy(pretrained_embeddings).float())
            # 允许在训练中微调这些向量
            self.item_emb.weight.requires_grad = True
        else:
            print("警告: 未提供预训练向量，将随机初始化物品嵌入层。")

        self.pos_emb = nn.Embedding(self.max_length, self.hidden_units)
        self.emb_dropout = nn.Dropout(p=self.dropout_rate)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)

        for _ in range(self.num_blocks):
            new_attn_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = nn.MultiheadAttention(self.hidden_units,
                                                   self.num_heads,
                                                   self.dropout_rate,
                                                   batch_first=True)  # --- 修改点 3: 推荐使用 batch_first=True ---
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(self.hidden_units, self.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    def log2feats(self, log_seqs):
        seqs = self.item_emb(log_seqs)
        seqs *= self.hidden_units ** 0.5

        positions = torch.arange(log_seqs.shape[1], device=self.device).expand(log_seqs.shape[0], -1)
        seqs += self.pos_emb(positions)
        seqs = self.emb_dropout(seqs)

        timeline_mask = (log_seqs == 0)
        attention_mask = torch.triu(
            torch.ones((log_seqs.shape[1], log_seqs.shape[1]), device=self.device, dtype=torch.bool), diagonal=1)

        for i in range(len(self.attention_layers)):
            # --- 修改点 4: 简化注意力模块的输入 ---
            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](Q, Q, Q, attn_mask=attention_mask)

            seqs = seqs + mha_outputs  # 残差连接

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs)
        return log_feats

    def forward(self, log_seqs):
        # --- 修改点 5: 简化 forward 方法，使其更适合交叉熵损失 ---
        log_feats = self.log2feats(log_seqs)

        # 我们只关心序列最后一个位置的输出，用于预测下一个物品
        final_feat = log_feats[:, -1, :]

        # 将最后一个特征与所有物品的嵌入进行点积，得到分数
        all_item_embs = self.item_emb.weight
        logits = torch.matmul(final_feat, all_item_embs.transpose(0, 1))

        return logits

    def predict(self, log_seqs):
        # --- 修改点 6: predict 方法现在和 forward 方法逻辑一致 ---
        return self.forward(log_seqs)