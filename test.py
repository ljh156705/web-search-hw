# tuner.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os

from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args

from dataloader import preprocess_data, load_gemma_embeddings_as_matrix
from model import SASRec
from config import config


# ====================================================================
# ======================= 使用您验证过的正确函数 =====================
# ====================================================================
def calculate_mrr_at_k(predictions, targets, k=10):
    """计算一个批次的MRR@k总和，逻辑与main.py完全一致"""
    mrr_sum = 0.0
    for pred_list, target_item in zip(predictions, targets):
        try:
            # .index() 会找到第一次出现的位置，这就是排名-1
            rank = pred_list.index(target_item) + 1
            # 只有当排名在k之内时，才计算得分
            if rank <= k:
                mrr_sum += 1.0 / rank
        except (ValueError, TypeError):
            # 目标不在推荐列表中或无效
            continue
    return mrr_sum


# --- 1. 训练函数 (已修正评估逻辑) ---
def train_for_tuning(learning_rate, dropout_rate, num_blocks, weight_decay):
    print("\n" + "=" * 50)
    print(
        f"开始新一轮调优: lr={learning_rate:.6f}, dropout={dropout_rate:.3f}, blocks={num_blocks}, decay={weight_decay:.4f}")
    print("=" * 50)

    train_dataset, _, num_items, item_map = preprocess_data(
        config.train_path, config.test_path, config.max_length
    )
    idx_to_item_id = {idx: original_id for original_id, idx in item_map.items()}

    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size],
                                            generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_subset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=config.batch_size, shuffle=False)

    pretrained_embeddings = load_gemma_embeddings_as_matrix(
        item_map, config.gemma_embeddings_path, config.hidden_units
    )

    model = SASRec(
        num_items, config.hidden_units, config.num_heads,
        int(num_blocks), config.max_length, dropout_rate,
        config.device, pretrained_embeddings=pretrained_embeddings
    ).to(config.device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_mrr_for_this_run = -1.0

    # 为了加速调优，可以适当减少epoch
    num_tuning_epochs = config.num_epochs

    for epoch in range(num_tuning_epochs):
        model.train()
        for _, sequences, targets in train_loader:
            sequences, targets = sequences.to(config.device), targets.to(config.device)
            optimizer.zero_grad()
            logits = model(sequences)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        model.eval()
        total_mrr = 0.0
        val_count = 0
        with torch.no_grad():
            for _, sequences, targets in val_loader:
                sequences = sequences.to(config.device)
                logits = model.predict(sequences)
                history_mask = torch.zeros_like(logits, dtype=torch.bool)
                for i in range(sequences.shape[0]):
                    history_items = sequences[i][sequences[i] != 0].tolist()
                    history_mask[i, history_items] = True
                logits[history_mask] = -torch.inf
                _, top_k_indices = torch.topk(logits, config.top_k, dim=1)

                # ====================================================================
                # ======================= 核心修正部分 ===============================
                # ====================================================================
                # 将PyTorch Tensor转换为CPU上的列表，然后调用我们统一的评估函数
                predicted_ids = [[idx_to_item_id.get(idx.item()) for idx in user_preds] for user_preds in top_k_indices]
                target_ids = [idx_to_item_id.get(t.item()) for t in targets]

                total_mrr += calculate_mrr_at_k(predicted_ids, target_ids, k=config.top_k)
                val_count += len(sequences)

        avg_val_mrr = total_mrr / val_count
        if avg_val_mrr > best_mrr_for_this_run:
            best_mrr_for_this_run = avg_val_mrr

    print(f"此轮调优完成. 最佳MRR: {best_mrr_for_this_run:.6f}")

    return -best_mrr_for_this_run


# --- 2, 3, 4 部分 (搜索空间定义、目标函数、运行优化) 保持不变 ---
search_space = [
    Real(1e-5, 1e-3, "log-uniform", name='learning_rate'),
    Real(0.05, 0.7, "uniform", name='dropout_rate'),
    Integer(1, 8, "uniform", name='num_blocks'),
    Real(0.0, 0.3, "uniform", name='weight_decay')
]


@use_named_args(search_space)
def objective_function(learning_rate, dropout_rate, num_blocks, weight_decay):
    return train_for_tuning(learning_rate, dropout_rate, num_blocks, weight_decay)


if __name__ == '__main__':
    print("--- 开始贝叶斯超参数调优 ---")

    result = gp_minimize(
        func=objective_function,
        dimensions=search_space,
        n_calls=100,
        random_state=42,
        n_jobs=-1
    )

    print("\n--- 调优完成 ---")
    print("最佳参数组合:")
    print(f"  - learning_rate: {result.x[0]:.6f}")
    print(f"  - dropout_rate: {result.x[1]:.3f}")
    print(f"  - num_blocks: {result.x[2]}")
    print(f"  - weight_decay: {result.x[3]:.4f}")
    print(f"对应的最佳验证集 MRR@10: {-result.fun:.6f}")

    print("\n请将这些最佳参数更新到您的 config.py 文件中，然后重新运行 main.py 进行最终的训练和预测。")