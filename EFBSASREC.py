# main.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

# 从其他文件导入
from dataloader import preprocess_data, load_gemma_embeddings_as_matrix
from model import SASRec
from config import config

# 设置设备
device = config.device


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def cosine_similarity(a, b):
    a = np.asarray(a).flatten()
    b = np.asarray(b).flatten()
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def calculate_mrr_at_k(predictions, targets, k=10):
    # ... (这个函数与您提供的几乎相同，仅做微小优化)
    mrr_sum = 0.0
    for pred_list, target_item in zip(predictions, targets):
        try:
            rank = pred_list.index(target_item) + 1
            if rank <= k:
                mrr_sum += 1.0 / rank
        except ValueError:
            continue  # 目标不在推荐列表中
    return mrr_sum


def plot_training_curves(train_losses, val_mrrs, eval_interval, top_k):
    """绘制并保存训练过程中的损失和MRR曲线"""
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(14, 6))

    # 绘制训练损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'bo-', label='Training Loss')
    plt.title('Training Loss vs. Epochs', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True)
    plt.legend()

    # 绘制验证集MRR曲线
    # 注意：评估不是每个epoch都进行，所以x轴坐标需要对应
    eval_epochs = range(eval_interval, len(train_losses) + 1, eval_interval)
    plt.subplot(1, 2, 2)
    plt.plot(eval_epochs, val_mrrs, 'ro-', label=f'Validation MRR@{top_k}')
    plt.title(f'Validation MRR@{top_k} vs. Epochs', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel(f'MRR@{top_k}', fontsize=12)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    save_path = 'training_curves.png'
    plt.savefig(save_path)
    print(f"\n训练曲线图已保存到: {save_path}")


def train():
    print("--- 步骤 1: 数据预处理 ---")
    train_dataset, test_dataset, num_items, item_map = preprocess_data(
        config.train_path, config.test_path, config.max_length
    )

    idx_to_item_id = {idx: original_id for original_id, idx in item_map.items()}

    # 划分训练集和验证集
    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size],
                                            generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_subset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=config.batch_size, shuffle=False)

    print("数据预处理完成。")
    print(f"物品总数 (含padding): {num_items}")
    print(f"训练集大小: {len(train_subset)}")
    print(f"验证集大小: {len(val_subset)}")

    print("\n--- 步骤 2: 加载Gemma预训练嵌入 ---")
    pretrained_embeddings = load_gemma_embeddings_as_matrix(
        item_map, config.gemma_embeddings_path, config.hidden_units
    )

    print("\n--- 步骤 3: 初始化模型和优化器 ---")
    model = SASRec(
        num_items,
        config.hidden_units,
        config.num_heads,
        config.num_blocks,
        config.max_length,
        config.dropout_rate,
        device,
        pretrained_embeddings=pretrained_embeddings  # 将Gemma嵌入传入
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # 交叉熵损失函数，忽略padding_idx=0
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_mrr = -1.0
    train_losses = []
    val_mrrs = []

    print("\n--- 步骤 4: 开始训练 ---")
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")
        for user_ids, sequences, targets in progress_bar:
            sequences, targets = sequences.to(device), targets.to(device)

            optimizer.zero_grad()

            logits = model(sequences)  # 直接调用forward

            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch + 1}/{config.num_epochs} - 平均训练损失: {avg_loss:.4f}")

        # --- 评估阶段 ---
        if (epoch + 1) % config.eval_interval == 0:
            model.eval()
            total_mrr = 0.0
            val_count = 0
            with torch.no_grad():
                for user_ids, sequences, targets in tqdm(val_loader, desc="评估中"):
                    sequences = sequences.to(device)

                    logits = model.predict(sequences)

                    # 过滤掉历史物品
                    history_mask = torch.zeros_like(logits, dtype=torch.bool)
                    for i in range(sequences.shape[0]):
                        history_items = sequences[i][sequences[i] != 0].tolist()
                        history_mask[i, history_items] = True
                    logits[history_mask] = -torch.inf

                    _, top_k_indices = torch.topk(logits, config.top_k, dim=1)

                    # 将预测和目标的索引转换回原始ID
                    predicted_ids = [[idx_to_item_id.get(idx.item()) for idx in user_preds] for user_preds in
                                     top_k_indices]
                    target_ids = [idx_to_item_id.get(t.item()) for t in targets]

                    total_mrr += calculate_mrr_at_k(predicted_ids, target_ids, k=config.top_k)
                    val_count += len(user_ids)

            avg_val_mrr = total_mrr / val_count
            val_mrrs.append(avg_val_mrr)
            print(f"验证集 MRR@{config.top_k}: {avg_val_mrr:.4f}")

            if avg_val_mrr > best_mrr:
                best_mrr = avg_val_mrr
                torch.save(model.state_dict(), config.model_save_path)
                print(f"发现更优模型，已保存到 {config.model_save_path} (MRR: {best_mrr:.4f})")
    print("训练完成。")
    plot_training_curves(train_losses, val_mrrs, config.eval_interval, config.top_k)


def predict():
    """
    使用与训练时评估逻辑完全相同的方法，为测试集生成预测结果。
    """
    print("\n--- 步骤 5: 生成最终预测结果 (使用标准SASRec预测方法) ---")

    # 1. 加载数据和映射关系 (与train函数开头相同)
    train_dataset, test_dataset, num_items, item_map = preprocess_data(
        config.train_path, config.test_path, config.max_length
    )
    idx_to_item_id = {idx: original_id for original_id, idx in item_map.items()}
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # 2. 初始化模型
    model = SASRec(
        num_items, config.hidden_units, config.num_heads, config.num_blocks,
        config.max_length, config.dropout_rate, device
    ).to(device)

    # 3. 加载训练好的最优模型权重
    if os.path.exists(config.model_save_path):
        # 增加 weights_only=True 参数以提高安全性
        model.load_state_dict(torch.load(config.model_save_path, map_location=device, weights_only=True))
        print(f"已从 {config.model_save_path} 加载最优模型。")
    else:
        print("警告: 未找到已训练的模型。请先运行训练。")
        return

    # 4. 执行预测
    model.eval()
    predictions = []
    with torch.no_grad():
        for user_ids, sequences in tqdm(test_loader, desc="预测中"):
            sequences = sequences.to(device)

            # a. 获取模型输出的原始分数 (logits)
            logits = model.predict(sequences)

            # b. 过滤掉用户历史中已经存在的物品
            history_mask = torch.zeros_like(logits, dtype=torch.bool)
            for i in range(sequences.shape[0]):
                history_items = sequences[i][sequences[i] != 0].tolist()
                history_mask[i, history_items] = True
            logits[history_mask] = -torch.inf

            # c. 获取分数最高的 top-k 物品的索引
            _, top_k_indices = torch.topk(logits, config.top_k, dim=1)

            # d. 整理并格式化结果
            for i in range(user_ids.shape[0]):
                user_id = user_ids[i].item()
                # 将索引转换回原始的物品ID
                predicted_items = [idx_to_item_id.get(idx.item(), 0) for idx in top_k_indices[i]]
                # 格式化为官方要求的字符串
                predictions.append({"user_id": user_id, "item_id": f"[{','.join(map(str, predicted_items))}]"})

    # 5. 保存结果到CSV文件
    prediction_df = pd.DataFrame(predictions)
    prediction_df.to_csv(config.prediction_output_path, index=False)
    print(f"预测结果已保存到 {config.prediction_output_path}")


if __name__ == '__main__':
    if torch.cuda.is_available():
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("使用CPU。")

    # 标准流程：先训练，再预测
    train()
    predict()
