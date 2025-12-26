# dataloader.py

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import ast
from tqdm import tqdm


class SASRecDataset(Dataset):
    # ... (这部分代码与您提供的完全相同，无需修改)
    def __init__(self, data, item_map, max_length):
        self.data = data
        self.item_map = item_map
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        user_id = row['user_id']
        history_item_ids = row['history_item_id']

        if isinstance(history_item_ids, str):
            history_item_ids = ast.literal_eval(history_item_ids)

        mapped_history_item_ids = [self.item_map.get(item_id, 0) for item_id in history_item_ids]

        if len(mapped_history_item_ids) > self.max_length:
            mapped_history_item_ids = mapped_history_item_ids[-self.max_length:]
        while len(mapped_history_item_ids) < self.max_length:
            mapped_history_item_ids.insert(0, 0)

        sequence = torch.tensor(mapped_history_item_ids, dtype=torch.long)

        if 'item_id' in row.index:
            target_item_id = row['item_id']
            mapped_target_item_id = self.item_map.get(target_item_id, 0)
            target = torch.tensor(mapped_target_item_id, dtype=torch.long)
            return user_id, sequence, target
        else:
            return user_id, sequence


def preprocess_data(train_path, test_path, max_length=50):
    # ... (这部分代码与您提供的几乎相同，仅修正列名)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    all_item_ids = set()

    # 使用 ast.literal_eval 安全地转换字符串列表
    for col in ['history_item_id']:
        train_df[col] = train_df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        test_df[col] = test_df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    for _, row in train_df.iterrows():
        all_item_ids.update(row['history_item_id'])
        all_item_ids.add(row['item_id'])

    for _, row in test_df.iterrows():
        all_item_ids.update(row['history_item_id'])

    unique_item_ids = sorted(list(all_item_ids))
    item_map = {item_id: i + 1 for i, item_id in enumerate(unique_item_ids)}
    num_items = len(item_map) + 1

    train_dataset = SASRecDataset(train_df, item_map, max_length)
    test_dataset = SASRecDataset(test_df, item_map, max_length)

    return train_dataset, test_dataset, num_items, item_map


# ====================================================================
# ======================= 新增的关键函数 ============================
# ====================================================================
def load_gemma_embeddings_as_matrix(item_map, gemma_embeddings_path, hidden_units):
    """
    加载Gemma嵌入，并根据item_map的顺序构建一个权重矩阵。
    """
    print(f"正在从 {gemma_embeddings_path} 加载Gemma嵌入...")
    try:
        gemma_embeddings = np.load(gemma_embeddings_path, allow_pickle=True).item()
    except FileNotFoundError:
        print(f"错误: 找不到Gemma嵌入文件 '{gemma_embeddings_path}'。")
        print("请先运行第三步的脚本生成它，或者将其放在正确的路径下。")
        exit()

    num_items = len(item_map) + 1  # +1 for padding
    embedding_matrix = np.random.normal(scale=0.02, size=(num_items, hidden_units))
    embedding_matrix[0] = 0  # padding embedding设为0

    print("正在构建预训练嵌入权重矩阵...")
    initialized_count = 0
    for original_id, mapped_idx in tqdm(item_map.items()):
        if original_id in gemma_embeddings:
            embedding_matrix[mapped_idx] = gemma_embeddings[original_id]
            initialized_count += 1

    print(f"权重矩阵构建完成。总共 {len(item_map)} 个物品，其中 {initialized_count} 个成功从Gemma加载了嵌入。")
    return embedding_matrix