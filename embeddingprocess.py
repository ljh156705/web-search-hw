import ollama
import numpy as np
import faiss
import pickle
from tqdm import tqdm
import os
import pandas as pd
# --- 1. 定义文件路径 ---
CATALOG_PATH = 'item_catalog.pkl'
EMBEDDINGS_PATH = 'item_embeddings2.npy'
FAISS_INDEX_PATH = 'faiss_index.bin'
ID_MAP_PATH = 'index_to_item_id.pkl'

# --- 2. 加载物品目录 ---
print(f"--- 步骤 2.1: 正在从 '{CATALOG_PATH}' 加载物品目录 ---")
if not os.path.exists(CATALOG_PATH):
    print(f"错误: 找不到物品目录文件 '{CATALOG_PATH}'。请先运行第二步的脚本生成它。")
    exit()

with open(CATALOG_PATH, 'rb') as f:
    item_catalog = pickle.load(f)
print(f"加载成功！共找到 {len(item_catalog)} 个物品。")

# --- 3. 生成或加载向量嵌入 (已修正) ---
print(f"\n--- 步骤 3.2: 正在生成或加载向量嵌入 ---")
if os.path.exists(EMBEDDINGS_PATH):
    print(f"发现已存在的嵌入文件 '{EMBEDDINGS_PATH}'，直接加载。")
    item_embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=True).item()
else:
    print(f"未发现嵌入文件，开始调用 bge-large 生成向量...")
    item_embeddings = {}
    # 假设gemma模型的向量维度是2048，如果不是请修改
    # 我们可以先获取一次维度
    try:
        response = ollama.embeddings(model='embeddinggemma:latest', prompt='test')
        EMBEDDING_DIM = len(response['embedding'])
        print(f"检测到嵌入向量维度为: {EMBEDDING_DIM}")
    except Exception as e:
        print(f"无法自动检测向量维度，将使用默认值2048。错误: {e}")
        EMBEDDING_DIM = 2048

    for item_id, title in tqdm(item_catalog.items(), desc="生成嵌入中"):
        # 核心修正：数据清洗和验证
        # 确保 title 是一个非空的字符串
        if not isinstance(title, str) or pd.isna(title) or title.strip() == "":
            print(f"\n跳过 item_id {item_id}，因为标题无效: ('{title}')")
            continue  # 直接跳过这个物品

        try:
            response = ollama.embeddings(
                model='embeddinggemma:latest',
                prompt=title
            )
            # 确保返回的向量维度正确
            if len(response['embedding']) == EMBEDDING_DIM:
                item_embeddings[item_id] = response['embedding']
            else:
                print(f"\n跳过 item_id {item_id}，因为返回的向量维度不一致: {len(response['embedding'])}")

        except Exception as e:
            print(f"\n处理 item_id {item_id} ('{title}') 时出错: {e}")
            # 我们选择直接跳过出错的物品，而不是填充零向量，以保证数据质量

    print(f"向量生成完毕，正在保存到 '{EMBEDDINGS_PATH}'...")
    np.save(EMBEDDINGS_PATH, item_embeddings)

print(f"向量嵌入准备就绪！共 {len(item_embeddings)} 个有效向量。")

# --- 4. 构建并保存Faiss索引 (已修正) ---
print(f"\n--- 步骤 3.3: 正在构建并保存Faiss索引 ---")

# 关键修正：确保我们只使用那些成功生成了向量的物品ID
valid_item_ids = list(item_embeddings.keys())
if not valid_item_ids:
    print("错误：没有成功生成任何向量，无法构建索引。请检查数据或Ollama连接。")
    exit()

item_vectors_matrix = np.array([item_embeddings[id] for id in valid_item_ids]).astype('float32')

# 检查矩阵形状是否一致
if len(item_vectors_matrix.shape) != 2:
    print("错误：生成的向量维度不一致，无法构建Numpy矩阵。请检查Ollama模型输出。")
    # 进一步调试
    # for i, id in enumerate(valid_item_ids):
    #     if len(item_embeddings[id]) != EMBEDDING_DIM:
    #         print(f"ID {id} 的向量长度为 {len(item_embeddings[id])}")
    exit()

embedding_dimension = item_vectors_matrix.shape[1]
print(f"向量维度为: {embedding_dimension}")

index = faiss.IndexFlatL2(embedding_dimension)
print("正在将向量添加到Faiss索引...")
index.add(item_vectors_matrix)
print(f"Faiss索引构建完成！共索引了 {index.ntotal} 个向量。")

print(f"正在保存Faiss索引到 '{FAISS_INDEX_PATH}'...")
faiss.write_index(index, FAISS_INDEX_PATH)

# 关键修正：保存的ID映射列表必须与Faiss索引中的向量一一对应
print(f"正在保存ID映射文件到 '{ID_MAP_PATH}'...")
with open(ID_MAP_PATH, 'wb') as f:
    pickle.dump(valid_item_ids, f)

print("\n🎉 第三步全部完成！所有必要文件已成功生成。")