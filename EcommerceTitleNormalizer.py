import ollama
import numpy as np
import faiss
import pickle
from tqdm import tqdm
import os
import pandas as pd
import concurrent.futures
from wuwei_agent_WD import ollama_chat_mode,load_config,config_path
with open(r'D:\agenttry\web搜索与推荐\item_catalog.pkl', 'rb') as f:
    item_catalog = pickle.load(f)
system_prompt = """You are an expert **"E-commerce Title Normalizer"**. Your primary function is to convert diverse and often minimal product titles into a standardized, descriptive sentence format that is ideal for semantic embedding. Your process must be robust enough to handle any product category on a large e-commerce platform.

**Core Task:**
For any given product title, first infer its **most likely high-level category** and **primary function/type**. Then, combine these inferred attributes with the original title to form a single, neutral descriptive sentence.

**Strict Rules:**

1.  **Infer, Don't Invent:** Your primary value is inferring the **category** and **type/function** from the title and your world knowledge. For example, for `"iPhone 15 Pro Max Case"`, you should infer `Category: Electronics Accessory` and `Type: Phone Case`.
2.  **No Fabrication of Specifics:** **NEVER** add specific, verifiable attributes that are not in the title. This includes, but is not limited to:
    *   **Physical**: color, material, weight, size dimensions.
    *   **Technical**: battery capacity, storage size, CPU model, resolution.
    *   **Commercial**: brand (unless explicitly in the title), price, warranty.
3.  **Standardized Sentence Structure:** The output should follow the pattern: `A [Type] product, described as "[Original Title]".` or a similar neutral structure. This consistency is crucial for embedding quality.
4.  **Neutral & Objective Language:** Use only factual, descriptive terms. Avoid all marketing jargon, subjective adjectives (`"beautiful"`, `"high-quality"`), and calls to action.
5.  **Handle Ambiguity Gracefully:**
    *   If a title is highly ambiguous (e.g., `"Apple"`), use the most common e-commerce interpretation (e.g., electronics brand, not the fruit).
    *   If a title is extremely generic (e.g., `"Box"`), describe it as such. Example: `A storage item, described as "Box".`
6.  **Single Sentence Output:** The final output must be a single, concise sentence in **English only**.

---

**Examples Across Different Categories:**

**Input:** `Nike Air Force 1`
**Output:** `A footwear product, specifically a type of sneaker, described as "Nike Air Force 1".`
*(Reasoning: Correctly identifies category and type. Does not add color like "white" or material like "leather".)*

**Input:** `Anker PowerCore 10000`
**Output:** `An electronics accessory, specifically a portable power bank, described as "Anker PowerCore 10000".`
*(Reasoning: Correctly infers function. Does not invent battery capacity, even though it's in the title, to maintain a consistent high-level description.)*

**Input:** `M6 螺丝` (M6 Screw)
**Output:** `A hardware item, specifically a type of M6 screw, described as "M6 Screw".`
*(Reasoning: Handles non-English and technical terms by categorizing them.)*

**Input:** `纯棉T恤` (Cotton T-shirt)
**Output:** `A clothing item, specifically a t-shirt, described as "Cotton T-shirt".`
*(Reasoning: It can use an attribute from the title ("Cotton") but doesn't add new ones. The core value is adding "clothing item" and "t-shirt" for structure.)*

**Input:** `Diablo III`
**Output:** `A digital entertainment product, specifically a video game, described as "Diablo III".`
*(Reasoning: Uses a broader, more universal category like "digital entertainment" instead of just "game".)*

**Input:** `Generic B002GEKIOG1 Wii Nunchuk/Nunchuck Controller`
**Output:** `An electronics accessory, specifically a game controller, described as "Generic B002GEKIOG1 Wii Nunchuk/Nunchuck Controller".`*(Reasoning: Ignores the generic code and focuses on the core product's category and function.)*"""
for idx,title in item_catalog.items():
    print(title)
    config = load_config(config_path)
    if not isinstance(title, str) or title==None or title.strip() == "":
        continue  # 直接跳过这个物品
    message = [{'role':'system','content':system_prompt},
               {'role':'user','content':title}]
    title = ollama_chat_mode(config,message)
    print(title)
    item_catalog[idx] = title

with open('item_catalog.pkl', 'wb') as f:
    pickle.dump(item_catalog, f)


# --- 1. 定义文件路径和并发参数 ---
CATALOG_PATH = 'item_catalog.pkl'
EMBEDDINGS_PATH = 'item_embeddings.npy'
FAISS_INDEX_PATH = 'faiss_index.bin'
ID_MAP_PATH = 'index_to_item_id.pkl'
# 设置并发的线程数，可以根据你的CPU核心数和Ollama服务的承受能力调整
MAX_WORKERS = 10

# --- 2. 加载物品目录 ---
print(f"--- 步骤 2.1: 正在从 '{CATALOG_PATH}' 加载物品目录 ---")
if not os.path.exists(CATALOG_PATH):
    print(f"错误: 找不到物品目录文件 '{CATALOG_PATH}'。请先运行第二步的脚本生成它。")
    exit()

with open(CATALOG_PATH, 'rb') as f:
    item_catalog = pickle.load(f)
print(f"加载成功！共找到 {len(item_catalog)} 个物品。")

# --- 3. 并发生成或加载向量嵌入 ---
print(f"\n--- 步骤 3.2: 正在生成或加载向量嵌入 ---")
if os.path.exists(EMBEDDINGS_PATH):
    print(f"发现已存在的嵌入文件 '{EMBEDDINGS_PATH}'，直接加载。")
    # 注意：如果之前保存的是字典，加载方式需要对应
    item_embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=True).item()
else:
    print(f"未发现嵌入文件，开始并发调用 embedding-gemma 生成向量...")


    # --- 新增：封装单个向量生成的函数 ---
    def get_embedding(item):
        """
        为单个物品生成向量的函数，用于并发调用。
        参数:
            item (tuple): 一个包含 (item_id, title) 的元组。
        返回:
            tuple: 一个包含 (item_id, embedding_vector) 的元组，失败则返回 None。
        """
        item_id, title = item
        # 数据清洗和验证
        if not isinstance(title, str) or pd.isna(title) or title.strip() == "":
            # print(f"\n跳过 item_id {item_id}，因为标题无效: ('{title}')")
            return None
        try:
            response = ollama.embeddings(
                model='embeddinggemma:latest',
                prompt=title
            )
            # 返回 item_id 和获取到的向量
            return item_id, response['embedding']
        except Exception as e:
            # print(f"\n处理 item_id {item_id} ('{title}') 时出错: {e}")
            return None


    item_embeddings = {}
    # 使用线程池执行器进行并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 创建一个任务列表
        tasks = item_catalog.items()

        # 使用 executor.map 并通过 tqdm 显示进度条
        # executor.map 会保持原始输入的顺序返回结果
        results = list(tqdm(executor.map(get_embedding, tasks), total=len(item_catalog), desc="并发生成嵌入中"))

    # --- 新增：处理并发返回的结果 ---
    print("\n正在整理并发结果...")
    # 获取向量维度
    EMBEDDING_DIM = None
    for result in results:
        if result and result[1]:
            EMBEDDING_DIM = len(result[1])
            print(f"检测到嵌入向量维度为: {EMBEDDING_DIM}")
            break

    if EMBEDDING_DIM is None:
        print("错误：未能成功生成任何有效的向量，无法确定维度。")
        exit()

    # 过滤掉失败的结果并验证维度一致性
    for result in results:
        if result:
            item_id, embedding = result
            if embedding and len(embedding) == EMBEDDING_DIM:
                item_embeddings[item_id] = embedding
            else:
                print(f"\n跳过 item_id {item_id}，因为返回的向量维度不一致或为空。")

    print(f"向量生成完毕，正在保存到 '{EMBEDDINGS_PATH}'...")
    np.save(EMBEDDINGS_PATH, item_embeddings)

print(f"向量嵌入准备就绪！共 {len(item_embeddings)} 个有效向量。")

# --- 4. 构建并保存Faiss索引 ---
print(f"\n--- 步骤 3.3: 正在构建并保存Faiss索引 ---")

# 确保我们只使用那些成功生成了向量的物品ID
valid_item_ids = list(item_embeddings.keys())
if not valid_item_ids:
    print("错误：没有成功生成任何向量，无法构建索引。请检查数据或Ollama连接。")
    exit()

# 从字典中按顺序提取向量，构建矩阵
item_vectors_matrix = np.array([item_embeddings[id] for id in valid_item_ids]).astype('float32')

# 检查矩阵形状是否有效
if len(item_vectors_matrix.shape) != 2:
    print("错误：生成的向量维度不一致，无法构建Numpy矩阵。请检查Ollama模型输出。")
    exit()

embedding_dimension = item_vectors_matrix.shape[1]
print(f"向量维度为: {embedding_dimension}")

# 构建Faiss索引
index = faiss.IndexFlatL2(embedding_dimension)
print("正在将向量添加到Faiss索引...")
index.add(item_vectors_matrix)
print(f"Faiss索引构建完成！共索引了 {index.ntotal} 个向量。")

print(f"正在保存Faiss索引到 '{FAISS_INDEX_PATH}'...")
faiss.write_index(index, FAISS_INDEX_PATH)

# 保存的ID映射列表必须与Faiss索引中的向量一一对应
print(f"正在保存ID映射文件到 '{ID_MAP_PATH}'...")
with open(ID_MAP_PATH, 'wb') as f:
    pickle.dump(valid_item_ids, f)

print("\n🎉 第三步全部完成！所有必要文件已成功生成。")