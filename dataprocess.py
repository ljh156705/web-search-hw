import pandas as pd
import ast
from tqdm import tqdm
import pickle

def build_item_id_to_title_map(train_path, test_path):
    """
    加载训练集和测试集，构建一个包含所有物品ID到其对应标题的映射字典。

    :param train_path: 训练集CSV文件路径
    :param test_path: 测试集CSV文件路径
    :return: 一个字典，键是原始item_id，值是item_title
    """
    print("正在加载 train.csv 和 test.csv...")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    except FileNotFoundError as e:
        print(f"错误: {e}. 请确保 '{train_path}' 和 '{test_path}' 文件在正确的目录下。")
        return None

    print("正在构建物品ID与标题的映射...")
    item_id_to_title = {}

    # --- 1. 从训练集提取 ---
    # 使用tqdm来显示处理进度
    for _, row in tqdm(train_df.iterrows(), total=train_df.shape[0], desc="处理训练集"):
        # a. 解析历史数据
        # 您的代码中已经处理了字符串到列表的转换，这里我们直接用
        try:
            history_ids = ast.literal_eval(row['history_item_id']) if isinstance(row['history_item_id'], str) else row[
                'history_item_id']
            history_titles = ast.literal_eval(row['history_item_title']) if isinstance(row['history_item_title'],
                                                                                       str) else row[
                'history_item_title']
        except (ValueError, SyntaxError):
            print(f"警告: 在训练集中跳过一行，因为无法解析列表: {row['history_item_id']}")
            continue

        # 添加历史物品到字典
        for item_id, title in zip(history_ids, history_titles):
            if item_id not in item_id_to_title:
                item_id_to_title[item_id] = title

        # b. 添加目标物品到字典
        target_id = row['item_id']
        target_title = row['item_title']
        if target_id not in item_id_to_title:
            item_id_to_title[target_id] = target_title

    # --- 2. 从测试集提取 ---
    # 这一步是为了确保没有遗漏任何只在测试集历史中出现的物品
    for _, row in tqdm(test_df.iterrows(), total=test_df.shape[0], desc="处理测试集"):
        try:
            history_ids = ast.literal_eval(row['history_item_id']) if isinstance(row['history_item_id'], str) else row[
                'history_item_id']
            history_titles = ast.literal_eval(row['history_item_title']) if isinstance(row['history_item_title'],
                                                                                       str) else row[
                'history_item_title']
        except (ValueError, SyntaxError):
            print(f"警告: 在测试集中跳过一行，因为无法解析列表: {row['history_item_id']}")
            continue

        for item_id, title in zip(history_ids, history_titles):
            if item_id not in item_id_to_title:
                item_id_to_title[item_id] = title

    return item_id_to_title


if __name__ == '__main__':
    train_path = 'train.csv'
    # 注意：您的文件名是 test1.csv
    test_path = 'test1.csv'

    # 构建我们需要的核心映射字典
    item_catalog = build_item_id_to_title_map(train_path, test_path)


    with open('item_catalog.pkl', 'wb') as f:
        pickle.dump(item_catalog, f)
    if item_catalog:
        print(f"\n构建完成！数据集中总共有 {len(item_catalog)} 个不重复的物品。")
        # 预览一下字典内容，验证是否正确
        print("\n字典内容预览 (前5项):")
        for i, (item_id, title) in enumerate(item_catalog.items()):
            if i >= 5:
                break
            print(f"  ID: {item_id}, Title: '{title}'")