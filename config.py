# config.py

import torch


class Config:
    # --- 文件路径 ---
    train_path = 'train.csv'
    test_path = 'test1.csv'  # 注意您的测试文件名
    prediction_output_path = 'prediction.csv'
    model_save_path = 'best_sasrec_model.pth'

    # --- Gemma 嵌入路径 ---
    # 这个文件需要您先运行第三步的脚本来生成
    gemma_embeddings_path = 'item_embeddings2.npy'

    # --- 模型超参数 ---
    # 关键：hidden_units 必须与 Gemma 向量的维度一致
    # embedding-gemma 的维度是 2048
    hidden_units = 768
    num_heads = 4  # 注意：hidden_units 必须能被 num_heads 整除
    num_blocks = 4
    max_length = 25
    dropout_rate = 0.115  # 可以适当增加dropout来防止过拟合

    # --- 训练超参数 ---
    lr = 0.000078
    weight_decay = 0.0334
    batch_size = 256  # 根据您的GPU显存调整
    num_epochs = 20
    eval_interval = 1  # 每个epoch都评估一次
    top_k = 10

    # --- 设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 创建一个配置实例供其他文件导入
config = Config()