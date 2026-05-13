"""
数据加载脚本
从 UCI 加载 Default of Credit Card Clients 数据集
"""

import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RAW_PATH = os.path.join(DATA_DIR, "default_of_credit_card_clients.xls")


def load_from_uci() -> pd.DataFrame:
    """通过 ucimlrepo 加载数据集"""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=350)
    df = dataset.data.original
    return df


def load_from_local() -> pd.DataFrame:
    """从本地 xls 文件加载"""
    df = pd.read_excel(RAW_PATH, header=1)
    return df


def load_data() -> pd.DataFrame:
    """加载数据：优先本地，回退到 UCI 在线"""
    if os.path.exists(RAW_PATH):
        print(f"从本地文件加载: {RAW_PATH}")
        df = load_from_local()
    else:
        print("本地文件不存在，从 UCI 在线加载...")
        df = load_from_uci()
        # 保存到本地
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_excel(RAW_PATH, index=False)
        print(f"已保存到: {RAW_PATH}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(f"数据集形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
    print(f"目标分布:\n{df.iloc[:, -1].value_counts(normalize=True)}")
    print(df.head())
