"""
探索性数据分析
对 Default of Credit Card Clients 进行 EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings("ignore")

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

from load_data import load_data

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """重命名列为可读性更好的英文名"""
    col_map = {
        "LIMIT_BAL": "LIMIT_BAL",
        "SEX": "SEX",
        "EDUCATION": "EDUCATION",
        "MARRIAGE": "MARRIAGE",
        "AGE": "AGE",
        "PAY_0": "PAY_0",
        "PAY_2": "PAY_2",
        "PAY_3": "PAY_3",
        "PAY_4": "PAY_4",
        "PAY_5": "PAY_5",
        "PAY_6": "PAY_6",
        "BILL_AMT1": "BILL_AMT1",
        "BILL_AMT2": "BILL_AMT2",
        "BILL_AMT3": "BILL_AMT3",
        "BILL_AMT4": "BILL_AMT4",
        "BILL_AMT5": "BILL_AMT5",
        "BILL_AMT6": "BILL_AMT6",
        "PAY_AMT1": "PAY_AMT1",
        "PAY_AMT2": "PAY_AMT2",
        "PAY_AMT3": "PAY_AMT3",
        "PAY_AMT4": "PAY_AMT4",
        "PAY_AMT5": "PAY_AMT5",
        "PAY_AMT6": "PAY_AMT6",
        "default payment next month": "DEFAULT",
    }
    df = df.rename(columns=col_map)
    return df


def basic_info(df: pd.DataFrame):
    """基本信息统计"""
    print("=" * 60)
    print("【基本信息】")
    print(f"样本数: {df.shape[0]}, 特征数: {df.shape[1] - 1}")
    print(f"\n前5行:")
    print(df.head())
    print(f"\n数据类型:")
    print(df.dtypes)
    print(f"\n缺失值统计:")
    print(df.isnull().sum())
    print(f"\n基本统计量:")
    print(df.describe())


def target_analysis(df: pd.DataFrame):
    """目标变量分布"""
    target_col = df.columns[-1]
    print("=" * 60)
    print("【目标变量分布】")
    dist = df[target_col].value_counts()
    dist_pct = df[target_col].value_counts(normalize=True)
    print(pd.concat([dist, dist_pct], axis=1, keys=["计数", "占比"]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # 饼图
    df[target_col].value_counts().plot(
        kind="pie", autopct="%1.1f%%", ax=axes[0], labels=["正常 (0)", "违约 (1)"]
    )
    axes[0].set_ylabel("")
    axes[0].set_title("目标变量分布")

    # 柱状图
    sns.countplot(x=target_col, data=df, ax=axes[1])
    axes[1].set_xticklabels(["正常 (0)", "违约 (1)"])
    axes[1].set_title("目标变量计数")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "target_distribution.png"), dpi=150)
    plt.close()


def numerical_analysis(df: pd.DataFrame):
    """数值特征分析"""
    target_col = df.columns[-1]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != target_col]

    # 相关性矩阵
    plt.figure(figsize=(16, 14))
    corr = df[num_cols + [target_col]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True
    )
    plt.title("特征相关性矩阵", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()

    # 与目标变量的相关性排序
    target_corr = corr[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    print("=" * 60)
    print("【与目标变量的相关性（按绝对值排序）】")
    print(target_corr)


def demographic_analysis(df: pd.DataFrame):
    """人口统计特征分析"""
    target_col = df.columns[-1]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # 性别
    ax = axes[0, 0]
    sns.countplot(x="SEX", hue=target_col, data=df, ax=ax)
    ax.set_xticklabels(["男", "女"])
    ax.set_title("性别 vs 违约")

    # 教育
    ax = axes[0, 1]
    sns.countplot(x="EDUCATION", hue=target_col, data=df, ax=ax)
    ax.set_title("教育水平 vs 违约")

    # 婚姻
    ax = axes[0, 2]
    sns.countplot(x="MARRIAGE", hue=target_col, data=df, ax=ax)
    ax.set_xticklabels(["未知", "已婚", "单身", "其他"])
    ax.set_title("婚姻状况 vs 违约")

    # 年龄分布
    ax = axes[1, 0]
    for label in [0, 1]:
        subset = df[df[target_col] == label]
        ax.hist(subset["AGE"], bins=30, alpha=0.5, label=f"{'正常' if label==0 else '违约'}")
    ax.set_xlabel("年龄")
    ax.set_ylabel("频数")
    ax.legend()
    ax.set_title("年龄分布")

    # 信用额度分布
    ax = axes[1, 1]
    for label in [0, 1]:
        subset = df[df[target_col] == label]
        ax.hist(
            np.log1p(subset["LIMIT_BAL"]), bins=30, alpha=0.5, 
            label=f"{'正常' if label==0 else '违约'}"
        )
    ax.set_xlabel("信用额度 (log)")
    ax.set_ylabel("频数")
    ax.legend()
    ax.set_title("信用额度分布 (log变换)")

    # 违约率 vs 信用额度（分箱）
    ax = axes[1, 2]
    df["LIMIT_BAL_BIN"] = pd.qcut(df["LIMIT_BAL"], q=10, duplicates="drop")
    default_rate = df.groupby("LIMIT_BAL_BIN", observed=True)[target_col].mean()
    default_rate.plot(kind="bar", ax=ax)
    ax.set_xlabel("信用额度十分位")
    ax.set_ylabel("违约率")
    ax.set_title("信用额度分箱 vs 违约率")
    df.drop(columns=["LIMIT_BAL_BIN"], inplace=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "demographic_analysis.png"), dpi=150)
    plt.close()


def payment_history_analysis(df: pd.DataFrame):
    """还款历史分析"""
    target_col = df.columns[-1]
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(pay_cols):
        ax = axes[i]
        # 按还款状态汇总违约率
        default_rate = df.groupby(col)[target_col].mean()
        default_rate.plot(kind="bar", ax=ax)
        ax.set_xlabel(f"{col} (还款状态)")
        ax.set_ylabel("违约率")
        ax.set_title(f"{col} vs 违约率")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "payment_history.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    # 加载数据
    df = load_data()
    df = rename_columns(df)

    # 基础信息
    basic_info(df)

    # 目标分布
    target_analysis(df)

    # 人口统计
    demographic_analysis(df)

    # 还款历史
    payment_history_analysis(df)

    # 相关性分析
    numerical_analysis(df)

    print(f"\nEDA 完成！图表已保存到 {OUTPUT_DIR}")
