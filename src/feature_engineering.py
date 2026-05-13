"""
特征工程：WOE编码、IV筛选、最优分箱
评分卡建模的核心环节
"""

import pandas as pd
import numpy as np
from scipy.stats import chi2
from sklearn.model_selection import train_test_split
import os
import warnings

warnings.filterwarnings("ignore")

from load_data import load_data

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """重命名列为标准英文名"""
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
    return df.rename(columns=col_map)


def clean_outliers(df: pd.DataFrame, cols: list, method="clip", multiplier=5.0):
    """
    异常值处理
    method='clip': 用 IQR 倍数截断
    method='remove': 删除异常值
    """
    df_clean = df.copy()
    for col in cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR

        if method == "clip":
            df_clean[col] = df_clean[col].clip(lower, upper)
        elif method == "remove":
            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]

    print(f"异常值处理完成 (method={method}, multiplier={multiplier})")
    return df_clean


def chi_merge_bins(
    df: pd.DataFrame, feature: str, target: str, max_bins: int = 5
) -> list:
    """
    卡方分箱：自底向上的合并方法
    返回分箱边界列表
    """
    # 先等频分箱作为初始箱
    n_initial = min(20, df[feature].nunique())
    if n_initial <= max_bins:
        # 如果取值太少，直接用原始值
        bins = sorted(df[feature].unique())
        return [(b, b) for b in bins]  # 每个值单独一箱

    df_bin = df.copy()
    df_bin["bin"] = pd.qcut(
        df[feature], q=n_initial, duplicates="drop", labels=False
    )

    while True:
        bin_counts = df_bin.groupby("bin")[target].agg(["sum", "count"])
        bin_counts.columns = ["bad", "total"]
        bin_counts["good"] = bin_counts["total"] - bin_counts["bad"]

        if len(bin_counts) <= max_bins:
            break

        # 计算相邻箱的卡方值
        min_chi2 = float("inf")
        min_idx = None
        for i in range(len(bin_counts) - 1):
            row_a = bin_counts.iloc[i][["good", "bad"]].values
            row_b = bin_counts.iloc[i + 1][["good", "bad"]].values
            total = row_a + row_b
            expected_a = total * (row_a.sum() / total.sum())
            expected_b = total * (row_b.sum() / total.sum())
            chi2_val = np.sum((row_a - expected_a) ** 2 / (expected_a + 1e-10)) + \
                       np.sum((row_b - expected_b) ** 2 / (expected_b + 1e-10))
            if chi2_val < min_chi2:
                min_chi2 = chi2_val
                min_idx = i

        if min_idx is not None:
            # 合并最小卡方值的两个相邻箱
            df_bin["bin"] = df_bin["bin"].replace(
                {bin_counts.index[min_idx + 1]: bin_counts.index[min_idx]}
            )

    # 返回分箱边界
    bin_labels = sorted(df_bin["bin"].unique())
    boundaries = []
    for label in bin_labels:
        vals = df.loc[df_bin["bin"] == label, feature]
        boundaries.append((vals.min(), vals.max()))

    return boundaries


def calc_woe_iv(df: pd.DataFrame, feature: str, target: str, bins: list = None) -> pd.DataFrame:
    """
    计算 WOE（Weight of Evidence）和 IV（Information Value）
    WOE = ln(好样本占比 / 坏样本占比)
    IV = Σ (好占比 - 坏占比) * WOE
    """
    if bins is not None:
        # 根据分箱边界分箱
        labels = range(len(bins))
        # 对每个样本找到它属于哪个箱
        def find_bin(x):
            for i, (lo, hi) in enumerate(bins):
                if lo <= x <= hi:
                    return i
            return len(bins) - 1

        df_bin = df.copy()
        df_bin["bin"] = df_bin[feature].apply(find_bin)
    else:
        df_bin = df.copy()
        df_bin["bin"] = df_bin[feature]

    # 计算每个箱的好坏样本
    grouped = df_bin.groupby("bin")[target].agg(["sum", "count"])
    grouped.columns = ["bad", "total"]
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_bad = grouped["bad"].sum()
    total_good = grouped["good"].sum()

    # WOE
    good_pct = grouped["good"] / total_good
    bad_pct = grouped["bad"] / total_bad
    # 加一个小常数避免除零
    grouped["good_pct"] = good_pct
    grouped["bad_pct"] = bad_pct
    grouped["WOE"] = np.log((good_pct + 1e-10) / (bad_pct + 1e-10))
    grouped["IV_contrib"] = (good_pct - bad_pct) * grouped["WOE"]
    grouped["total_IV"] = grouped["IV_contrib"].sum()

    return grouped


def select_features_by_iv(df: pd.DataFrame, target: str, iv_threshold: float = 0.02):
    """
    根据 IV 值筛选特征
    IV < 0.02: 无预测力
    0.02-0.1: 弱
    0.1-0.3: 中等
    > 0.3: 强
    """
    feature_cols = [c for c in df.columns if c != target]
    iv_scores = {}

    # 对类别特征直接计算，对连续特征先等频分箱
    cat_features = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    num_features = [c for c in feature_cols if c not in cat_features]

    for col in cat_features:
        if col in df.columns:
            result = calc_woe_iv(df, col, target)
            iv_scores[col] = result.iloc[0]["total_IV"]

    for col in num_features:
        if col in df.columns:
            # 等频分 10 箱后计算 IV
            df_temp = df.copy()
            try:
                df_temp["_bin"] = pd.qcut(df_temp[col], q=10, duplicates="drop", labels=False)
                result = calc_woe_iv(df_temp, "_bin", target)
                iv_scores[col] = result.iloc[0]["total_IV"]
            except Exception:
                iv_scores[col] = 0.0

    iv_df = pd.DataFrame(list(iv_scores.items()), columns=["feature", "IV"])
    iv_df = iv_df.sort_values("IV", ascending=False)

    print(f"\n【IV 值排序】")
    print(iv_df.to_string(index=False))

    selected = iv_df[iv_df["IV"] >= iv_threshold]["feature"].tolist()
    print(f"\nIV >= {iv_threshold} 的特征 ({len(selected)} 个): {selected}")
    print(f"IV < {iv_threshold} 的特征 ({len(iv_df) - len(selected)} 个): "
          f"{iv_df[iv_df['IV'] < iv_threshold]['feature'].tolist()}")

    return selected, iv_df


if __name__ == "__main__":
    # 加载数据
    df = load_data()
    df = rename_columns(df)

    target = "DEFAULT"

    # 1. 特征筛选
    print("=" * 60)
    print("【第一步：IV 特征筛选】")
    selected_features, iv_df = select_features_by_iv(df, target, iv_threshold=0.02)

    # 保存 IV 结果
    iv_df.to_csv(os.path.join(OUTPUT_DIR, "iv_scores.csv"), index=False)

    # 3. 数据划分
    X = df[selected_features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"\n训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # 合并回目标变量用于后续 WOE 计算
    train = X_train.copy()
    train[target] = y_train

    test = X_test.copy()
    test[target] = y_test

    print("\n特征工程完成！")
    print(f"入模特征: {selected_features}")
