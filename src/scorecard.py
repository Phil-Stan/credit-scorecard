"""
评分卡构建（完整流程）
行业标准做法：分箱 → WOE转换 → 在WOE上训练LR → 评分卡转换

公式：Score = offset - factor × ln(odds)
     ln(odds) = intercept + Σ(βᵢ × WOEᵢ)
     每箱得分 = -factor × βᵢ × WOE_i_j
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import os
import warnings
import json

warnings.filterwarnings("ignore")

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

from load_data import load_data

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def rename_columns(df):
    col_map = {
        "LIMIT_BAL": "LIMIT_BAL", "SEX": "SEX", "EDUCATION": "EDUCATION",
        "MARRIAGE": "MARRIAGE", "AGE": "AGE",
        "PAY_0": "PAY_0", "PAY_2": "PAY_2", "PAY_3": "PAY_3",
        "PAY_4": "PAY_4", "PAY_5": "PAY_5", "PAY_6": "PAY_6",
        "BILL_AMT1": "BILL_AMT1", "BILL_AMT2": "BILL_AMT2",
        "BILL_AMT3": "BILL_AMT3", "BILL_AMT4": "BILL_AMT4",
        "BILL_AMT5": "BILL_AMT5", "BILL_AMT6": "BILL_AMT6",
        "PAY_AMT1": "PAY_AMT1", "PAY_AMT2": "PAY_AMT2",
        "PAY_AMT3": "PAY_AMT3", "PAY_AMT4": "PAY_AMT4",
        "PAY_AMT5": "PAY_AMT5", "PAY_AMT6": "PAY_AMT6",
        "default payment next month": "DEFAULT",
    }
    df = df.rename(columns=col_map)
    # 处理类别异常值
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def bin_feature(df, feature, target, cat_features=None, n_bins=5):
    """
    对单个特征进行分箱
    类别特征：按原始值聚合
    数值特征：等频分箱
    返回分箱映射和分箱后的特征
    """
    if cat_features and feature in cat_features:
        # 类别特征，直接按原始值
        df_bin = df[[feature, target]].copy()
        df_bin["_bin"] = df_bin[feature]
        bin_edges = sorted(df_bin[feature].unique())
        return df_bin["_bin"], bin_edges
    else:
        # 数值特征，等频分箱
        df_bin = df[[feature, target]].copy()
        try:
            df_bin["_bin"], bin_edges = pd.qcut(
                df_bin[feature], q=n_bins, labels=False, retbins=True, duplicates="drop"
            )
            return df_bin["_bin"], bin_edges
        except Exception:
            # 如果分箱失败（取值太少），用原始值
            df_bin["_bin"] = df_bin[feature]
            bin_edges = sorted(df_bin[feature].unique())
            return df_bin["_bin"], bin_edges


def calc_woe_iv(df, feature, target, cat_features=None, n_bins=5):
    """
    计算WOE、IV并为每个样本生成WOE值
    返回：WOE字典（每箱→WOE值）、IV值、WOE映射后的特征列
    """
    cat = cat_features or []
    binned, bin_edges = bin_feature(df, feature, target, cat, n_bins)

    grouped = pd.DataFrame({
        "_bin": binned,
        target: df[target]
    }).groupby("_bin")[target].agg(["sum", "count"])
    grouped.columns = ["bad", "total"]
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_bad = grouped["bad"].sum()
    total_good = grouped["good"].sum()

    good_pct = grouped["good"] / total_good
    bad_pct = grouped["bad"] / total_bad
    grouped["WOE"] = np.log((good_pct + 1e-10) / (bad_pct + 1e-10))
    grouped["IV_contrib"] = (good_pct - bad_pct) * grouped["WOE"]
    iv = grouped["IV_contrib"].sum()

    woe_map = grouped["WOE"].to_dict()

    # 将每个样本映射到WOE值
    woe_col = binned.map(woe_map).fillna(0.0).values

    return woe_map, iv, woe_col, bin_edges, grouped[["bad", "good", "WOE"]]


def main():
    # ====== 1. 读取数据 ======
    df = load_data()
    df = rename_columns(df)
    target = "DEFAULT"

    # ====== 2. 加载IV筛选结果 ======
    iv_path = os.path.join(OUTPUT_DIR, "iv_scores.csv")
    if os.path.exists(iv_path):
        iv_df = pd.read_csv(iv_path)
        features = iv_df[iv_df["IV"] >= 0.02]["feature"].tolist()
    else:
        features = [
            "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            "LIMIT_BAL", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
            "PAY_AMT6", "PAY_AMT4", "PAY_AMT5", "EDUCATION", "AGE",
        ]
    print(f"入模特征 ({len(features)} 个): {features}")

    # 类别特征
    cat_features = {"SEX", "EDUCATION", "MARRIAGE",
                    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"}

    # ====== 3. 划分数据集 ======
    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    train_df = X_train.copy()
    train_df[target] = y_train
    test_df = X_test.copy()
    test_df[target] = y_test

    # ====== 4. 对每个特征分箱+计算WOE ======
    print("\n" + "=" * 60)
    print("【特征分箱与WOE计算】")
    woe_maps = {}
    bin_edges_dict = {}
    bin_details = {}

    # 构建WOE转换后的训练集
    X_train_woe = pd.DataFrame(index=X_train.index)
    X_test_woe = pd.DataFrame(index=X_test.index)

    for feat in features:
        is_cat = feat in cat_features
        woe_map, iv, woe_train, bins, details = calc_woe_iv(
            train_df, feat, target, cat_features if is_cat else None, n_bins=5
        )
        woe_maps[feat] = woe_map
        bin_edges_dict[feat] = bins
        bin_details[feat] = details

        X_train_woe[feat] = woe_train

        # 对测试集应用同样的WOE映射
        test_binned, _ = bin_feature(test_df, feat, target, cat_features if is_cat else None, n_bins=5)
        X_test_woe[feat] = test_binned.map(woe_map).fillna(0.0)

        print(f"  {feat:12s}  IV={iv:.4f}  分箱数={len(woe_map)}")

    # ====== 5. 在WOE特征上训练逻辑回归 ======
    print("\n" + "=" * 60)
    print("【在WOE特征上训练逻辑回归】")
    lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                            max_iter=1000, random_state=42)
    lr.fit(X_train_woe, y_train)
    intercept = lr.intercept_[0]
    coefs = dict(zip(features, lr.coef_[0]))

    # 评估
    train_proba = lr.predict_proba(X_train_woe)[:, 1]
    test_proba = lr.predict_proba(X_test_woe)[:, 1]

    from sklearn.metrics import roc_auc_score
    train_auc = roc_auc_score(y_train, train_proba)
    test_auc = roc_auc_score(y_test, test_proba)
    print(f"训练集 AUC: {train_auc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}")

    # ====== 6. 构建评分卡 ======
    print("\n" + "=" * 60)
    print("【评分卡转换】")

    base_odds = 50    # odds=50:1 时基准分
    base_score = 600  # 基准分
    pdo = 20          # odds翻倍加20分

    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    print(f"factor = {factor:.4f}")
    print(f"offset = {offset:.4f}")
    print(f"intercept = {intercept:.6f}")

    # 基础分
    base_contrib = offset - factor * intercept
    print(f"基础分（offset - factor × intercept）= {base_contrib:.2f}")

    # 构建评分卡表
    card_rows = []
    for feat in features:
        beta = coefs[feat]
        woe_map = woe_maps[feat]
        details = bin_details[feat]
        bins = bin_edges_dict[feat]

        # 获取分箱范围
        if feat in cat_features:
            for bin_val in sorted(woe_map.keys()):
                woe = woe_map[bin_val]
                score = -factor * beta * woe
                card_rows.append({
                    "特征": feat,
                    "分箱": str(bin_val),
                    "好样本": int(details.loc[bin_val, "good"]),
                    "坏样本": int(details.loc[bin_val, "bad"]),
                    "WOE": round(woe, 4),
                    "系数β": round(beta, 6),
                    "得分": round(score, 2),
                })
        else:
            # 数值特征
            sorted_bins = sorted(woe_map.keys())
            for i, bin_val in enumerate(sorted_bins):
                woe = woe_map[bin_val]
                score = -factor * beta * woe
                # 确定分箱区间
                if i < len(bins) - 1:
                    bin_range = f"[{bins[i]:.0f}, {bins[i+1]:.0f})"
                else:
                    bin_range = f"[{bins[i]:.0f}, +∞)"
                card_rows.append({
                    "特征": feat,
                    "分箱": bin_range,
                    "好样本": int(details.loc[bin_val, "good"]),
                    "坏样本": int(details.loc[bin_val, "bad"]),
                    "WOE": round(woe, 4),
                    "系数β": round(beta, 6),
                    "得分": round(score, 2),
                })

    scorecard_df = pd.DataFrame(card_rows)
    scorecard_df.to_csv(os.path.join(OUTPUT_DIR, "scorecard_table.csv"), index=False)
    print(f"\n评分卡表 -> scorecard_table.csv ({len(scorecard_df)} 行)")

    # 打印评分卡摘要
    print(f"\n特征得分范围:")
    for feat in features:
        subset = scorecard_df[scorecard_df["特征"] == feat]
        print(f"  {feat:12s}:  [{subset['得分'].min():.2f}, {subset['得分'].max():.2f}]")

    # ====== 7. 计算每个样本的评分 ======
    print("\n" + "=" * 60)
    print("【计算样本评分】")

    # 全部数据WOE转换
    all_data = df[features + [target]].copy()
    X_all_woe = pd.DataFrame(index=all_data.index)
    for feat in features:
        is_cat = feat in cat_features
        binned, _ = bin_feature(all_data, feat, target, cat_features if is_cat else None, n_bins=5)
        X_all_woe[feat] = binned.map(woe_maps[feat]).fillna(0.0)

    # 计算ln(odds)
    ln_odds_all = intercept + X_all_woe.dot(lr.coef_[0])
    scores_all = offset - factor * ln_odds_all
    all_data["_score"] = scores_all
    all_data["_default"] = all_data[target]

    print(f"评分统计:\n{all_data['_score'].describe()}")

    # ====== 8. 阈值分析 ======
    print("\n" + "=" * 60)
    print("【阈值分析】")

    scores = all_data["_score"].values
    defaults = all_data["_default"].values
    score_min, score_max = scores.min(), scores.max()
    thresholds = np.linspace(score_min, score_max, 50)

    results = []
    for thresh in thresholds:
        accept = scores >= thresh
        reject = scores < thresh
        if accept.sum() == 0:
            continue
        accept_rate = accept.sum() / len(scores)
        bad_rate_accept = defaults[accept].mean() if accept.sum() > 0 else 0
        bad_rate_reject = defaults[reject].mean() if reject.sum() > 0 else 0
        results.append({
            "threshold": round(thresh, 1),
            "通过率": round(accept_rate, 3),
            "拒绝率": round(1 - accept_rate, 3),
            "通过客户违约率": round(bad_rate_accept, 4),
            "拒绝客户违约率": round(bad_rate_reject, 4),
        })

    threshold_df = pd.DataFrame(results)
    threshold_df["通过客户正常率"] = 1 - threshold_df["通过客户违约率"]

    # 找两个典型阈值
    print(f"\n各阈值对应策略一览（部分）:")
    for _, row in threshold_df.iloc[::5].iterrows():
        print(f"  阈值 {row['threshold']:5.0f}分 | 通过率 {row['通过率']:.0%} | "
              f"通过客户违约率 {row['通过客户违约率']:.2%}")

    # 建议阈值：拒绝最差的20%客户
    target_reject_rate = 0.2
    closest_idx = (threshold_df["拒绝率"] - target_reject_rate).abs().idxmin()
    suggested = threshold_df.loc[closest_idx]
    print(f"\n【建议策略】拒绝约20%的客户:")
    print(f"  拒绝阈值: {suggested['threshold']:.0f} 分以下")
    print(f"  通过率: {suggested['通过率']:.1%}")
    print(f"  通过客户违约率: {suggested['通过客户违约率']:.2%}")

    # 找违约率减半的阈值
    base_bad_rate = defaults.mean()
    half_rate = base_bad_rate / 2
    for _, row in threshold_df.iterrows():
        if row["通过客户违约率"] <= half_rate:
            print(f"\n【建议策略】通过客户违约率减半:")
            print(f"  拒绝阈值: {row['threshold']:.0f} 分以下")
            print(f"  通过率: {row['通过率']:.1%}")
            print(f"  通过客户违约率: {row['通过客户违约率']:.2%} (原始: {base_bad_rate:.2%})")
            break

    threshold_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_analysis.csv"), index=False)

    # ====== 9. 可视化 ======
    print("\n" + "=" * 60)
    print("【生成可视化图表】")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 评分分布
    ax = axes[0]
    ax.hist(all_data["_score"], bins=50, alpha=0.7, edgecolor="black")
    ax.axvline(all_data["_score"].median(), color="red", linestyle="--",
               label=f"中位数={all_data['_score'].median():.0f}")
    ax.set_xlabel("信用评分")
    ax.set_ylabel("人数")
    ax.set_title("信用评分分布")
    ax.legend()
    ax.grid(alpha=0.3)

    # 好坏客户分布对比
    ax = axes[1]
    for label, color, name in [(0, "steelblue", "正常"), (1, "crimson", "违约")]:
        subset = all_data[all_data["_default"] == label]["_score"]
        ax.hist(subset, bins=50, alpha=0.5, color=color, label=name)
    ax.set_xlabel("信用评分")
    ax.set_ylabel("人数")
    ax.set_title("好坏客户评分分布对比")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "score_distribution.png"), dpi=150)
    plt.close()
    print("  score_distribution.png")

    # 各分数段违约率
    n_bins = 20
    score_bins = pd.cut(all_data["_score"], bins=n_bins)
    default_rate = all_data["_default"].groupby(score_bins, observed=True).mean()
    count = all_data["_default"].groupby(score_bins, observed=True).count()

    fig, ax1 = plt.subplots(figsize=(14, 5))
    x_pos = range(len(default_rate))
    ax1.bar(x_pos, default_rate.values, alpha=0.7,
            color="crimson", label="违约率")
    ax1.set_ylabel("违约率")
    ax1.set_xticks(x_pos)
    labels = [f"{int(b.left)}-{int(b.right)}" for b in default_rate.index]
    ax1.set_xticklabels(labels, rotation=45, fontsize=8)
    ax1.set_title("各分数段违约率")

    # 在柱子上标注数字
    for i, (v, c) in enumerate(zip(default_rate.values, count.values)):
        ax1.text(x_pos[i], v + 0.005, f"{v:.1%}\n(n={c})", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "default_rate_by_score.png"), dpi=150)
    plt.close()
    print("  default_rate_by_score.png")

    # KS曲线
    plt.figure(figsize=(10, 6))
    ks_df = pd.DataFrame({"_score": all_data["_score"], "_default": all_data["_default"]})
    ks_df = ks_df.sort_values("_score", ascending=True).reset_index(drop=True)
    total_bad = ks_df["_default"].sum()
    total_good = len(ks_df) - total_bad
    ks_df["bad_rate"] = (ks_df["_default"] == 1).cumsum() / total_bad
    ks_df["good_rate"] = (ks_df["_default"] == 0).cumsum() / total_good
    ks_df["ks"] = np.abs(ks_df["bad_rate"] - ks_df["good_rate"])

    plt.plot(ks_df["_score"], ks_df["bad_rate"], label="违约客户累计", lw=2)
    plt.plot(ks_df["_score"], ks_df["good_rate"], label="正常客户累计", lw=2)
    plt.plot(ks_df["_score"], ks_df["ks"], label="KS", lw=2, linestyle="--")
    ks_max_idx = ks_df["ks"].idxmax()
    plt.vlines(ks_df.loc[ks_max_idx, "_score"], 0, ks_df.loc[ks_max_idx, "bad_rate"],
               colors="red", linestyles="dotted", alpha=0.5)
    plt.text(ks_df.loc[ks_max_idx, "_score"], 0.3,
             f"KS={ks_df['ks'].max():.4f}", fontsize=12)
    plt.xlabel("信用评分（升序）")
    plt.ylabel("累计占比")
    plt.title("KS曲线")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "ks_curve_scorecard.png"), dpi=150)
    plt.close()
    print("  ks_curve_scorecard.png")

    # ====== 10. 保存模型参数 ======
    params = {
        "features": features,
        "intercept": round(intercept, 6),
        "coefficients": {k: round(v, 6) for k, v in coefs.items()},
        "factor": round(factor, 4),
        "offset": round(offset, 4),
        "base_score": base_score,
        "base_odds": base_odds,
        "pdo": pdo,
    }
    with open(os.path.join(OUTPUT_DIR, "scorecard_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    print("\n" + "=" * 60)
    print(f"评分卡构建完成！所有输出保存在 {OUTPUT_DIR}")
    print(f"  scorecard_table.csv     - 评分卡表")
    print(f"  scorecard_params.json   - 模型参数")
    print(f"  threshold_analysis.csv  - 阈值分析")
    print(f"  score_distribution.png  - 评分分布图")
    print(f"  default_rate_by_score.png - 违约率曲线")
    print(f"  ks_curve_scorecard.png   - KS曲线")


if __name__ == "__main__":
    main()
