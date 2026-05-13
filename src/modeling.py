"""
建模与评估：逻辑回归（评分卡基线）+ XGBoost（对比）
评估指标：KS、AUC、Gini、PSI
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import json

warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, roc_auc_score
import joblib

from load_data import load_data

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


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
    return df.rename(columns=col_map)


def preprocess_data(df: pd.DataFrame, target: str = "DEFAULT"):
    """简单的预处理：处理类别特征并做 train/test 切分"""
    from sklearn.model_selection import train_test_split

    # 处理类别特征中的异常值
    # EDUCATION: 0, 5, 6 等视为"其他" -> 4
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 0 视为"其他" -> 3
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test


def train_logistic(X_train, y_train):
    """训练逻辑回归模型（评分卡基线）"""
    print("=" * 60)
    print("【逻辑回归训练】")
    lr = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    )
    lr.fit(X_train, y_train)

    print(f"训练完成")
    print(f"系数非零的特征数: {np.sum(lr.coef_[0] != 0)}")
    print(f"截距: {lr.intercept_[0]:.4f}")

    return lr


def train_xgboost(X_train, y_train):
    """训练 XGBoost 作为对比模型"""
    try:
        from xgboost import XGBClassifier

        print("=" * 60)
        print("【XGBoost 训练】")
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            random_state=42,
            eval_metric="auc",
            use_label_encoder=False,
            verbosity=0,
        )
        xgb.fit(X_train, y_train)
        print(f"训练完成")
        return xgb
    except ImportError:
        print("XGBoost 未安装，跳过对比模型")
        return None


def calc_ks(y_true, y_pred_proba):
    """计算 KS 统计量"""
    df_ks = pd.DataFrame({"true": y_true, "prob": y_pred_proba})
    df_ks = df_ks.sort_values("prob", ascending=False).reset_index(drop=True)
    df_ks["cum_bad"] = (df_ks["true"] == 1).cumsum()
    df_ks["cum_good"] = (df_ks["true"] == 0).cumsum()
    total_bad = df_ks["true"].sum()
    total_good = len(df_ks) - total_bad
    df_ks["bad_rate"] = df_ks["cum_bad"] / total_bad
    df_ks["good_rate"] = df_ks["cum_good"] / total_good
    df_ks["ks"] = np.abs(df_ks["bad_rate"] - df_ks["good_rate"])
    return df_ks["ks"].max()


def calc_psi(expected, actual, bins=10):
    """
    计算 PSI（Population Stability Index）
    PSI = Σ (实际占比 - 预期占比) * ln(实际占比 / 预期占比)
    """
    # 等宽分箱
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    bin_edges = np.linspace(min_val, max_val, bins + 1)

    expected_bins = np.histogram(expected, bins=bin_edges)[0] + 1e-10
    actual_bins = np.histogram(actual, bins=bin_edges)[0] + 1e-10

    expected_pct = expected_bins / expected_bins.sum()
    actual_pct = actual_bins / actual_bins.sum()

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return psi


def evaluate_model(y_true, y_pred_proba, model_name="Model"):
    """综合评估"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = auc(fpr, tpr)
    ks = calc_ks(y_true, y_pred_proba)
    gini = 2 * auc_score - 1

    print(f"\n【{model_name} 评估结果】")
    print(f"AUC :  {auc_score:.4f}")
    print(f"KS  :  {ks:.4f}")
    print(f"Gini:  {gini:.4f}")

    return {
        "model": model_name,
        "auc": round(auc_score, 4),
        "ks": round(ks, 4),
        "gini": round(gini, 4),
        "fpr": fpr,
        "tpr": tpr,
    }


def plot_roc_curve(results_list, save_path=None):
    """绘制 ROC 曲线对比"""
    plt.figure(figsize=(8, 6))
    for res in results_list:
        plt.plot(
            res["fpr"], res["tpr"],
            label=f"{res['model']} (AUC={res['auc']:.4f})",
            lw=2,
        )
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_ks_curve(y_true, y_pred_proba, model_name="Model", save_path=None):
    """绘制 KS 曲线"""
    df_ks = pd.DataFrame({"true": y_true, "prob": y_pred_proba})
    df_ks = df_ks.sort_values("prob", ascending=False).reset_index(drop=True)
    total_bad = df_ks["true"].sum()
    total_good = len(df_ks) - total_bad
    df_ks["bad_rate"] = (df_ks["true"] == 1).cumsum() / total_bad
    df_ks["good_rate"] = (df_ks["true"] == 0).cumsum() / total_good
    df_ks["ks"] = np.abs(df_ks["bad_rate"] - df_ks["good_rate"])

    plt.figure(figsize=(10, 6))
    plt.plot(df_ks.index, df_ks["bad_rate"], label="Bad Cumulative", lw=2)
    plt.plot(df_ks.index, df_ks["good_rate"], label="Good Cumulative", lw=2)
    plt.plot(df_ks.index, df_ks["ks"], label="KS", lw=2, linestyle="--")
    ks_max_idx = df_ks["ks"].idxmax()
    plt.vlines(
        ks_max_idx, 0, df_ks.loc[ks_max_idx, "bad_rate"],
        colors="red", linestyles="dotted", alpha=0.5,
    )
    plt.text(
        ks_max_idx, 0.5,
        f"KS={df_ks['ks'].max():.4f}",
        fontsize=12,
    )
    plt.xlabel("样本数（按预测概率降序）")
    plt.ylabel("累计占比")
    plt.title(f"KS Curve - {model_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # 加载数据
    df = load_data()
    df = rename_columns(df)

    target = "DEFAULT"

    # 数据切分
    X_train, X_test, y_train, y_test = preprocess_data(df, target)
    print(f"训练集: {X_train.shape}, 正样本占比: {y_train.mean():.2%}")
    print(f"测试集: {X_test.shape}, 正样本占比: {y_test.mean():.2%}")

    # ---- 逻辑回归 ----
    lr = train_logistic(X_train, y_train)
    lr_proba_train = lr.predict_proba(X_train)[:, 1]
    lr_proba_test = lr.predict_proba(X_test)[:, 1]
    lr_res = evaluate_model(y_test, lr_proba_test, "Logistic Regression")

    # ---- XGBoost 对比 ----
    xgb = train_xgboost(X_train, y_train)
    results = [lr_res]
    if xgb is not None:
        xgb_proba_test = xgb.predict_proba(X_test)[:, 1]
        xgb_res = evaluate_model(y_test, xgb_proba_test, "XGBoost")
        results.append(xgb_res)

    # ---- 模型稳定性（PSI）----
    print("\n" + "=" * 60)
    print("【模型稳定性 PSI 评估】")
    psi_lr = calc_psi(lr_proba_train, lr_proba_test)
    print(f"逻辑回归 PSI: {psi_lr:.4f}  ({'稳定' if psi_lr < 0.1 else '需关注' if psi_lr < 0.25 else '不稳定，需重新训练'})")
    if xgb is not None:
        psi_xgb = calc_psi(
            xgb.predict_proba(X_train)[:, 1],
            xgb.predict_proba(X_test)[:, 1],
        )
        print(f"XGBoost PSI:   {psi_xgb:.4f}  ({'稳定' if psi_xgb < 0.1 else '需关注' if psi_xgb < 0.25 else '不稳定，需重新训练'})")

    # ---- 绘图 ----
    save_dir = OUTPUT_DIR
    plot_roc_curve(results, save_path=os.path.join(save_dir, "roc_curve.png"))
    plot_ks_curve(y_test, lr_proba_test, "Logistic Regression",
                  save_path=os.path.join(save_dir, "ks_curve_lr.png"))
    if xgb is not None:
        plot_ks_curve(y_test, xgb_proba_test, "XGBoost",
                      save_path=os.path.join(save_dir, "ks_curve_xgb.png"))

    # ---- 保存模型 ----
    joblib.dump(lr, os.path.join(MODEL_DIR, "logistic_regression.pkl"))
    if xgb is not None:
        xgb.save_model(os.path.join(MODEL_DIR, "xgboost.json"))
    print(f"\n模型已保存到 {MODEL_DIR}")
    print(f"图表已保存到 {save_dir}")
    print("\n建模与评估完成！")
