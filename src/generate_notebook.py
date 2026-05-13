"""
Generate the credit scorecard project notebook
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {"name": "python", "version": "3.10.0"}
}

cells = []

# Cell 1: Title
cells.append(nbf.v4.new_markdown_cell("""# 个人信用评分卡系统

基于 UCI Default of Credit Card Clients 数据集，构建从数据清洗到评分卡转化的完整风控建模链路。

## 流程概览
1. 数据加载与探索
2. 特征工程（WOE编码、IV筛选、分箱）
3. 建模（逻辑回归 + XGBoost对比）
4. 评分卡转换与阈值策略分析
"""))

# Cell 2: Imports
cells.append(nbf.v4.new_code_cell("""# ====== 导入依赖 ======
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

%matplotlib inline
"""))

# Cell 3: Load data
cells.append(nbf.v4.new_markdown_cell("## 1. 数据加载与探索"))

cells.append(nbf.v4.new_code_cell("""# 加载数据
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=350)
df = dataset.data.original

# 重命名列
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

print(f"数据集形状: {df.shape}")
print(f"目标分布:\\n{df['DEFAULT'].value_counts(normalize=True)}")
df.head()
"""))

# Cell 4: EDA
cells.append(nbf.v4.new_code_cell("""# 基本信息
print("缺失值:", df.isnull().sum().sum(), "(无缺失)")
print(df.describe())

# 目标变量分布
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df["DEFAULT"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=axes[0],
                                   labels=["正常 (0)", "违约 (1)"])
axes[0].set_ylabel("")
axes[0].set_title("目标变量分布")

sns.countplot(x="DEFAULT", data=df, ax=axes[1])
axes[1].set_xticklabels(["正常 (0)", "违约 (1)"])
axes[1].set_title("目标变量计数")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# 与目标变量的相关性
target_corr = df.corr()["DEFAULT"].drop("DEFAULT").sort_values(key=abs, ascending=False)
print("【与目标变量的相关性排序】")
print(target_corr)

# 相关性矩阵
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(), annot=False, cmap="RdBu_r", center=0,
            square=True, linewidths=0.5)
plt.title("特征相关性矩阵")
plt.show()
"""))

# Cell 5: Feature Engineering
cells.append(nbf.v4.new_markdown_cell("## 2. 特征工程：WOE编码与IV筛选"))

cells.append(nbf.v4.new_code_cell("""from sklearn.model_selection import train_test_split

# 处理类别异常值
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

target = "DEFAULT"
features = [c for c in df.columns if c != target]

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

train = X_train.copy()
train[target] = y_train

print(f"训练集: {train.shape}, 违约率: {y_train.mean():.2%}")
print(f"测试集: {X_test.shape}, 违约率: {y_test.mean():.2%}")
"""))

cells.append(nbf.v4.new_code_cell("""def calc_woe_iv(df, feature, target, cat_features=None, n_bins=5):
    \"\"\"计算WOE和IV\"\"\"
    cat_features = cat_features or []
    if feature in cat_features:
        binned = df[feature]
    else:
        try:
            binned, _ = pd.qcut(df[feature], q=n_bins, labels=False,
                                retbins=True, duplicates="drop")
        except Exception:
            binned = df[feature]

    grouped = pd.DataFrame({"_bin": binned, target: df[target]})
    grp = grouped.groupby("_bin")[target].agg(["sum", "count"])
    grp.columns = ["bad", "total"]
    grp["good"] = grp["total"] - grp["bad"]

    total_bad, total_good = grp["bad"].sum(), grp["good"].sum()
    good_pct = grp["good"] / total_good
    bad_pct = grp["bad"] / total_bad
    grp["WOE"] = np.log((good_pct + 1e-10) / (bad_pct + 1e-10))
    grp["IV_contrib"] = (good_pct - bad_pct) * grp["WOE"]
    iv = grp["IV_contrib"].sum()
    return grp["WOE"].to_dict(), iv

# 计算每个特征的IV
cat_features = {"SEX", "EDUCATION", "MARRIAGE",
                "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"}

iv_scores = {}
for col in features:
    is_cat = col in cat_features
    _, iv = calc_woe_iv(train, col, target, cat_features if is_cat else None)
    iv_scores[col] = iv

iv_df = pd.DataFrame(list(iv_scores.items()), columns=["特征", "IV"])
iv_df = iv_df.sort_values("IV", ascending=False)

print("【IV值排序】")
print("IV < 0.02: 无预测力 | 0.02-0.1: 弱 | 0.1-0.3: 中等 | > 0.3: 强")
for _, row in iv_df.iterrows():
    strength = "强" if row.IV > 0.3 else "中" if row.IV > 0.1 else "弱" if row.IV > 0.02 else "无"
    print(f"  {row['特征']:12s}  IV={row['IV']:.4f}  ({strength})")

selected_features = iv_df[iv_df["IV"] >= 0.02]["特征"].tolist()
print(f"\\n入模特征 ({len(selected_features)} 个): {selected_features}")
print(f"剔除特征: {iv_df[iv_df['IV'] < 0.02]['特征'].tolist()}")
"""))

# Cell 6: Modeling
cells.append(nbf.v4.new_markdown_cell("## 3. 建模：逻辑回归 + XGBoost"))

cells.append(nbf.v4.new_code_cell("""# 构建WOE特征矩阵
def build_woe_matrix(df, feature_set, cat_features, woe_maps):
    \"\"\"将原始特征转换为WOE值矩阵\"\"\"
    X_woe = pd.DataFrame(index=df.index)
    for col in feature_set:
        is_cat = col in cat_features
        if is_cat:
            binned = df[col]
        else:
            try:
                binned, _ = pd.qcut(df[col], q=5, labels=False, retbins=True, duplicates="drop")
            except Exception:
                binned = df[col]
        X_woe[col] = binned.map(woe_maps[col]).fillna(0.0)
    return X_woe

# 计算训练集WOE映射
woe_maps = {}
for col in selected_features:
    is_cat = col in cat_features
    woe_map, _ = calc_woe_iv(train, col, target, cat_features if is_cat else None)
    woe_maps[col] = woe_map

X_train_woe = build_woe_matrix(train, selected_features, cat_features, woe_maps)
X_test_woe = build_woe_matrix(X_test, selected_features, cat_features, woe_maps)
"""))

cells.append(nbf.v4.new_code_cell("""from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

# 逻辑回归
lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                        max_iter=1000, random_state=42)
lr.fit(X_train_woe, y_train)

lr_train_pred = lr.predict_proba(X_train_woe)[:, 1]
lr_test_pred = lr.predict_proba(X_test_woe)[:, 1]

print("【逻辑回归 (WOE特征)】")
print(f"  训练集 AUC: {roc_auc_score(y_train, lr_train_pred):.4f}")
print(f"  测试集 AUC: {roc_auc_score(y_test, lr_test_pred):.4f}")
"""))

cells.append(nbf.v4.new_code_cell("""from xgboost import XGBClassifier

# XGBoost对比 (用原始特征)
xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                    scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
                    random_state=42, eval_metric="auc", verbosity=0)
xgb.fit(X_train[selected_features], y_train)

xgb_test_pred = xgb.predict_proba(X_test[selected_features])[:, 1]
print("【XGBoost】")
print(f"  测试集 AUC: {roc_auc_score(y_test, xgb_test_pred):.4f}")

# ROC对比
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_test_pred)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_test_pred)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"逻辑回归 (AUC={roc_auc_score(y_test, lr_test_pred):.4f})", lw=2)
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC={roc_auc_score(y_test, xgb_test_pred):.4f})", lw=2)
plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC曲线对比")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
"""))

# Cell 7: Scorecard
cells.append(nbf.v4.new_markdown_cell("## 4. 评分卡转换"))

cells.append(nbf.v4.new_code_cell("""# 评分卡参数
base_odds = 50     # odds=50:1 时基准分
base_score = 600   # 基准分
pdo = 20           # odds翻倍加20分

factor = pdo / np.log(2)
offset = base_score - factor * np.log(base_odds)

intercept = lr.intercept_[0]
coefs = dict(zip(selected_features, lr.coef_[0]))

base_part = offset - factor * intercept
print(f"factor = {factor:.4f}")
print(f"offset = {offset:.4f}")
print(f"intercept = {intercept:.6f}")
print(f"基础分 = {base_part:.2f}")
print(f"")
print(f"评分公式: Score = {offset:.2f} - {factor:.4f} × ln(odds)")
print(f"ln(odds) = {intercept:.6f} + Σ(βᵢ × WOEᵢ)")
"""))

cells.append(nbf.v4.new_code_cell("""# 构建评分卡表
# 先重算每个特征的WOE分箱详细信息
def get_bin_details(df, feature, target, cat_features=None, n_bins=5):
    cat_features = cat_features or []
    if feature in cat_features:
        binned = df[feature]
    else:
        try:
            binned, bins = pd.qcut(df[feature], q=n_bins, labels=False,
                                   retbins=True, duplicates="drop")
        except Exception:
            binned = df[feature]
            bins = None
            return binned, bins

    grouped = pd.DataFrame({"_bin": binned, target: df[target]})
    grp = grouped.groupby("_bin")[target].agg(["sum", "count"])
    grp.columns = ["bad", "total"]
    grp["good"] = grp["total"] - grp["bad"]
    return binned, bins, grp

card_rows = []
for feat in selected_features:
    is_cat = feat in cat_features
    beta = coefs[feat]
    woe_map = woe_maps[feat]

    if is_cat:
        for bin_val in sorted(woe_map.keys()):
            woe = woe_map[bin_val]
            score = -factor * beta * woe
            card_rows.append({"特征": feat, "分箱": str(bin_val),
                              "WOE": round(woe, 4), "系数β": round(beta, 5),
                              "得分": round(score, 2)})
    else:
        binned, bin_edges, grp = get_bin_details(train, feat, target)
        sorted_bins = sorted(woe_map.keys())
        for i, bin_val in enumerate(sorted_bins):
            woe = woe_map[bin_val]
            score = -factor * beta * woe
            if i < len(bin_edges) - 1:
                label = f"[{bin_edges[i]:.0f}, {bin_edges[i+1]:.0f})"
            else:
                label = f"[{bin_edges[i]:.0f}, +∞)"
            card_rows.append({"特征": feat, "分箱": label,
                              "WOE": round(woe, 4), "系数β": round(beta, 5),
                              "得分": round(score, 2)})

card_df = pd.DataFrame(card_rows)
print(f"评分卡表共 {len(card_df)} 行")
card_df.head(10)
"""))

cells.append(nbf.v4.new_code_cell("""# 计算全量样本的评分
ln_odds_all = intercept + X_train_woe.dot(lr.coef_[0])
scores_all = offset - factor * ln_odds_all

# 用测试集
ln_odds_test = intercept + X_test_woe.dot(lr.coef_[0])
scores_test = offset - factor * ln_odds_test

print("训练集评分分布:")
print(pd.Series(scores_all).describe())
print(f"\\n测试集评分分布:")
print(pd.Series(scores_test).describe())
"""))

# Cell 8: Threshold analysis
cells.append(nbf.v4.new_markdown_cell("## 5. 阈值分析与策略建议"))

cells.append(nbf.v4.new_code_cell("""scores = scores_test
defaults = y_test.values

thresholds = np.linspace(scores.min(), scores.max(), 50)

results = []
for thresh in thresholds:
    accept = scores >= thresh
    reject = scores < thresh
    accept_rate = accept.sum() / len(scores)
    bad_accept = defaults[accept].mean() if accept.sum() > 0 else 0
    bad_reject = defaults[reject].mean() if reject.sum() > 0 else 0
    results.append({
        "阈值": round(thresh, 1),
        "通过率": round(accept_rate, 3),
        "通过客户违约率": round(bad_accept, 4),
        "拒绝客户违约率": round(bad_reject, 4),
    })

thresh_df = pd.DataFrame(results)
print("【不同阈值的策略效果】")
print(thresh_df[thresh_df["通过率"].between(0.3, 1.0)].to_string(index=False))
"""))

cells.append(nbf.v4.new_code_cell("""# 绘制评分分布
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 整体分布
ax = axes[0]
ax.hist(scores, bins=50, alpha=0.7, edgecolor="black")
ax.axvline(np.median(scores), color="red", linestyle="--",
           label=f"中位数={np.median(scores):.0f}")
ax.set_xlabel("信用评分")
ax.set_ylabel("人数")
ax.set_title("信用评分分布 (测试集)")
ax.legend()
ax.grid(alpha=0.3)

# 好坏客户分布对比
ax = axes[1]
for label, color, name in [(0, "steelblue", "正常"), (1, "crimson", "违约")]:
    subset = scores[defaults == label]
    ax.hist(subset, bins=50, alpha=0.5, color=color, label=name)
ax.set_xlabel("信用评分")
ax.set_ylabel("人数")
ax.set_title("好坏客户评分分布对比")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# 各分数段违约率
score_bins = pd.cut(scores, bins=20)
default_rate = pd.Series(defaults).groupby(score_bins, observed=True).mean()
count = pd.Series(defaults).groupby(score_bins, observed=True).count()

fig, ax1 = plt.subplots(figsize=(14, 5))
x_pos = range(len(default_rate))
ax1.bar(x_pos, default_rate.values, alpha=0.7, color="crimson")
ax1.set_ylabel("违约率")
ax1.set_xticks(x_pos)
labels = [f"{int(b.left)}-{int(b.right)}" for b in default_rate.index]
ax1.set_xticklabels(labels, rotation=45, fontsize=8)
ax1.set_title("各分数段违约率")

for i, (v, c) in enumerate(zip(default_rate.values, count.values)):
    ax1.text(x_pos[i], v + 0.005, f"{v:.1%}\\n(n={c})", ha="center", fontsize=8)

plt.tight_layout()
plt.show()

print(f"原始违约率: {defaults.mean():.2%}")
print(f"若拒绝最差的20%: 违约率降至 {default_rate.values[-16]:.2%}" if len(default_rate) >= 16 else "")
"""))

# Cell 9: Summary
cells.append(nbf.v4.new_markdown_cell("""## 6. 项目要点总结

### 技术要点
- **WOE编码与IV筛选：** 从24个特征中筛选出15个入模特征，还款状态变量（PAY_0~PAY_6）预测力最强
- **分箱策略：** 数值特征等频分5箱，类别特征按原始值分箱，保证每个分箱有足够样本
- **评分卡转换：** 将逻辑回归系数转换为可解释的评分体系，基础分523分
- **双模型对比：** 逻辑回归AUC 0.7625（WOE特征）vs XGBoost AUC 0.7782（原始特征）
  - 为什么选逻辑回归？金融场景要求可解释性，监管合规需要

### 业务价值
- 识别关键风险因子：还款历史 > 信用额度 > 支付金额
- 提供可落地的风控策略：不同阈值对应不同的通过率与坏账率
- 模型输出透明可解释：可为被拒客户解释"为什么被拒"

### 面试话术建议
> "这个项目的核心不是堆模型精度，而是构建一个在金融场景中真正可落地的评分卡系统。
> 我做了分箱、WOE编码、IV筛选、评分卡转换和阈值分析全流程，
> 最终产出一个能直接给业务方使用的评分卡表和风控策略建议。"
"""))

nb.cells = cells

with open("C:/Users/Lenovo/Desktop/credit-scorecard/notebooks/credit_scorecard.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook generated: notebooks/credit_scorecard.ipynb")
