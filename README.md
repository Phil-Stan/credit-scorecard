# 个人信用评分卡系统

构建一个面向金融风控场景的信用评分卡，从数据清洗、特征工程到评分卡转换与阈值策略分析，覆盖完整的建模到业务落地链路。

## 项目背景

在消费金融和信用卡业务中，信用评分卡是风险控制的核心工具。不同于追求极致精度的黑盒模型，评分卡在金融场景中必须具备**可解释性**——监管合规要求银行和金融机构能够向客户解释"为什么被拒"以及"如何提升信用分"。

本项目基于 UCI Default of Credit Card Clients 数据集，按照行业标准流程构建评分卡：

1. **分箱与WOE编码**：将原始特征转化为具有业务可解释性的WOE（Weight of Evidence）值
2. **IV特征筛选**：量化每个特征的预测力，剔除无信息量的特征
3. **逻辑回归建模**：在WOE特征上训练，保证模型的可解释性
4. **评分卡转换**：将模型系数转化为直观的分数
5. **阈值策略分析**：从业务角度设计通过率与坏账率的平衡策略

## 数据集

|项目|说明|
|-|-|
|来源|UCI Machine Learning Repository (ID: 350)|
|样本量|30,000|
|特征数|23（含人口学、还款历史、账单金额、支付金额）|
|目标变量|下月是否违约（1=是，0=否，违约率22.12%）|
|缺失值|无|

## 项目结构

```
credit-scorecard/
├── src/
│   ├── load\\\_data.py               # 数据加载（支持在线/本地）
│   ├── eda.py                     # 探索性数据分析与可视化
│   ├── feature\\\_engineering.py     # WOE编码、IV筛选、卡方分箱
│   ├── modeling.py                # 逻辑回归 + XGBoost 双模型对比
│   ├── scorecard.py               # 评分卡转换与阈值策略分析
│   └── generate\\\_notebook.py       # Jupyter Notebook 生成器
├── notebooks/
│   └── credit\\\_scorecard.ipynb     # 交互式分析 Notebook
├── output/                        # 输出：图表、评分卡表、模型参数
├── requirements.txt
└── README.md
```

## 环境要求

* Python 3.9+
* 依赖见 `requirements.txt`

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成交互式 Notebook
python src/generate\\\_notebook.py
jupyter notebook notebooks/credit\\\_scorecard.ipynb

# 或者按顺序运行脚本
python src/load\\\_data.py               # 加载数据
python src/eda.py                     # 探索性分析
python src/feature\\\_engineering.py     # 特征筛选
python src/modeling.py                # 建模与评估
python src/scorecard.py               # 评分卡转换
```

## 关键结果

### 特征筛选（IV值）

|特征|IV值|预测力|
|-|-|-|
|PAY\_0（最近一期还款状态）|0.899|极强|
|PAY\_2（上月还款状态）|0.561|强|
|PAY\_3\~PAY\_6（历史还款状态）|0.31\~0.43|中等偏强|
|LIMIT\_BAL（信用额度）|0.167|中等|
|PAY\_AMT（支付金额）|0.07\~0.16|中等偏弱|
|EDUCATION（教育水平）|0.035|弱|
|SEX / MARRIAGE / BILL\_AMT|< 0.02|无预测力，剔除|

**核心发现：** 还款历史是预测违约最有效的信号，欠款金额（账单金额）与违约几乎没有关系。

### 模型效果

下表中逻辑回归训练在WOE特征上，XGBoost训练在原始特征上。

|模型|AUC（测试集）|优势|劣势|
|-|:-:|-|-|
|逻辑回归（WOE特征）|**0.7625**|可解释，适合监管场景|预测精度有限|
|XGBoost（原始特征）|**0.7782**|精度更高|黑盒，不可解释|

### 评分卡参数

```
评分公式：Score = 487.12 - 28.85 × ln(odds)
基础分：    523.06
评分范围：  161 \\\~ 580
```

### 风控策略建议

|策略|阈值|通过率|通过客户违约率|
|-|:-:|:-:|:-:|
|宽松|全部通过|100%|22.12%（原始水平）|
|标准|拒绝最差的20%|**79.4%**|**13.62%**|
|保守|违约率减半|**52.1%**|**9.92%**|



## 参考

* [UCI Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
* Yeh, I. C., \& Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*.
* scorecardpy: [https://github.com/ShichenXie/scorecardpy](https://github.com/ShichenXie/scorecardpy)

