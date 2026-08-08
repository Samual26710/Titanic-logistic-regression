# Titanic Logistic Regression

这是一个从“最小可运行实验”逐步演进为可复用机器学习流水线的 Titanic 生存预测项目。项目重点不只是提高单次准确率，而是展示如何把数据划分、特征工程、缺失值处理、编码、缩放、正则化、交叉验证、模型对比和提交生成组织成边界清晰的工程模块。

## 问题定义

输入乘客的舱位、性别、年龄、家庭关系、船票、船舱和票价等信息，预测二元标签：

- `0`：未生还
- `1`：生还

项目以手写逻辑回归为核心，保留算法细节的可解释性，同时使用 scikit-learn 完成可靠的数据处理、指标计算和模型基准对比。

## 工程落地思路

### 1. 先建立可信基线，再增加复杂度

第一版只使用少量结构化特征和手写逻辑回归，以确认数据能够贯通整个训练流程。随后每次只引入一类改进：领域特征、无泄漏预处理、完整评估、L2 正则化和模型对比。这样可以区分收益究竟来自数据、特征还是模型。

### 2. 数据划分必须早于任何“学习型”预处理

中位数、船票出现次数、类别集合和缩放参数都包含数据分布信息。如果先在完整数据上计算再划分，会让验证集信息进入训练过程。当前流程严格采用：

```text
原始数据
  → 划分训练集/验证集
  → 训练集拟合特征工程器
  → 训练集拟合缺失值规则
  → 训练集拟合独热编码器
  → 训练集拟合缩放器
  → 验证集仅执行 transform
```

交叉验证中的每一折也会重新拟合完整预处理链，而不是复用全量数据处理结果。

### 3. 特征要表达业务含义，而不是简单堆叠字段

最终模型特征包括：

| 特征 | 来源 | 工程含义 |
|---|---|---|
| `Pclass` | 原始字段 | 社会经济地位及舱位等级 |
| `Sex` | 原始字段 | Titanic 生还规则的重要因素 |
| `Age` | 原始字段 | 年龄与优先救援关系 |
| `Embarked` | 原始字段 | 登船港口及潜在群体差异 |
| `FamilySize` | `SibSp + Parch + 1` | 同行家庭规模 |
| `Title` | 从 `Name` 提取 | 性别、年龄与社会身份的组合信号 |
| `TicketGroupSize` | 训练集 `Ticket` 计数 | 同票同行群体规模 |
| `HasCabin` | `Cabin` 是否缺失 | 船舱信息可获得性本身也是信号 |
| `Deck` | `Cabin` 首字母 | 所处甲板及逃生位置 |
| `FarePerPerson` | `Fare / TicketGroupSize` | 比总票价更合理的个人票价估计 |

原始的 `Name`、`Ticket`、`Cabin`、`SibSp`、`Parch` 和 `Fare` 完成信息提炼后不再直接进入模型，避免重复表达同一信息。

### 4. 缺失值处理应结合人群结构

- `Age`：优先使用训练集中相同 `Pclass + Title` 群体的中位数，缺少对应群体时回退到训练集全局中位数。
- `FarePerPerson`：使用训练集中位数。
- `Embarked`：使用训练集众数。
- `Cabin`：不猜测完整舱号，而是拆分为 `HasCabin` 和未知甲板 `U`。

### 5. 评价模型不能只看一个分数

项目同时记录 Accuracy、Precision、Recall、F1、ROC-AUC、混淆矩阵和分类报告。由于目标是最终的 0/1 分类质量，L2 强度选择以平均 F1 为主要标准，而不是仅看概率排序能力。

## 模块说明

| 文件 | 作用 |
|---|---|
| `feature_selection.py` | 加载原始字段并实现可拟合的领域特征工程 |
| `split_data.py` | 在预处理前完成分层训练/验证划分 |
| `missing_value.py` | 从训练集学习分组中位数、全局中位数和众数 |
| `categorical_encoding.py` | 对 `Sex`、`Embarked`、`Title`、`Deck` 进行无泄漏独热编码 |
| `scaling.py` | 串联完整预处理流程，只在训练集拟合标准化参数 |
| `logistic_regression.py` | NumPy 手写逻辑回归、批量梯度下降与 L2 正则化 |
| `evaluation.py` | 二分类指标、混淆矩阵、分类报告和错误样本提取 |
| `regularization_selection.py` | 通过 5 折交叉验证比较 λ，并按平均 F1 选择强度 |
| `model_comparison.py` | 对比逻辑回归、随机森林、Extra Trees 和梯度提升模型 |
| `generate_submission.py` | 用完整训练集拟合最终流水线并生成 Kaggle 提交文件 |

## L2 正则化

手写模型的目标函数在平均交叉熵上加入：

```text
λ / (2n) × ||w||²
```

对应权重梯度增加：

```python
dw += reg_strength * weights / n_samples
```

偏置不参与正则化。项目比较了 `0、0.01、0.1、1、10、100`，5 折交叉验证以 F1 为主要指标时选择 `λ=10`。

## 实验结果

固定随机种子为 42，先保留 20% 验证集，再只在剩余训练部分完成 5 折比较。

### λ 选择

| λ | CV Accuracy | CV F1 | CV ROC-AUC |
|---:|---:|---:|---:|
| 10 | 0.8273 | **0.7750** | 0.8624 |
| 1 | 0.8259 | 0.7719 | 0.8619 |
| 0.1 | 0.8259 | 0.7719 | 0.8612 |
| 0 | 0.8245 | 0.7698 | 0.8611 |
| 100 | 0.8132 | 0.7497 | 0.8639 |

`λ=10` 的保留验证集结果为 Accuracy `0.8324`、F1 `0.7794`、ROC-AUC `0.8696`。

### 模型复杂度对比

随机森林取得略高的交叉验证 Accuracy，但 F1 低于手写逻辑回归，且在独立保留集上没有稳定提升。梯度提升模型的 ROC-AUC 较高，但转换成固定阈值的 0/1 分类后同样没有优势。因此项目保留逻辑回归作为最终方案：当前瓶颈更可能来自特征跨数据集泛化和分类阈值，而不是模型复杂度不足。

> Kaggle 公榜分数会受测试集分布影响，不应与本地验证分数直接等同；仓库中的验证结果用于比较方案，而不是承诺线上成绩。

## 快速开始

### 1. 获取数据

从 [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data) 下载数据，并保持目录结构：

```text
titanic/
├── train.csv
├── test.csv
└── gender_submission.csv
```

### 2. 安装依赖

```bash
python -m venv .venv
```

Windows：

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 运行实验

检查特征工程：

```bash
python feature_selection.py
```

选择 L2 强度：

```bash
python regularization_selection.py
```

比较多个模型：

```bash
python model_comparison.py
```

### 4. 生成 Kaggle 提交文件

```bash
python generate_submission.py
```

输出 `submission.csv`，格式为：

```csv
PassengerId,Survived
892,0
893,1
```

脚本会检查列名、标签范围和 418 行预测数量。

## 可继续改进的方向

- 在嵌套交叉验证中联合选择正则强度与分类阈值。
- 检查 `TicketGroupSize` 在训练集和 Kaggle 测试集之间的泛化方式。
- 对家庭或同票乘客建立组级特征，但必须避免跨验证折统计造成泄漏。
- 增加自动化测试，验证预处理器只在训练折拟合。
- 保存完整预处理对象和模型，支持独立推理服务。

## 复现原则

所有数据划分和模型均使用固定随机种子。结果仍可能因 Python、NumPy、pandas 或 scikit-learn 版本略有差异，建议使用 `requirements.txt` 中的最低版本或记录实际环境版本。
