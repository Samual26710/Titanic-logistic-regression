from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).parent / "titanic" / "train.csv"
TARGET_COLUMN = "Survived"

# 这些是构造模型特征所需的原始字段，不会全部直接进入模型。
RAW_FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Name",
    "Ticket",
    "Cabin",
    "Embarked",
]

# 最终送入后续缺失值处理和类别编码模块的成熟特征。
FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "Embarked",
    "FamilySize",
    "Title",
    "TicketGroupSize",
    "HasCabin",
    "Deck",
    "FarePerPerson",
]

COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def load_and_select_features(data_path=DATA_PATH):
    """读取原始特征；特征工程必须在数据划分后拟合。"""
    data = pd.read_csv(data_path)
    required = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"数据缺少必要字段: {sorted(missing)}")
    return data[RAW_FEATURE_COLUMNS].copy(), data[TARGET_COLUMN].copy()


def _extract_title(names):
    titles = names.str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    titles = titles.replace(TITLE_ALIASES)
    return titles.where(titles.isin(COMMON_TITLES), "Rare")


class FeatureEngineer:
    """从训练集学习船票分组，再为任意同结构数据构造模型特征。"""

    def __init__(self):
        self.ticket_counts_ = None

    def fit(self, X):
        missing = set(RAW_FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"缺少特征工程所需字段: {sorted(missing)}")
        self.ticket_counts_ = X["Ticket"].value_counts(dropna=False)
        return self

    def transform(self, X):
        if self.ticket_counts_ is None:
            raise RuntimeError("必须先调用 fit，再调用 transform")

        engineered = pd.DataFrame(index=X.index)
        engineered["Pclass"] = X["Pclass"]
        engineered["Sex"] = X["Sex"]
        engineered["Age"] = X["Age"]
        engineered["Embarked"] = X["Embarked"]

        # 家庭规模包含乘客本人；原始 SibSp/Parch 不再直接进入模型。
        engineered["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        engineered["Title"] = _extract_title(X["Name"])

        # 分组大小仅由训练集统计，验证集中的未知船票按单人组处理。
        group_size = X["Ticket"].map(self.ticket_counts_).fillna(1)
        engineered["TicketGroupSize"] = group_size.astype(int)

        has_cabin = X["Cabin"].notna()
        engineered["HasCabin"] = has_cabin.astype(int)
        engineered["Deck"] = X["Cabin"].str[0].fillna("U")

        # 使用每位同行者分摊的价格替换原始 Fare。
        engineered["FarePerPerson"] = X["Fare"] / group_size
        return engineered[FEATURE_COLUMNS]

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def main():
    from split_data import split_dataset

    X, y = load_and_select_features()
    X_train, X_valid, _, _ = split_dataset(X, y)
    engineer = FeatureEngineer()
    X_train = engineer.fit_transform(X_train)
    X_valid = engineer.transform(X_valid)

    print("最终模型特征:", FEATURE_COLUMNS)
    print("训练集形状:", X_train.shape)
    print("验证集形状:", X_valid.shape)
    print("\n训练集前 5 行:")
    print(X_train.head())
    print("\n训练集缺失值:")
    print(X_train.isna().sum())


if __name__ == "__main__":
    main()
