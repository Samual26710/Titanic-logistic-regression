import pandas as pd

from feature_selection import FeatureEngineer, load_and_select_features
from split_data import split_dataset


class MissingValueFiller:
    """只使用训练集学习缺失值填充规则。"""

    def __init__(self):
        self.age_group_medians_ = None
        self.numeric_medians_ = None
        self.embarked_mode_ = None

    def fit(self, X):
        required = {"Age", "Pclass", "Title", "FarePerPerson", "Embarked"}
        missing = required - set(X.columns)
        if missing:
            raise ValueError(f"缺少待填充所需字段: {sorted(missing)}")

        # Age 优先使用相同舱位等级和头衔的中位数，更符合乘客群体差异。
        grouped = X.groupby(["Pclass", "Title"], dropna=False)["Age"].median()
        self.age_group_medians_ = grouped.to_dict()
        self.numeric_medians_ = pd.Series(
            {
                "Age": X["Age"].median(),
                "FarePerPerson": X["FarePerPerson"].median(),
            }
        )

        modes = X["Embarked"].mode(dropna=True)
        if modes.empty or self.numeric_medians_.isna().any():
            raise ValueError("训练集不足以计算缺失值填充规则")
        self.embarked_mode_ = modes.iloc[0]
        return self

    def transform(self, X):
        if self.numeric_medians_ is None:
            raise RuntimeError("必须先调用 fit，再调用 transform")

        filled = X.copy()
        missing_age = filled["Age"].isna()
        if missing_age.any():
            keys = list(zip(filled.loc[missing_age, "Pclass"], filled.loc[missing_age, "Title"]))
            group_values = pd.Series(
                [self.age_group_medians_.get(key) for key in keys],
                index=filled.index[missing_age],
                dtype=float,
            )
            filled.loc[missing_age, "Age"] = group_values

        filled["Age"] = filled["Age"].fillna(self.numeric_medians_["Age"])
        filled["FarePerPerson"] = filled["FarePerPerson"].fillna(
            self.numeric_medians_["FarePerPerson"]
        )
        filled["Embarked"] = filled["Embarked"].fillna(self.embarked_mode_)
        return filled

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# 保留旧名称，避免已有实验导入失败。
MedianImputer = MissingValueFiller


def fill_missing_values(X, filler=None):
    """单数据集便捷调用；实验流水线应传入训练集拟合后的 filler。"""
    if filler is None:
        return MissingValueFiller().fit_transform(X)
    return filler.transform(X)


def show_missing_values(X):
    print("各特征缺失值数量:")
    print(X.isna().sum())


def main():
    X, y = load_and_select_features()
    X_train, X_valid, _, _ = split_dataset(X, y)

    engineer = FeatureEngineer()
    X_train = engineer.fit_transform(X_train)
    X_valid = engineer.transform(X_valid)

    filler = MissingValueFiller()
    X_train = filler.fit_transform(X_train)
    X_valid = filler.transform(X_valid)

    print("训练集 Age 全局中位数:", filler.numeric_medians_["Age"])
    print("Embarked 填充值:", filler.embarked_mode_)
    print("\n训练集填充后:")
    show_missing_values(X_train)
    print("\n验证集填充后:")
    show_missing_values(X_valid)


if __name__ == "__main__":
    main()
