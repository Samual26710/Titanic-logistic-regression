import pandas as pd
from sklearn.preprocessing import OneHotEncoder


CATEGORICAL_COLUMNS = ["Sex", "Embarked", "Title", "Deck"]


class CategoricalEncoder:
    """在训练集上拟合独热编码，并安全处理验证集中的未知类别。"""

    def __init__(self):
        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
        )
        self.numeric_columns_ = None

    def fit(self, X):
        missing = set(CATEGORICAL_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"缺少待编码字段: {sorted(missing)}")
        self.numeric_columns_ = [c for c in X.columns if c not in CATEGORICAL_COLUMNS]
        self.encoder_.fit(X[CATEGORICAL_COLUMNS])
        return self

    def transform(self, X):
        if self.numeric_columns_ is None:
            raise RuntimeError("必须先调用 fit，再调用 transform")
        encoded_values = self.encoder_.transform(X[CATEGORICAL_COLUMNS])
        encoded_columns = self.encoder_.get_feature_names_out(CATEGORICAL_COLUMNS)
        encoded = pd.DataFrame(encoded_values, columns=encoded_columns, index=X.index)
        return pd.concat([X[self.numeric_columns_].astype(float), encoded], axis=1)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def encode_categories(X, encoder=None):
    """兼容便捷调用；实验流水线应复用训练集拟合后的 encoder。"""
    if encoder is None:
        return CategoricalEncoder().fit_transform(X)
    return encoder.transform(X)


if __name__ == "__main__":
    from feature_selection import FeatureEngineer, load_and_select_features
    from missing_value import MissingValueFiller
    from split_data import split_dataset

    X, y = load_and_select_features()
    X_train, _, _, _ = split_dataset(X, y)
    X_train = FeatureEngineer().fit_transform(X_train)
    X_train = MissingValueFiller().fit_transform(X_train)
    print(CategoricalEncoder().fit_transform(X_train).head())
