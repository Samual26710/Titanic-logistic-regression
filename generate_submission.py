from pathlib import Path

import pandas as pd

from categorical_encoding import CategoricalEncoder
from feature_selection import (
    DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    FeatureEngineer,
)
from logistic_regression import LogisticRegression
from missing_value import MissingValueFiller
from scaling import scale_features


TEST_PATH = DATA_PATH.parent / "test.csv"
OUTPUT_PATH = Path(__file__).parent / "submission.csv"
BEST_LAMBDA = 10.0


def load_submission_data(train_path=DATA_PATH, test_path=TEST_PATH):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train_required = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    test_required = set(RAW_FEATURE_COLUMNS + ["PassengerId"])
    if missing := train_required - set(train.columns):
        raise ValueError(f"训练集缺少字段: {sorted(missing)}")
    if missing := test_required - set(test.columns):
        raise ValueError(f"测试集缺少字段: {sorted(missing)}")

    return (
        train[RAW_FEATURE_COLUMNS].copy(),
        train[TARGET_COLUMN].copy(),
        test[RAW_FEATURE_COLUMNS].copy(),
        test["PassengerId"].copy(),
    )


def generate_submission(output_path=OUTPUT_PATH):
    X_train, y_train, X_test, passenger_ids = load_submission_data()

    # 所有预处理器只在带标签的训练集上拟合，test.csv 只执行 transform。
    engineer = FeatureEngineer()
    X_train = engineer.fit_transform(X_train)
    X_test = engineer.transform(X_test)

    filler = MissingValueFiller()
    X_train = filler.fit_transform(X_train)
    X_test = filler.transform(X_test)

    encoder = CategoricalEncoder()
    X_train = encoder.fit_transform(X_train)
    X_test = encoder.transform(X_test)

    X_train, X_test, _ = scale_features(X_train, X_test)

    model = LogisticRegression(
        learning_rate=0.05,
        epochs=3000,
        reg_strength=BEST_LAMBDA,
    ).fit(X_train, y_train)

    submission = pd.DataFrame(
        {
            "PassengerId": passenger_ids.to_numpy(),
            "Survived": model.predict(X_test),
        }
    )

    if len(submission) != 418:
        raise ValueError(f"提交文件应有 418 行，实际为 {len(submission)} 行")
    if list(submission.columns) != ["PassengerId", "Survived"]:
        raise ValueError("提交文件列名或顺序不正确")
    if not set(submission["Survived"].unique()).issubset({0, 1}):
        raise ValueError("Survived 只能包含 0 或 1")

    submission.to_csv(output_path, index=False)
    return submission


def main():
    submission = generate_submission()
    print(f"已生成: {OUTPUT_PATH.resolve()}")
    print("数据行数:", len(submission))
    print("列名:", list(submission.columns))
    print("预测分布:")
    print(submission["Survived"].value_counts().sort_index())
    print("\n前 5 行:")
    print(submission.head())


if __name__ == "__main__":
    main()
