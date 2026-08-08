import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from feature_selection import load_and_select_features
from logistic_regression import LogisticRegression
from scaling import preprocess_split
from split_data import split_dataset


def model_factories():
    """每次调用工厂都返回一个全新模型，防止交叉验证折之间共享状态。"""
    return {
        "custom_logistic_l2": lambda: LogisticRegression(
            learning_rate=0.05,
            epochs=3000,
            reg_strength=10.0,
        ),
        "sklearn_logistic": lambda: SklearnLogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            max_iter=2000,
            random_state=42,
        ),
        "decision_tree": lambda: DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=8,
            random_state=42,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=500,
            max_depth=7,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        ),
        "gradient_boosting": lambda: GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=5,
            random_state=42,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def calculate_metrics(model, X, y):
    prediction = model.predict(X)
    probability = model.predict_proba(X)
    # 手写模型返回一维概率；sklearn 返回两列概率。
    if np.asarray(probability).ndim == 2:
        probability = probability[:, 1]
    return {
        "accuracy": accuracy_score(y, prediction),
        "f1": f1_score(y, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
    }


def compare_models(X, y, n_splits=5, random_state=42):
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    scores = {name: [] for name in model_factories()}

    for train_index, valid_index in splitter.split(X, y):
        X_train = X.iloc[train_index].copy()
        X_valid = X.iloc[valid_index].copy()
        y_train = y.iloc[train_index].to_numpy()
        y_valid = y.iloc[valid_index].to_numpy()

        # 每一折独立拟合特征工程、填充、编码和缩放，防止数据泄漏。
        X_train, X_valid, *_ = preprocess_split(X_train, X_valid)
        for name, factory in model_factories().items():
            model = factory().fit(X_train, y_train)
            scores[name].append(calculate_metrics(model, X_valid, y_valid))

    rows = []
    for name, fold_scores in scores.items():
        row = {"model": name}
        for metric in ("accuracy", "f1", "roc_auc"):
            values = [score[metric] for score in fold_scores]
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values)
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["accuracy_mean", "f1_mean", "roc_auc_mean"],
        ascending=False,
    ).reset_index(drop=True)


def evaluate_holdout(X_train, X_valid, y_train, y_valid):
    X_train, X_valid, *_ = preprocess_split(X_train, X_valid)
    rows = []
    for name, factory in model_factories().items():
        model = factory().fit(X_train, y_train)
        rows.append({"model": name, **calculate_metrics(model, X_valid, y_valid)})
    return pd.DataFrame(rows).sort_values(
        ["accuracy", "f1", "roc_auc"], ascending=False
    ).reset_index(drop=True)


def main():
    X, y = load_and_select_features()
    X_train, X_holdout, y_train, y_holdout = split_dataset(X, y)

    cv_results = compare_models(X_train, y_train)
    print("训练部分的 5 折交叉验证结果:")
    print(cv_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    holdout_results = evaluate_holdout(X_train, X_holdout, y_train, y_holdout)
    print("\n保留验证集结果（未用于模型选择或拟合预处理器）:")
    print(holdout_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
