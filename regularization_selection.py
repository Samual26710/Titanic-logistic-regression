import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from feature_selection import load_and_select_features
from logistic_regression import LogisticRegression
from scaling import preprocess_split
from split_data import split_dataset


DEFAULT_LAMBDAS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)


def cross_validate_l2(
    X,
    y,
    lambda_values=DEFAULT_LAMBDAS,
    n_splits=5,
    learning_rate=0.05,
    epochs=3000,
    random_state=42,
):
    """通过分层交叉验证比较 λ；每一折独立拟合完整预处理流程。"""
    lambda_values = tuple(float(value) for value in lambda_values)
    if not lambda_values or any(value < 0 for value in lambda_values):
        raise ValueError("lambda_values 必须是非空的非负数序列")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    rows = []

    for reg_strength in lambda_values:
        fold_accuracy = []
        fold_f1 = []
        fold_auc = []
        fold_weight_norm = []

        for train_index, valid_index in splitter.split(X, y):
            X_train = X.iloc[train_index].copy()
            X_valid = X.iloc[valid_index].copy()
            y_train = y.iloc[train_index].to_numpy()
            y_valid = y.iloc[valid_index].to_numpy()

            X_train, X_valid, *_ = preprocess_split(X_train, X_valid)
            model = LogisticRegression(
                learning_rate=learning_rate,
                epochs=epochs,
                reg_strength=reg_strength,
            ).fit(X_train, y_train)

            probability = model.predict_proba(X_valid)
            prediction = (probability >= 0.5).astype(int)
            fold_accuracy.append(accuracy_score(y_valid, prediction))
            fold_f1.append(f1_score(y_valid, prediction, zero_division=0))
            fold_auc.append(roc_auc_score(y_valid, probability))
            fold_weight_norm.append(np.linalg.norm(model.weights))

        rows.append(
            {
                "lambda": reg_strength,
                "accuracy_mean": np.mean(fold_accuracy),
                "accuracy_std": np.std(fold_accuracy),
                "f1_mean": np.mean(fold_f1),
                "f1_std": np.std(fold_f1),
                "roc_auc_mean": np.mean(fold_auc),
                "roc_auc_std": np.std(fold_auc),
                "weight_norm_mean": np.mean(fold_weight_norm),
            }
        )

    results = pd.DataFrame(rows)
    # 目标是 0/1 分类质量，因此以 F1 为主；再用 Accuracy、AUC 打破并列。
    # 完全相同时偏向更小的 λ，避免不必要的过强约束。
    results = results.sort_values(
        ["f1_mean", "accuracy_mean", "roc_auc_mean", "lambda"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    return results, float(results.loc[0, "lambda"])


def main():
    X, y = load_and_select_features()

    # 先保留最终验证集；λ 的交叉验证选择只在训练部分进行。
    X_train, X_valid, y_train, y_valid = split_dataset(X, y)
    results, best_lambda = cross_validate_l2(X_train, y_train)

    print("λ 的 5 折交叉验证结果（按平均 F1 排序）:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\n最佳 λ: {best_lambda:g}")

    # 只在选定 λ 后使用一次保留验证集，得到更可信的最终估计。
    X_train_processed, X_valid_processed, *_ = preprocess_split(X_train, X_valid)
    final_model = LogisticRegression(
        learning_rate=0.05,
        epochs=3000,
        reg_strength=best_lambda,
    ).fit(X_train_processed, y_train)
    probability = final_model.predict_proba(X_valid_processed)
    prediction = final_model.predict(X_valid_processed)

    print("\n保留验证集结果:")
    print(f"Accuracy: {accuracy_score(y_valid, prediction):.4f}")
    print(f"F1:       {f1_score(y_valid, prediction):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_valid, probability):.4f}")
    print(f"权重范数: {np.linalg.norm(final_model.weights):.4f}")


if __name__ == "__main__":
    main()
