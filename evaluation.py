import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_pred, y_probability=None):
    """计算 Titanic 二分类实验的主要指标。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true 和 y_pred 必须是一维数组")
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("真实标签和预测标签必须非空且长度相同")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("y_true 只能包含 0 和 1")
    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError("y_pred 只能包含 0 和 1")

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_probability is not None:
        y_probability = np.asarray(y_probability)
        if y_probability.ndim != 1 or len(y_probability) != len(y_true):
            raise ValueError("预测概率必须是一维且与标签长度相同")
        if np.any((y_probability < 0) | (y_probability > 1)):
            raise ValueError("预测概率必须位于 [0, 1]")
        metrics["roc_auc"] = roc_auc_score(y_true, y_probability)
    return metrics


def print_evaluation(y_true, y_pred, y_probability=None):
    metrics = evaluate_predictions(y_true, y_pred, y_probability)
    print("模型评估结果:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("\n混淆矩阵:")
    print(
        pd.DataFrame(
            matrix,
            index=["实际未生还", "实际生还"],
            columns=["预测未生还", "预测生还"],
        )
    )
    print("\n分类报告:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["未生还", "生还"],
            digits=4,
            zero_division=0,
        )
    )
    return metrics


def find_classification_errors(X, y_true, y_pred, y_probability=None):
    result = X.reset_index(drop=True).copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(result) != len(y_true) or len(result) != len(y_pred):
        raise ValueError("X、y_true 和 y_pred 的长度必须相同")

    result["actual"] = y_true
    result["predicted"] = y_pred
    result["is_error"] = y_true != y_pred
    if y_probability is not None:
        y_probability = np.asarray(y_probability)
        if len(result) != len(y_probability):
            raise ValueError("预测概率长度与 X 不一致")
        result["survival_probability"] = y_probability
    return result[result["is_error"]].copy()
