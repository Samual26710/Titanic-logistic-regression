from sklearn.model_selection import train_test_split

from feature_selection import load_and_select_features


def split_dataset(X, y, test_size=0.2, random_state=42):
    """在任何数据预处理之前，分层划分训练集和验证集。"""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def main():
    X, y = load_and_select_features()
    X_train, X_valid, y_train, y_valid = split_dataset(X, y)
    print("训练集大小:", X_train.shape[0])
    print("验证集大小:", X_valid.shape[0])
    print("训练集生还率:", round(y_train.mean(), 4))
    print("验证集生还率:", round(y_valid.mean(), 4))


if __name__ == "__main__":
    main()
