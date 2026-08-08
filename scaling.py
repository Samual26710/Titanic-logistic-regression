from sklearn.preprocessing import StandardScaler

from categorical_encoding import CategoricalEncoder
from feature_selection import FeatureEngineer, load_and_select_features
from missing_value import MissingValueFiller
from split_data import split_dataset


def scale_features(X_train, X_valid):
    """只在训练集上拟合缩放器，再变换训练集与验证集。"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    return X_train_scaled, X_valid_scaled, scaler


def show_scaling_results(X_train_scaled, X_valid_scaled):
    print("训练集缩放后的均值:", X_train_scaled.mean(axis=0))
    print("训练集缩放后的标准差:", X_train_scaled.std(axis=0))
    print("验证集缩放后的均值:", X_valid_scaled.mean(axis=0))
    print("验证集缩放后的标准差:", X_valid_scaled.std(axis=0))


def preprocess_split(X_train, X_valid):
    """拟合训练集预处理器并变换一对原始训练集、验证集。"""
    engineer = FeatureEngineer()
    X_train = engineer.fit_transform(X_train)
    X_valid = engineer.transform(X_valid)

    filler = MissingValueFiller()
    X_train = filler.fit_transform(X_train)
    X_valid = filler.transform(X_valid)

    encoder = CategoricalEncoder()
    X_train = encoder.fit_transform(X_train)
    X_valid = encoder.transform(X_valid)

    feature_names = list(X_train.columns)
    X_train, X_valid, scaler = scale_features(X_train, X_valid)
    return X_train, X_valid, engineer, filler, encoder, scaler, feature_names


def prepare_data(return_all=False):
    """执行无泄漏的特征工程、缺失值填充、编码和缩放。"""
    X, y = load_and_select_features()
    X_train, X_valid, y_train, y_valid = split_dataset(X, y)

    (
        X_train_scaled,
        X_valid_scaled,
        engineer,
        filler,
        encoder,
        scaler,
        feature_names,
    ) = preprocess_split(X_train, X_valid)
    basic = (X_train_scaled, X_valid_scaled, y_train, y_valid, filler, scaler)
    if return_all:
        return basic + (engineer, encoder, feature_names)
    return basic


def main():
    result = prepare_data(return_all=True)
    X_train, X_valid, _, _, filler, _, engineer, _, feature_names = result
    print("训练集拟合的船票种类数:", len(engineer.ticket_counts_))
    print("Age 全局回退中位数:", filler.numeric_medians_["Age"])
    print("编码后特征数:", len(feature_names))
    print("编码后特征名:", feature_names)
    show_scaling_results(X_train, X_valid)


if __name__ == "__main__":
    main()
