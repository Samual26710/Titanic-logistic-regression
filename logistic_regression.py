import numpy as np

class LogisticRegression:
    """使用批量梯度下降训练、支持 L2 正则化的二分类逻辑回归。"""

    def __init__(self, learning_rate=0.01, epochs=1000, reg_strength=0.0):
        if learning_rate <= 0:
            raise ValueError("learning_rate 必须大于 0")
        if epochs <= 0:
            raise ValueError("epochs 必须大于 0")
        if reg_strength < 0:
            raise ValueError("reg_strength（λ）不能小于 0")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.reg_strength = reg_strength
        self.weights=None
        self.bias=None

    @staticmethod
    def sigmoid(z):
        z=np.clip(z, -500, 500)  # Prevent overflow
        return 1/(1+np.exp(-z))

    def fit(self,X,y):
        X=np.asarray(X, dtype=float)
        y=np.asarray(y, dtype=float)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("X 必须是二维数组，y 必须是一维数组")
        if len(X) != len(y):
            raise ValueError("X 和 y 的样本数量不一致")

        n_samples,n_features=X.shape

        self.weights=np.zeros(n_features)
        self.bias=0.0

        for _ in range(self.epochs):
            z=np.dot(X,self.weights)+self.bias

            y_probability=self.sigmoid(z)

            error=y_probability-y

            dw=np.dot(X.T,error)/n_samples

            # L2 惩罚项为 λ/(2n) * ||w||²，因此梯度增加 λ/n * w。
            # 偏置不代表输入特征，不对 bias 进行正则化。
            dw += self.reg_strength * self.weights / n_samples
            db=np.sum(error)/n_samples

            self.weights-=self.learning_rate*dw
            self.bias-=self.learning_rate*db

        return self

    def predict_proba(self,X):
        if self.weights is None:
            raise RuntimeError("必须先调用 fit，再进行预测")
        X=np.asarray(X, dtype=float)
        z=np.dot(X,self.weights)+self.bias
        return self.sigmoid(z)

    def predict(self,X, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold 必须位于 0 到 1 之间")
        probabilities=self.predict_proba(X)
        return (probabilities>=threshold).astype(int)
