"""Öznitelik seçimi. Her seçici yalnız eğitim kısmında fit edilir: fit(X, y) → transform(X)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

YONTEMLER = ["fisher", "lasso", "rf"]


def fisher_skoru(X, y):
    """Sınıflar arası varyans / sınıf içi varyans; büyük skor = ayırt edici öznitelik."""
    ortalama = X.mean(0)
    pay = np.zeros(X.shape[1])
    payda = np.zeros(X.shape[1])
    for c in np.unique(y):
        Xc = X[y == c]
        pay += len(Xc) * (Xc.mean(0) - ortalama) ** 2
        payda += len(Xc) * Xc.var(0)
    return pay / (payda + 1e-12)


class Secici:
    def __init__(self, yontem, k=100, seed=0):
        self.yontem, self.k, self.seed = yontem, k, seed

    def fit(self, X, y):
        if self.yontem == "fisher":
            skor = fisher_skoru(X, y)
        elif self.yontem == "lasso":
            # L1 cezalı doğrusal SVM: gereksiz özniteliklerin ağırlığı sıfıra iner
            model = LinearSVC(penalty="l1", dual=False, C=0.05, max_iter=5000).fit(X, y)
            self.secilen = np.flatnonzero(np.abs(model.coef_).sum(0) > 0)
            return self
        elif self.yontem == "rf":
            model = RandomForestClassifier(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(X, y)
            skor = model.feature_importances_
        self.secilen = np.argsort(skor)[::-1][:self.k]
        return self

    def transform(self, X):
        return X[:, self.secilen]

    def oznitelik_sayisi(self):
        return len(self.secilen)
