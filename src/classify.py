"""Seçim + sınıflandırma deneyleri (hasta bazında 5-fold, eğitim dengeli alt kümede).

Çalıştırma (projects/braintumor içinden), sırayla:
    python -m src.classify --deney secim
    python -m src.classify --deney ana
    python -m src.classify --deney maske
    python -m src.classify --deney ablasyon
Sonuçlar results/ altına CSV olarak yazılır.
Yalnız bazı sınıflandırıcıları koşup mevcut sonuca eklemek için:
    python -m src.classify --deney ana --sadece LightGBM CatBoost
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.selection import YONTEMLER, Secici

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONUC = os.path.join(KOK, "results")
FOLDLAR = [1, 2, 3, 4, 5]

df = pd.read_csv(os.path.join(KOK, "temiz_veri", "meta.csv"))
Y = df["label"].values - 1
GRUP = df["hasta_kok"].values
FOLD = df["cv_fold"].values
DENGELI = df["dengeli"].values

SINIFLANDIRICILAR = {
    "SVM": (CalibratedClassifierCV(SVC(class_weight="balanced"), ensemble=False), {"estimator__C": [1, 10]}),
    "MLP": (MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, early_stopping=True, random_state=0),
            {"alpha": [1e-4, 1e-2]}),
    "RF": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0), {"max_depth": [None, 20]}),
    "kNN": (KNeighborsClassifier(weights="distance"), {"n_neighbors": [5, 11]}),
    "LR": (LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.1, 1]}),
    "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.1, subsample=0.8, tree_method="hist",
                              random_state=0, n_jobs=1), {"max_depth": [3, 6]}),
    "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                                class_weight="balanced", random_state=0, n_jobs=1, verbose=-1),
                 {"num_leaves": [15, 31]}),
    "CatBoost": (CatBoostClassifier(iterations=300, learning_rate=0.1, auto_class_weights="Balanced",
                                    random_seed=0, thread_count=1, verbose=0, allow_writing_files=False),
                 {"depth": [4, 6]}),
    "NaiveBayes": (GaussianNB(), {}),
    "KararAgaci": (DecisionTreeClassifier(class_weight="balanced", random_state=0), {"max_depth": [10, None]}),
}

_onbellek = {}


def yukle(yol, alan):
    if yol not in _onbellek:
        _onbellek[yol] = np.load(os.path.join(KOK, yol))[alan].astype(np.float32)
    return _onbellek[yol]


def kaynak_X(kaynak, k):
    """Bütün kesitlerin öznitelik matrisi. Derin öznitelikler fold'a özeldir (o fold'un eğitiminde ince ayarlı CNN)."""
    if kaynak.startswith("el_yapimi"):
        ek = {"el_yapimi": "uzman_ham", "el_yapimi_unet": "unet_ham",
              "el_yapimi_medyan": "uzman_medyan", "el_yapimi_medyan-clahe": "uzman_medyan-clahe"}[kaynak]
        return yukle(f"features/el_yapimi_{ek}.npz", "X")
    if kaynak == "birlesik":
        return np.hstack([kaynak_X("el_yapimi", k), kaynak_X("resnet50", k)])
    if kaynak == "resnet50_imagenet":  # ince ayarsız, fold'dan bağımsız (sızıntı deneyi)
        return yukle("features/resnet50_imagenet.npz", "X")
    return yukle(f"cnn/{kaynak}_fold{k}.npz", "oznitelik")


def metrikler(y, olasilik):
    p = olasilik.argmax(1)
    kes, duy, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"dogruluk": accuracy_score(y, p), "dengeli_dogruluk": balanced_accuracy_score(y, p),
            "kesinlik": kes, "duyarlilik": duy, "f1": f1}


def kos(kaynak, yontem, siniflandiricilar, ansambl=False, fold=FOLD, grup=GRUP):
    """Bir kaynak + seçim yöntemiyle 5 fold. Dönüş: (sonuç satırları, test tahmin satırları).
    fold/grup varsayılanı hasta düzeyi bölme; sızıntı deneyi kesit düzeyi fold ve kesit başına grup verir."""
    satirlar, tahminler = [], []
    for k in FOLDLAR:
        X = kaynak_X(kaynak, k)
        egt, test = (fold != k) & DENGELI, fold == k
        olcek = StandardScaler().fit(X[egt])
        X_egt, X_test = olcek.transform(X[egt]), olcek.transform(X[test])

        t = time.time()
        secici = Secici(yontem, seed=k).fit(X_egt, Y[egt])
        secim_suresi = time.time() - t
        Z_egt, Z_test = secici.transform(X_egt), secici.transform(X_test)

        olasiliklar, ic_skor = {}, {}
        for ad in siniflandiricilar:
            model, izgara = SINIFLANDIRICILAR[ad]
            ara = GridSearchCV(model, izgara, cv=GroupKFold(n_splits=3), scoring="balanced_accuracy", n_jobs=-1)
            ara.fit(Z_egt, Y[egt], groups=grup[egt])
            olasiliklar[ad] = ara.predict_proba(Z_test)
            ic_skor[ad] = ara.best_score_
        if ansambl:  # iç CV'de en iyi 3 modelin olasılık ortalaması (soft voting)
            en_iyi3 = sorted(ic_skor, key=ic_skor.get, reverse=True)[:3]
            olasiliklar["Ansambl"] = np.mean([olasiliklar[a] for a in en_iyi3], axis=0)
            ic_skor["Ansambl"] = np.nan

        for ad, olas in olasiliklar.items():
            for altkume, secim in [("tümü", np.ones(test.sum(), bool)), ("dengeli", DENGELI[test])]:
                satirlar.append({"kaynak": kaynak, "yontem": yontem, "siniflandirici": ad, "fold": k, "test": altkume,
                                 "oznitelik_sayisi": secici.oznitelik_sayisi(), "secim_suresi": secim_suresi,
                                 "ic_skor": ic_skor[ad], **metrikler(Y[test][secim], olas[secim])})
            tahminler.append(pd.DataFrame({"kaynak": kaynak, "yontem": yontem, "siniflandirici": ad, "fold": k,
                                           "no": df["no"].values[test], "y": Y[test],
                                           "p0": olas[:, 0], "p1": olas[:, 1], "p2": olas[:, 2]}))
        print(f"{kaynak} | {yontem} | fold {k} | {secici.oznitelik_sayisi()} öznitelik | "
              + " ".join(f"{s['siniflandirici']} {s['dengeli_dogruluk']:.3f}" for s in satirlar[-2 * len(olasiliklar)::2]))
    return satirlar, tahminler


def en_iyi_yontem(kaynak):
    """Seçim deneyinden, iç CV skoruna göre (test değil) en iyi seçim yöntemi."""
    s = pd.read_csv(os.path.join(SONUC, "secim.csv"))
    s = s[(s["kaynak"] == kaynak) & (s["test"] == "tümü")]
    return s.groupby("yontem")["ic_skor"].mean().idxmax()


def cnn_satirlari():
    satirlar, tahminler = [], []
    for ad in ["resnet50", "efficientnet_b0"]:
        for k in FOLDLAR:
            olas = np.load(os.path.join(KOK, "cnn", f"{ad}_fold{k}.npz"))["olasilik"]
            test = FOLD == k
            for altkume, secim in [("tümü", test), ("dengeli", test & DENGELI)]:
                satirlar.append({"kaynak": f"CNN uçtan uca ({ad})", "yontem": "-", "siniflandirici": ad, "fold": k,
                                 "test": altkume, **metrikler(Y[secim], olas[secim])})
            tahminler.append(pd.DataFrame({"kaynak": f"CNN uçtan uca ({ad})", "yontem": "-", "siniflandirici": ad,
                                           "fold": k, "no": df["no"].values[test], "y": Y[test],
                                           "p0": olas[test, 0], "p1": olas[test, 1], "p2": olas[test, 2]}))
    return satirlar, tahminler


def kaydet(ad, satirlar, tahminler=None, ekle=None):
    """ekle: sınıflandırıcı adları; verilirse mevcut dosyadaki o satırlar yenileriyle değişir, gerisi korunur."""
    os.makedirs(SONUC, exist_ok=True)
    s = pd.DataFrame(satirlar)
    t = pd.concat(tahminler) if tahminler else None
    if ekle:
        eski = pd.read_csv(os.path.join(SONUC, f"{ad}.csv"))
        s = pd.concat([eski[~eski["siniflandirici"].isin(ekle)], s], ignore_index=True)
        if t is not None:
            eski_t = pd.read_csv(os.path.join(SONUC, f"tahminler_{ad}.csv"))
            t = pd.concat([eski_t[~eski_t["siniflandirici"].isin(ekle)], t], ignore_index=True)
    s.to_csv(os.path.join(SONUC, f"{ad}.csv"), index=False)
    if t is not None:
        t.to_csv(os.path.join(SONUC, f"tahminler_{ad}.csv"), index=False)
    ozet = s[s["test"] == "tümü"].groupby(["kaynak", "yontem", "siniflandirici"], sort=False)
    print(ozet[["dogruluk", "dengeli_dogruluk", "f1"]].agg(["mean", "std"]).round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deney", choices=["secim", "ana", "maske", "ablasyon"], required=True)
    ap.add_argument("--sadece", nargs="+", choices=list(SINIFLANDIRICILAR),
                    help="ana deneyde yalnız bu sınıflandırıcıları koş, mevcut sonuca ekle (ansambl yeniden hesaplanmaz)")
    args = ap.parse_args()
    deney = args.deney

    satirlar, tahminler = [], []
    if args.sadece:
        if deney != "ana":
            ap.error("--sadece yalnız --deney ana ile kullanılır")
        for kaynak in ["el_yapimi", "resnet50", "birlesik"]:
            s, t = kos(kaynak, en_iyi_yontem(kaynak), args.sadece)
            satirlar += s
            tahminler += t
        kaydet(deney, satirlar, tahminler, ekle=args.sadece)
        return
    if deney == "secim":
        for kaynak in ["el_yapimi", "resnet50", "efficientnet_b0", "birlesik"]:
            for yontem in YONTEMLER:
                s, _ = kos(kaynak, yontem, ["SVM"])
                satirlar += s
    elif deney == "ana":
        for kaynak in ["el_yapimi", "resnet50", "birlesik"]:
            s, t = kos(kaynak, en_iyi_yontem(kaynak), list(SINIFLANDIRICILAR), ansambl=True)
            satirlar += s
            tahminler += t
        s, t = cnn_satirlari()
        satirlar += s
        tahminler += t
    else:
        kaynaklar = {"maske": ["el_yapimi", "el_yapimi_unet"],
                     "ablasyon": ["el_yapimi", "el_yapimi_medyan", "el_yapimi_medyan-clahe"]}[deney]
        yontem = en_iyi_yontem("el_yapimi")
        for kaynak in kaynaklar:
            s, t = kos(kaynak, yontem, ["SVM"])
            satirlar += s
            tahminler += t
    kaydet(deney, satirlar, tahminler)


if __name__ == "__main__":
    main()
