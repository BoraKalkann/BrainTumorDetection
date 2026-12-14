"""Rapor tabloları, karmaşıklık matrisleri, ROC eğrileri ve McNemar testleri.
classify.py'nin dört deneyi bittikten sonra (projects/braintumor içinden):
    python -m src.evaluate
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONUC = os.path.join(KOK, "results")
SINIFLAR = ["meningioma", "glioma", "pituitary"]
METRIKLER = ["dogruluk", "dengeli_dogruluk", "kesinlik", "duyarlilik", "f1"]
ANAHTAR = ["kaynak", "yontem", "siniflandirici"]


def oku(ad):
    return pd.read_csv(os.path.join(SONUC, f"{ad}.csv"))


def rapor_tablosu(deney):
    """Her model için 5 fold ortalaması ± standart sapma, 'tümü' ve 'dengeli' test kümeleri."""
    s = oku(deney)
    g = s.groupby(ANAHTAR + ["test"], sort=False)[METRIKLER]
    ort, std = g.mean(), g.std()
    tablo = ort.copy()
    for m in METRIKLER:
        tablo[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(ort[m], std[m])]
    tablo.reset_index().to_csv(os.path.join(SONUC, f"rapor_{deney}.csv"), index=False, encoding="utf-8-sig")
    return ort.reset_index()


def tahminler(deney, kaynak, yontem, siniflandirici):
    t = oku(f"tahminler_{deney}")
    t = t[(t["kaynak"] == kaynak) & (t["yontem"] == yontem) & (t["siniflandirici"] == siniflandirici)]
    t = t.sort_values("no")
    return t["y"].values, t[["p0", "p1", "p2"]].values, t["no"].values


def secili_modeller(ana):
    """Şekiller için: genel en iyi, el yapımının en iyisi ve uçtan uca ResNet-50 (test 'tümü' doğruluğuna göre).
    Naive Bayes hariç: olasılıkları 0/1'e yapışık olduğu için ROC eğrisi köşeli ve AUC yanıltıcı çıkıyor."""
    ana = ana[ana["test"] == "tümü"]
    cnn = ana["kaynak"].str.startswith("CNN")
    en_iyi = ana[~cnn & (ana["siniflandirici"] != "NaiveBayes")].sort_values("dogruluk").iloc[-1]
    el = ana[ana["kaynak"] == "el_yapimi"].sort_values("dogruluk").iloc[-1]
    uctan = ana[ana["kaynak"] == "CNN uçtan uca (resnet50)"].iloc[0]
    return {
        f"En iyi: {en_iyi['kaynak']} + {en_iyi['siniflandirici']}": tuple(en_iyi[ANAHTAR]),
        f"El yapımı: {el['siniflandirici']}": tuple(el[ANAHTAR]),
        "Uçtan uca CNN (ResNet-50)": tuple(uctan[ANAHTAR]),
    }


def karmasiklik_ve_roc(modeller):
    fig_cm, ax_cm = plt.subplots(1, len(modeller), figsize=(5 * len(modeller), 4.5))
    fig_roc, ax_roc = plt.subplots(1, len(modeller), figsize=(5 * len(modeller), 4.5))
    sinif_satirlari, auc_satirlari = [], []
    for i, (baslik, anahtar) in enumerate(modeller.items()):
        y, olas, _ = tahminler("ana", *anahtar)
        tahmin = olas.argmax(1)

        cm = confusion_matrix(y, tahmin, labels=[0, 1, 2])
        oran = cm / cm.sum(1, keepdims=True)
        ax_cm[i].imshow(oran, cmap="Blues", vmin=0, vmax=1)
        for a in range(3):
            for b in range(3):
                renk = "white" if oran[a, b] > 0.5 else "black"
                ax_cm[i].text(b, a, f"{cm[a, b]}\n%{100 * oran[a, b]:.1f}", ha="center", va="center", color=renk)
        ax_cm[i].set_xticks(range(3), SINIFLAR)
        ax_cm[i].set_yticks(range(3), SINIFLAR)
        ax_cm[i].set_xlabel("Tahmin")
        ax_cm[i].set_ylabel("Gerçek")
        ax_cm[i].set_title(baslik, fontsize=10)

        for c, sinif in enumerate(SINIFLAR):
            fpr, tpr, _ = roc_curve(y == c, olas[:, c])
            auc = roc_auc_score(y == c, olas[:, c])
            ax_roc[i].plot(fpr, tpr, label=f"{sinif} (AUC {auc:.3f})")
            auc_satirlari.append({"model": baslik, "sinif": sinif, "auc": round(auc, 4)})
        ax_roc[i].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax_roc[i].set_xlabel("Yanlış pozitif oranı")
        ax_roc[i].set_ylabel("Doğru pozitif oranı")
        ax_roc[i].set_title(baslik, fontsize=10)
        ax_roc[i].legend(loc="lower right", fontsize=9)

        kes, duy, f1, destek = precision_recall_fscore_support(y, tahmin, labels=[0, 1, 2], zero_division=0)
        for c, sinif in enumerate(SINIFLAR):
            sinif_satirlari.append({"model": baslik, "sinif": sinif, "kesinlik": round(kes[c], 4),
                                    "duyarlilik": round(duy[c], 4), "f1": round(f1[c], 4), "kesit": destek[c]})

    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(SONUC, "karmasiklik_matrisleri.png"), dpi=150)
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(SONUC, "roc_egrileri.png"), dpi=150)
    pd.DataFrame(sinif_satirlari).to_csv(os.path.join(SONUC, "sinif_bazinda.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(auc_satirlari).to_csv(os.path.join(SONUC, "auc.csv"), index=False, encoding="utf-8-sig")


def hasta_duzeyi():
    """Her test hastası için kesit olasılıklarının ortalaması → hasta başına tek tahmin (209 hasta).
    Dönüş: hasta düzeyi tahmin tablosu (McNemar için)."""
    meta = pd.read_csv(os.path.join(KOK, "temiz_veri", "meta.csv"))[["no", "hasta_kok"]]
    t = oku("tahminler_ana").merge(meta, on="no")
    h = t.groupby(ANAHTAR + ["fold", "hasta_kok"], sort=False).agg(
        y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"), kesit=("no", "size")).reset_index()

    satirlar = []
    for anahtar, g in h.groupby(ANAHTAR + ["fold"], sort=False):
        y, tahmin = g["y"].values, g[["p0", "p1", "p2"]].values.argmax(1)
        _, _, f1, _ = precision_recall_fscore_support(y, tahmin, average="macro", zero_division=0)
        satirlar.append({**dict(zip(ANAHTAR + ["fold"], anahtar)), "hasta": len(g),
                         "dogruluk": accuracy_score(y, tahmin), "dengeli_dogruluk": balanced_accuracy_score(y, tahmin),
                         "f1": f1})
    s = pd.DataFrame(satirlar)
    g = s.groupby(ANAHTAR, sort=False)
    ort, std = g[["dogruluk", "dengeli_dogruluk", "f1"]].mean(), g[["dogruluk", "dengeli_dogruluk", "f1"]].std()
    tablo = ort.copy()
    for m in ["dogruluk", "dengeli_dogruluk", "f1"]:
        tablo[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(ort[m], std[m])]
    tablo["hasta"] = g["hasta"].sum()
    tablo.reset_index().to_csv(os.path.join(SONUC, "rapor_hasta.csv"), index=False, encoding="utf-8-sig")
    print("\nHasta düzeyi (kesit olasılıklarının ortalaması):\n", tablo.reset_index().to_string(index=False))
    return h


def mcnemar_hasta(h, ad_a, a, ad_b, b):
    secim = [h[(h["kaynak"] == x[0]) & (h["yontem"] == x[1]) & (h["siniflandirici"] == x[2])].sort_values("hasta_kok")
             for x in (a, b)]
    assert (secim[0]["hasta_kok"].values == secim[1]["hasta_kok"].values).all()
    dogru = [g[["p0", "p1", "p2"]].values.argmax(1) == g["y"].values for g in secim]
    yalniz_a, yalniz_b = int((dogru[0] & ~dogru[1]).sum()), int((~dogru[0] & dogru[1]).sum())
    p = binomtest(yalniz_a, yalniz_a + yalniz_b, 0.5).pvalue if yalniz_a + yalniz_b else 1.0
    return {"A": f"{ad_a} (hasta düzeyi)", "B": f"{ad_b} (hasta düzeyi)", "A_dogruluk": round(dogru[0].mean(), 4),
            "B_dogruluk": round(dogru[1].mean(), 4), "yalniz_A_dogru": yalniz_a, "yalniz_B_dogru": yalniz_b,
            "p": p, "anlamli (p<0.05)": p < 0.05}


def mcnemar(ad_a, a, ad_b, b):
    """Aynı kesitlerde iki model: b01 = yalnız A doğru, b10 = yalnız B doğru. Kesin binom testi (iki yönlü)."""
    y_a, olas_a, no_a = tahminler(*a)
    y_b, olas_b, no_b = tahminler(*b)
    assert (no_a == no_b).all()
    dogru_a, dogru_b = olas_a.argmax(1) == y_a, olas_b.argmax(1) == y_b
    yalniz_a, yalniz_b = int((dogru_a & ~dogru_b).sum()), int((~dogru_a & dogru_b).sum())
    p = binomtest(yalniz_a, yalniz_a + yalniz_b, 0.5).pvalue if yalniz_a + yalniz_b else 1.0
    return {"A": ad_a, "B": ad_b, "A_dogruluk": round(dogru_a.mean(), 4), "B_dogruluk": round(dogru_b.mean(), 4),
            "yalniz_A_dogru": yalniz_a, "yalniz_B_dogru": yalniz_b, "p": p, "anlamli (p<0.05)": p < 0.05}


def main():
    ana = None
    for deney in ["secim", "ana", "maske", "ablasyon"]:
        ort = rapor_tablosu(deney)
        if deney == "ana":
            ana = ort
    modeller = secili_modeller(ana)
    karmasiklik_ve_roc(modeller)

    (ad_en_iyi, en_iyi), (ad_el, el), (ad_cnn, cnn) = modeller.items()
    yontem_el = el[1]
    testler = [
        mcnemar(ad_en_iyi, ("ana", *en_iyi), ad_cnn, ("ana", *cnn)),
        mcnemar(ad_en_iyi, ("ana", *en_iyi), ad_el, ("ana", *el)),
        mcnemar("Uzman maskesi", ("maske", "el_yapimi", yontem_el, "SVM"),
                "U-Net maskesi", ("maske", "el_yapimi_unet", yontem_el, "SVM")),
        mcnemar("Ham", ("ablasyon", "el_yapimi", yontem_el, "SVM"),
                "Medyan + CLAHE", ("ablasyon", "el_yapimi_medyan-clahe", yontem_el, "SVM")),
    ]
    h = hasta_duzeyi()
    testler.append(mcnemar_hasta(h, ad_en_iyi, en_iyi, ad_cnn, cnn))
    mc = pd.DataFrame(testler)
    mc.to_csv(os.path.join(SONUC, "mcnemar.csv"), index=False, encoding="utf-8-sig")

    print("Şekiller için seçilen modeller:", *modeller, sep="\n  ")
    print("\nSınıf bazında:\n", pd.read_csv(os.path.join(SONUC, "sinif_bazinda.csv")).to_string(index=False))
    print("\nAUC:\n", pd.read_csv(os.path.join(SONUC, "auc.csv")).to_string(index=False))
    print("\nMcNemar:\n", mc.to_string(index=False))
    print(f"\nYazılanlar: {SONUC}")


if __name__ == "__main__":
    main()
