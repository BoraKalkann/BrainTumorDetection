"""Sızıntı deneyi: aynı hat, iki bölme. Hasta düzeyi (cv_fold) vs kesit düzeyi (hastaya bakmadan rastgele).
Önce: python -m src.frozen_features ve classify --deney secim (seçim yöntemi oradan alınır).
Çalıştırma (projects/braintumor içinden):
    python -m src.leakage
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.classify import FOLD, GRUP, SONUC, Y, en_iyi_yontem, kos

KAYNAKLAR = ["el_yapimi", "resnet50_imagenet"]


def kesit_duzeyi_fold():
    """Kesitler hastaya bakılmadan sınıf oranı korunarak rastgele 5 fold'a dağıtılır (yanlış ama yaygın yöntem)."""
    fold = np.zeros(len(Y), dtype=int)
    for k, (_, test) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Y, Y), start=1):
        fold[test] = k
    return fold


def main():
    yontem = en_iyi_yontem("el_yapimi")
    kesit_fold = kesit_duzeyi_fold()
    kesit_grup = np.arange(len(Y))  # iç CV de kesit düzeyinde (sızıntılı hattın tamamı)
    ortak = sum(len(set(GRUP[kesit_fold == k]) & set(GRUP[kesit_fold != k])) for k in range(1, 6))
    print(f"Kesit düzeyi bölmede test hastalarının eğitimde de görünme sayısı (5 fold toplamı): {ortak}")

    satirlar = []
    for kaynak in KAYNAKLAR:
        for bolme, fold, grup in [("hasta", FOLD, GRUP), ("kesit", kesit_fold, kesit_grup)]:
            s, _ = kos(kaynak, yontem, ["SVM"], fold=fold, grup=grup)
            for r in s:
                r["bolme"] = bolme
            satirlar += s

    s = pd.DataFrame(satirlar)
    os.makedirs(SONUC, exist_ok=True)
    s.to_csv(os.path.join(SONUC, "sizinti.csv"), index=False)

    t = s[s["test"] == "tümü"].groupby(["kaynak", "bolme"])[["dogruluk", "dengeli_dogruluk", "f1"]].agg(["mean", "std"])
    print(t.round(3).to_string())
    ozet = s[s["test"] == "tümü"].pivot_table(index="kaynak", columns="bolme", values="dogruluk", aggfunc="mean")
    ozet["şişme (puan)"] = 100 * (ozet["kesit"] - ozet["hasta"])
    print("\nDoğruluk: hasta düzeyi vs kesit düzeyi bölme\n", ozet.round(3).to_string())
    ozet.round(4).to_csv(os.path.join(SONUC, "sizinti_ozet.csv"), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
