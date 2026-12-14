
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from src.preprocess import genislet, halkalar, on_isle

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "temiz_veri")
SEVIYE = 20  
UZAKLIK = 4  
HALKA = 2


def nicemle(img):
    return (img.astype(np.int32) * SEVIYE) // 256


def histogram(q, bolge):
    sayim = np.bincount(q[bolge], minlength=SEVIYE).astype(np.float64)
    return sayim / max(sayim.sum(), 1)


def glcm(q, bolge):
    H, W = q.shape
    d = UZAKLIK
    ortalama = np.zeros((SEVIYE, SEVIYE))
    for dy, dx in [(0, d), (-d, d), (-d, 0), (-d, -d)]:
        y0, y1 = max(0, -dy), H - max(0, dy)
        x0, x1 = max(0, -dx), W - max(0, dx)
        a, b = q[y0:y1, x0:x1], q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        ikisi_de_icerde = bolge[y0:y1, x0:x1] & bolge[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        m = np.bincount(a[ikisi_de_icerde] * SEVIYE + b[ikisi_de_icerde], minlength=SEVIYE * SEVIYE)
        m = m.reshape(SEVIYE, SEVIYE).astype(np.float64)
        m = m + m.T
        if m.sum() > 0:
            ortalama += m / m.sum()
    ortalama /= 4
    return ortalama[np.triu_indices(SEVIYE)]


def kafa_bolgesi(img):
    _, esik = cv2.threshold(cv2.GaussianBlur(img, (0, 0), 2), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(esik, connectivity=8)
    en_buyuk = (etiket == 1 + ist[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8) * 255
    konturlar, _ = cv2.findContours(en_buyuk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    dolu = np.zeros_like(en_buyuk)
    cv2.drawContours(dolu, konturlar, -1, 255, cv2.FILLED)
    return dolu


def oznitelik(img, maske):
    yedek = maske.max() == 0
    bolge = kafa_bolgesi(img) if yedek else genislet((maske > 0).astype(np.uint8) * 255)
    halka = halkalar(bolge, HALKA)
    q = nicemle(img)
    parcalar = []
    for h in range(1, HALKA + 1):  
        parcalar += [histogram(q, halka == h), glcm(q, halka == h)]
    return np.concatenate(parcalar), yedek


def oznitelik_adlari():
    i, j = np.triu_indices(SEVIYE)
    adlar = []
    for h in range(1, HALKA + 1):
        adlar += [f"h{h}_hist{k}" for k in range(SEVIYE)]
        adlar += [f"h{h}_glcm{a}_{b}" for a, b in zip(i, j)]
    return adlar


def unet_maskeleri():
    maskeler = {}
    for k in range(1, 6):
        z = np.load(os.path.join(KOK, "unet", f"fold{k}.npz"))
        maskeler.update(zip(z["no"].tolist(), z["maske"]))
    return maskeler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maske", choices=["uzman", "unet"], required=True)
    ap.add_argument("--on-isleme", nargs="*", default=[], choices=["gauss", "medyan", "clahe"])
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(VERI, "meta.csv"))
    unet = unet_maskeleri() if args.maske == "unet" else None

    X, yedekler = [], []
    for i, r in enumerate(df.itertuples()):
        img = on_isle(cv2.imread(os.path.join(VERI, "goruntuler", r.dosya), 0), args.on_isleme)
        if unet is None:
            maske = cv2.imread(os.path.join(VERI, "maskeler", r.dosya), 0)
        else:
            maske = unet[r.no]
        x, yedek = oznitelik(img, maske)
        X.append(x)
        yedekler.append(yedek)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(df)}")

    ad = "-".join(args.on_isleme) or "ham"
    cikis = os.path.join(KOK, "features", f"el_yapimi_{args.maske}_{ad}.npz")
    os.makedirs(os.path.dirname(cikis), exist_ok=True)
    np.savez_compressed(cikis, no=df["no"].values, X=np.array(X, dtype=np.float32),
                        adlar=np.array(oznitelik_adlari()), yedek=np.array(yedekler))
    print(f"{cikis} | {len(X)} kesit x {len(X[0])} öznitelik | yedek bölge: {sum(yedekler)} kesit")


if __name__ == "__main__":
    main()
