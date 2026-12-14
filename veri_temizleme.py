import hashlib
import io
import os
import zipfile

import cv2
import h5py
import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
cikis = os.path.join(root, "temiz_veri")
SINIFLAR = {1: "meningioma", 2: "glioma", 3: "pituitary"}
HEDEF = 512
ALT_YUZDE, UST_YUZDE = 0.5, 99.5
MAKS_KESIT = 10


def mat_kaynaklari():
    gorulen = set()
    for dirpath, _, files in os.walk(root):
        if os.path.abspath(dirpath).startswith(cikis):
            continue
        for ad in sorted(files):
            if ad.endswith(".mat") and ad != "cvind.mat":
                with h5py.File(os.path.join(dirpath, ad), "r") as f:
                    yield os.path.basename(dirpath), ad, f
                gorulen.add(ad)
    for zad in sorted(os.listdir(root)):
        if zad.endswith(".zip"):
            with zipfile.ZipFile(os.path.join(root, zad)) as z:
                for ad in z.namelist():
                    ad_kisa = os.path.basename(ad)
                    if ad_kisa.endswith(".mat") and ad_kisa not in gorulen:
                        with h5py.File(io.BytesIO(z.read(ad)), "r") as f:
                            yield zad, ad_kisa, f
                        gorulen.add(ad_kisa)


def normalize(img):
    beyin = img[img > 0]
    alt, ust = np.percentile(beyin if beyin.size else img, [ALT_YUZDE, UST_YUZDE])
    img = np.clip(img, alt, ust)
    return np.round(255 * (img - alt) / (ust - alt + 1e-6)).astype(np.uint8)


def gruplu_katmanli_fold(df, k=5):
    sayim = pd.crosstab(df["hasta_kok"], df["label"])
    hedef = sayim.sum().values / k
    fold_sayim = np.zeros((k, len(hedef)))
    atama = {}
    for hasta in sayim.sum(axis=1).sort_values(ascending=False, kind="stable").index:
        g = sayim.loc[hasta].values
        maliyet = [((fold_sayim[i] + g - hedef) ** 2).sum() - ((fold_sayim[i] - hedef) ** 2).sum()
                   for i in range(k)]
        en_iyi = int(np.argmin(maliyet))
        fold_sayim[en_iyi] += g
        atama[hasta] = en_iyi + 1
    return df["hasta_kok"].map(atama)


os.makedirs(os.path.join(cikis, "goruntuler"), exist_ok=True)
os.makedirs(os.path.join(cikis, "maskeler"), exist_ok=True)

rows, sorunlar, hashler = [], [], {}
for kaynak, ad, f in mat_kaynaklari():
    no = int(os.path.splitext(ad)[0])
    try:
        c = f["cjdata"]
        img = c["image"][()].T.astype(np.float64)
        label = int(c["label"][()].item())
        pid = "".join(chr(x) for x in c["PID"][()].flatten())
        maske = c["tumorMask"][()].T.astype(np.uint8)
    except Exception as e:
        sorunlar.append((no, "okunamadı", str(e)))
        continue

    if not np.isfinite(img).all():
        sorunlar.append((no, "NaN/Inf", ""))
        continue
    if label not in SINIFLAR:
        sorunlar.append((no, "geçersiz etiket", label))
        continue
    if img.max() == img.min():
        sorunlar.append((no, "sabit görüntü", ""))
        continue

    h = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()
    if h in hashler:
        sorunlar.append((no, "birebir kopya", f"{hashler[h]}.mat ile aynı"))
        continue
    hashler[h] = no

    orijinal_boyut = img.shape[0]
    if img.shape != (HEDEF, HEDEF):
        img = cv2.resize(img, (HEDEF, HEDEF), interpolation=cv2.INTER_CUBIC)
        maske = cv2.resize(maske, (HEDEF, HEDEF), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(os.path.join(cikis, "goruntuler", f"{no}.png"), normalize(img))
    cv2.imwrite(os.path.join(cikis, "maskeler", f"{no}.png"), maske * 255)

    rows.append({
        "no": no,
        "dosya": f"{no}.png",
        "kaynak": kaynak,
        "label": label,
        "sinif": SINIFLAR[label],
        "hasta_id": pid,
        "hasta_kok": pid[:-1] if pid[-1].isalpha() and pid[:-1].startswith("MR") else pid,
        "orijinal_boyut": orijinal_boyut,
    })

df = pd.DataFrame(rows).sort_values("no").reset_index(drop=True)

with h5py.File(os.path.join(root, "cvind.mat"), "r") as f:
    cv = f["cvind"][()].flatten().astype(int)
df["cv_fold_orijinal"] = cv[df["no"] - 1]
df["cv_fold"] = gruplu_katmanli_fold(df)

secilen = [g.index[np.linspace(0, len(g) - 1, min(len(g), MAKS_KESIT)).round().astype(int)]
           for _, g in df.groupby("hasta_kok")]
df["dengeli"] = df.index.isin(np.concatenate(secilen))

df.to_csv(os.path.join(cikis, "meta.csv"), index=False, encoding="utf-8-sig")

tasinan = (df["cv_fold"] != df["cv_fold_orijinal"]).sum()
birden_fazla = df.groupby("hasta_kok")["hasta_id"].nunique()
satirlar = [
    "MRI Görüntülerinden Beyin Tümörü Sınıflandırılması - Veri Temizleme Raporu",
    "=" * 72,
    f"Temiz görüntü sayısı      : {len(df)}",
    f"Elenen görüntü sayısı     : {sum(not s[1].startswith('uyarı') for s in sorunlar)}",
    f"Hasta ID (orijinal)       : {df['hasta_id'].nunique()}",
    f"Hasta (ek atılmış, gerçek): {df['hasta_kok'].nunique()}",
    f"Birden fazla ID'li hasta  : {(birden_fazla > 1).sum()}",
    f"Büyütülen 256x256 görüntü : {(df['orijinal_boyut'] != HEDEF).sum()}",
    f"Fold'u değişen görüntü    : {tasinan}",
    "",
    "Sınıf dağılımı:",
    df["sinif"].value_counts().to_string(),
    "",
    f"Dengeli alt küme (hasta başına en fazla {MAKS_KESIT} kesit): {df['dengeli'].sum()}",
    df[df["dengeli"]]["sinif"].value_counts().to_string(),
    "",
    "Fold x sınıf (düzeltilmiş):",
    pd.crosstab(df["cv_fold"], df["sinif"], margins=True).to_string(),
    "",
    "Sorunlar / uyarılar:",
]
satirlar += [f"  {no}.mat: {tur} {detay}" for no, tur, detay in sorunlar] or ["  yok"]
rapor = "\n".join(satirlar)
with open(os.path.join(cikis, "temizlik_raporu.txt"), "w", encoding="utf-8") as f:
    f.write(rapor + "\n")
print(rapor)
