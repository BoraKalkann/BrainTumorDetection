"""Harf ekli hasta kimliklerinin (MR040240, MR040240B...) aynı hasta olup olmadığını gözle kontrol etmek için:
her satır bir hasta_kok, her sütun o kökün bir kimliği; kimliğin ortadaki kesiti tümör konturuyla gösterilir."""
import os

import cv2
import matplotlib.pyplot as plt
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
veri = os.path.join(root, "temiz_veri")
df = pd.read_csv(os.path.join(veri, "meta.csv"))

kimlik_sayisi = df.groupby("hasta_kok")["hasta_id"].nunique()
kokler = kimlik_sayisi[kimlik_sayisi > 1].index

fig, axes = plt.subplots(len(kokler), kimlik_sayisi.max(), figsize=(10, 2.6 * len(kokler)))
for satir, kok in zip(axes, kokler):
    for ax in satir:
        ax.axis("off")
    for ax, (pid, g) in zip(satir, df[df["hasta_kok"] == kok].groupby("hasta_id")):
        r = g.iloc[len(g) // 2]
        img = cv2.cvtColor(cv2.imread(os.path.join(veri, "goruntuler", r["dosya"]), 0), cv2.COLOR_GRAY2RGB)
        maske = cv2.imread(os.path.join(veri, "maskeler", r["dosya"]), 0)
        kontur, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, kontur, -1, (255, 0, 0), 2)
        ax.imshow(img)
        ax.set_title(f"{pid} | {len(g)} kesit | fold {r['cv_fold_orijinal']}", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(veri, "pid_kontrol.png"), dpi=70)
print(f"{len(kokler)} hasta kökü -> temiz_veri/pid_kontrol.png")
