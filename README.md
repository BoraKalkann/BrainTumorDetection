# MRI Görüntülerinde Beyin Tümörü Tipi Sınıflandırması

Medikal Görüntü İşleme dersi projesi. T1 kontrastlı MRI kesitlerinde glioma, meningioma ve hipofiz
tümörünü ayırıyoruz. Veriyi hastalara göre 5 kata bölüyoruz, U-Net ile tümörü buluyoruz, el yapımı
(histogram + GLCM) ve derin (ResNet-50) öznitelikleri çıkarıp seçiyoruz ve 10 sınıflandırıcıyla
karşılaştırıyoruz.

## Klasörler

| Klasör / dosya | İçerik |
| --- | --- |
| `veri_temizleme.py` | Ham veriyi okur, kimlikleri birleştirir, hastalara göre 5 kata böler → `temiz_veri/meta.csv` |
| `notebooks/` | Colab'da çalışan U-Net ve CNN (ResNet-50, EfficientNet-B0) eğitimi |
| `src/` | Ön işleme, el yapımı öznitelikler, öznitelik seçimi, sınıflandırma, değerlendirme, sızıntı deneyi |
| `results/` | Deney sonuçları (CSV), karmaşıklık matrisleri ve ROC eğrileri |
| `unet/`, `cnn/` | U-Net maskeleri ve sonuç tabloları, CNN sonuç tabloları |
| `inceleme/` | Sunum ve inceleme için görseller |
| `rapor/` | Makale: `makale_ieee.docx` (IEEE biçimi), onu üreten `makale_ieee.py`, şekiller |

## Repoda olmayanlar

Boyutları büyük olduğu için şunlar yüklenmedi:

- Ham veri: Cheng ve arkadaşlarının veri kümesi, https://doi.org/10.6084/m9.figshare.1512427
  (dört `brainTumorDataPublic_*.zip` ve `cvind.mat` proje klasörüne konur).
- Temiz görüntüler ve maskeler (`temiz_veri/goruntuler`, `temiz_veri/maskeler`):
  `python veri_temizleme.py` ile yeniden üretilir.
- CNN model ağırlıkları (`cnn/*.pt`) ve öznitelik dosyaları (`cnn/*.npz`, `features/`):
  notebook'lar ve `src/handcrafted.py` ile yeniden üretilir.

## Makaleyi yeniden üretmek

```
cd rapor
python makale_ieee.py
```
