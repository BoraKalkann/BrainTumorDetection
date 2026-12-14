import cv2
import numpy as np


def gauss(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def medyan(img, k=3):
    return cv2.medianBlur(img, k)


def clahe(img, clip=2.0, karo=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(karo, karo)).apply(img)


ADIMLAR = {"gauss": gauss, "medyan": medyan, "clahe": clahe}


def on_isle(img, adimlar=()):
    for ad in adimlar:
        img = ADIMLAR[ad](img)
    return img


def genislet(maske, R=8):
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))
    return cv2.dilate(maske, disk)


def halkalar(bolge, n=2):
    d = cv2.distanceTransform((bolge > 0).astype(np.uint8), cv2.DIST_L2, 5)
    d = d / d.max()
    return np.where(bolge > 0, np.minimum((d * n).astype(int), n - 1) + 1, 0).astype(np.uint8)


def kirp(img, maske, R=8, boyut=224, en_az=64):
    ys, xs = np.nonzero(genislet(maske, R))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    yari = max(ys.max() - ys.min(), xs.max() - xs.min(), 2 * en_az) // 2 + 1
    img = np.pad(img, yari)  # kenara yakın tümörlerde kare bozulmasın
    parca = img[cy:cy + 2 * yari, cx:cx + 2 * yari]
    return cv2.resize(parca, (boyut, boyut), interpolation=cv2.INTER_AREA)
