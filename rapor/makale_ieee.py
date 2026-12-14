"""IEEE konferans biçiminde (A4, iki sütun) Word makalesini üretir.

Çalıştırma:  python makale_ieee.py   ->  makale_ieee.docx
Makale bölüm bölüm yazıldıkça içerik bu dosyanın altındaki ICERIK kısmına eklenir.
"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt

CIKTI = Path(__file__).with_name("makale_ieee.docx")

# IEEE A4 şablon ölçüleri
SOL_SAG = Mm(14.32)
UST = Mm(19)
ALT = Mm(43)
SUTUN_ARASI = Mm(4.22)
SUTUN_GENISLIGI = (Mm(210) - 2 * SOL_SAG - SUTUN_ARASI) / 2

M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


# ---------------------------------------------------------------- biçim
def yazi_tipi_ayarla(run_or_style_element, ad="Times New Roman"):
    rpr = run_or_style_element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = parse_xml(f"<w:rFonts {nsdecls('w')}/>")
        rpr.append(rfonts)
    for nitelik in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(nitelik), ad)


def belge_olustur():
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    yazi_tipi_ayarla(normal.element)
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0

    # Türkçe dil etiketi: küçük büyük harf (small caps) dönüşümünde i/İ doğru çıksın
    rpr = normal.element.get_or_add_rPr()
    rpr.append(parse_xml(f'<w:lang {nsdecls("w")} w:val="tr-TR" w:eastAsia="tr-TR" w:bidi="ar-SA"/>'))

    # Word 2013+ biçimi (uyumluluk modunda açılmasın)
    ayarlar = doc.settings.element
    compat = ayarlar.find(qn("w:compat"))
    if compat is None:
        compat = parse_xml(f"<w:compat {nsdecls('w')}/>")
        ayarlar.append(compat)
    for eski in compat.findall(qn("w:compatSetting")):
        if eski.get(qn("w:name")) == "compatibilityMode":
            compat.remove(eski)
    compat.append(parse_xml(
        f'<w:compatSetting {nsdecls("w")} w:name="compatibilityMode" '
        f'w:uri="http://schemas.microsoft.com/office/word" w:val="15"/>'))

    bolum = doc.sections[0]
    bolum.page_width, bolum.page_height = Mm(210), Mm(297)
    bolum.left_margin = bolum.right_margin = SOL_SAG
    bolum.top_margin, bolum.bottom_margin = UST, ALT
    return doc


def iki_sutuna_gec(doc):
    yeni = doc.add_section(WD_SECTION.CONTINUOUS)
    yeni.left_margin = yeni.right_margin = SOL_SAG
    yeni.top_margin, yeni.bottom_margin = UST, ALT
    sectpr = yeni._sectPr
    for eski in sectpr.findall(qn("w:cols")):
        sectpr.remove(eski)
    sectpr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="2" w:space="{int(SUTUN_ARASI.twips)}"/>'))


def parca_ekle(p, parcalar, boyut=None):
    """parcalar: düz metin ya da (metin, {"b":..,"i":..,"alt":..,"ust":..,"kod":..}) çiftleri."""
    for parca in parcalar:
        metin, bicim = (parca, {}) if isinstance(parca, str) else parca
        if bicim.get("m"):  # satır içi matematik: metin OMML gövdesidir
            p._p.append(parse_xml(f"<m:oMath {M_NS}>{metin}</m:oMath>"))
            continue
        run = p.add_run(metin)
        run.bold = bicim.get("b")
        run.italic = bicim.get("i")
        run.font.subscript = bicim.get("alt")
        run.font.superscript = bicim.get("ust")
        if bicim.get("kod"):
            run.font.name = "Courier New"
            yazi_tipi_ayarla(run._element, "Courier New")
            run.font.size = Pt(9)
        elif boyut:
            run.font.size = boyut
    return p


def baslik(doc, metin):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    p.add_run(metin).font.size = Pt(24)


def yazar(doc, satirlar):
    for i, satir in enumerate(satirlar):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(satir)
        run.font.size = Pt(11 if i == 0 else 10)
        run.italic = i > 0
    p.paragraph_format.space_after = Pt(18)


def bolum_basligi(doc, numara, metin):
    """IEEE 1. düzey: 'III. YÖNTEM' ortalı, küçük büyük harf."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(f"{numara}. {metin}")
    run.font.small_caps = True


def alt_baslik(doc, harf, metin):
    """IEEE 2. düzey: 'A. Başlık' sola yaslı, italik."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run(f"{harf}. {metin}").italic = True


def paragraf(doc, parcalar, ic_baslik=None):
    """Girintili, iki yana yaslı gövde paragrafı. ic_baslik: IEEE 3. düzey ('1) Başlık:')."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Mm(3.6)
    if ic_baslik:
        p.add_run(ic_baslik + ": ").italic = True
    return parca_ekle(p, parcalar)


# ---------------------------------------------------------------- denklem (OMML)
def m_r(metin, duz=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if duz else ""
    return f"<m:r>{sty}<m:t xml:space=\"preserve\">{metin}</m:t></m:r>"


def m_alt(taban, alt):
    return f"<m:sSub><m:e>{taban}</m:e><m:sub>{alt}</m:sub></m:sSub>"


def m_ust(taban, ust):
    return f"<m:sSup><m:e>{taban}</m:e><m:sup>{ust}</m:sup></m:sSup>"


def m_parantez(ic, ac="(", kapa=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{ac}"/><m:endChr m:val="{kapa}"/></m:dPr><m:e>{ic}</m:e></m:d>'


def m_toplam(alt, ic):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
            f"<m:sub>{alt}</m:sub><m:sup/><m:e>{ic}</m:e></m:nary>")


def m_log(ic):
    """log fonksiyonu (Word adla argüman arasına boşluk koyar)."""
    return f"<m:func><m:fName>{m_r('log', duz=True)}</m:fName><m:e>{ic}</m:e></m:func>"


def m_kesir(pay, payda):
    return f"<m:f><m:num>{pay}</m:num><m:den>{payda}</m:den></m:f>"


DENKLEM_SAYACI = [0]


def denklem(doc, omml_govde):
    """Ortalı (display) denklem, sağda (n) numarası: kenarlıksız 2 hücreli tablo.
    Word 2013 '#(1)' numaralamasını desteklemediği için tablo kullanılıyor."""
    DENKLEM_SAYACI[0] += 1
    numara_genisligi = Mm(8)
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    sol, sag = t.cell(0, 0), t.cell(0, 1)
    sol.width = SUTUN_GENISLIGI - numara_genisligi
    sag.width = numara_genisligi
    for hucre in (sol, sag):
        hucre.vertical_alignment = 1  # orta
    p = sol.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p._p.append(parse_xml(
        f'<m:oMathPara {M_NS}><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f"<m:oMath>{omml_govde}</m:oMath></m:oMathPara>"))
    p2 = sag.paragraphs[0]
    p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p2.add_run(f"({DENKLEM_SAYACI[0]})")



# ---------------------------------------------------------------- şekil
SEKIL_SAYACI = [0]
SEKILLER = Path(__file__).with_name("sekiller")


def sekil(doc, dosya, genislik_mm, alt_yazi):
    """Sütun genişliğinde şekil, altında IEEE tarzı 'Şekil n.' alt yazısı (8 pt)."""
    SEKIL_SAYACI[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(SEKILLER / dosya), width=Mm(genislik_mm))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(f"Şekil {SEKIL_SAYACI[0]}. ")
    run.font.size = Pt(8)
    run = p.add_run(alt_yazi)
    run.font.size = Pt(8)


# ---------------------------------------------------------------- tablo
TABLO_SAYACI = [0]
ROMA = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def kenar(hucre, ust=None, alt=None):
    tcpr = hucre._tc.get_or_add_tcPr()
    parcalar = []
    if ust:
        parcalar.append(f'<w:top w:val="single" w:sz="{ust}" w:space="0" w:color="000000"/>')
    if alt:
        parcalar.append(f'<w:bottom w:val="single" w:sz="{alt}" w:space="0" w:color="000000"/>')
    if parcalar:
        tcpr.append(parse_xml(f"<w:tcBorders {nsdecls('w')}>{''.join(parcalar)}</w:tcBorders>"))


def tablo(doc, ad, satirlar, sutun_mm, toplam_satiri=False):
    """IEEE tablo: üstte 'TABLO I' + ad (küçük büyük harf), yalnız yatay çizgiler, 8 pt."""
    TABLO_SAYACI[0] += 1
    for metin in (f"Tablo {ROMA[TABLO_SAYACI[0] - 1]}", ad):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        if metin != ad:
            p.paragraph_format.space_before = Pt(8)
        else:
            p.paragraph_format.space_after = Pt(3)
        run = p.add_run(metin)
        run.font.small_caps = True
        run.font.size = Pt(8)

    t = doc.add_table(rows=len(satirlar), cols=len(satirlar[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    son = len(satirlar) - 1
    for i, satir in enumerate(satirlar):
        for j, deger in enumerate(satir):
            hucre = t.cell(i, j)
            hucre.width = Mm(sutun_mm[j])
            p = hucre.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(deger)
            run.font.size = Pt(8)
            if i == 0:
                kenar(hucre, ust=8, alt=4)
            elif i == son:
                kenar(hucre, ust=4 if toplam_satiri else None, alt=8)
    bosluk = doc.add_paragraph()
    bosluk.paragraph_format.line_spacing = Pt(6)


# ================================================================= İÇERİK
def icerik(doc):
    baslik(doc, "MRI Görüntülerinde Beyin Tümörü Tipi Sınıflandırması: El Yapımı ve "
                "Derin Özniteliklerin Hasta Düzeyinde Karşılaştırılması")
    yazar(doc, ["Bora Kalkan"])
    iki_sutuna_gec(doc)

    # ---------------- III. YÖNTEM
    m = lambda govde: (govde, {"m": True})  # satır içi matematik

    bolum_basligi(doc, "III", "Yöntem")
    paragraf(doc, [
        "Projede izlediğimiz adımlar sırasıyla şunlardır: veri kümesini hazırlayıp hastalara göre "
        "bölme, ön işleme, U-Net ile tümör bölgesini bulma, öznitelik çıkarma, öznitelik seçimi ve "
        "sınıflandırma. Test verisinin hiçbir adımda eğitime karışmaması için ölçekleme, öznitelik "
        "seçimi, hiperparametre seçimi ve model eğitimi gibi işlemleri her katta sadece eğitim "
        "verisiyle yaptık. Test verisini yalnızca en sonda başarıyı ölçmek için kullandık."])

    # A. Veri kümesi
    alt_baslik(doc, "A", "Veri Kümesinin Oluşturulması")
    paragraf(doc, [
        "Çalışmada Cheng ve arkadaşlarının paylaştığı açık veri kümesini kullandık [4]. Bu veri "
        "kümesinde 2005–2010 yılları arasında Çin'deki iki hastaneden toplanan 3064 kontrastlı T1 "
        "MRI kesiti bulunuyor. Her kesit için radyoloğun çizdiği tümör maskesi ve hastanın kimlik "
        "numarası da verilmiş. Sınıflara göre kesit ve hasta sayıları Tablo I'de görülmektedir."])
    tablo(doc, "Veri Kümesi ve Dengeli Alt Küme", [
        ["Sınıf", "Kesit", "Hasta", "Dengeli alt küme"],
        ["Glioma", "1426", "65", "551"],
        ["Meningioma", "708", "82", "543"],
        ["Hipofiz (pituitary)", "930", "62", "595"],
        ["Toplam", "3064", "209", "1689"],
    ], sutun_mm=[30, 14, 14, 26], toplam_satiri=True)
    paragraf(doc, [
        "Görüntülerin çoğu 512×512 boyutundaydı, sadece 15 tanesi 256×256 idi. Bütün görüntülerin "
        "aynı boyutta olması için bu 15 görüntüyü 512×512'ye büyüttük. Maskeler yalnızca 0 ve 1 "
        "değerlerinden oluştuğu için onları büyütürken ara değer üretmeyen en yakın komşu yöntemini "
        "kullandık. Aynı görüntünün veri kümesinde iki kez bulunup bulunmadığını da kontrol ettik; "
        "kopya görüntü çıkmadı."])

    paragraf(doc, [
        "Veri kümesini incelerken bazı hasta kimliklerinin sonunda bir harf olduğunu fark ettik "
        "(örneğin ", ("MR040240", {"kod": True}), ", ", ("MR040240B", {"kod": True}), " ve ",
        ("MR040240C", {"kod": True}),
        "). Bunların aynı hastanın farklı zamanlarda çekilmiş görüntüleri olabileceğini düşündük; "
        "bu durum başka bir çalışmada da belirtilmiş [9]. Bu yüzden kimliklerin sonundaki harfi "
        "silip bu kayıtları tek hasta olarak saydık. Birden fazla kimliği olan 18 hasta çıktı ve "
        "hepsi glioma sınıfındaydı. Bu işlemden sonra hasta sayısı 233'ten 209'a düştü. Veri "
        "kümesiyle birlikte gelen hazır bölmede bu 18 hastanın 16'sının görüntüleri farklı katlara "
        "dağılmıştı. Bu kimlikler gerçekten aynı kişiye aitse hazır bölmede sızıntı var demektir; "
        "değilse bizim birleştirmemiz bölmeyi sadece biraz daha sıkı yapar ve sonuçlara zarar "
        "vermez."], ic_baslik="1) Aynı hastaya ait kimlikler")

    paragraf(doc, [
        "Aynı hastanın kesitleri birbirine çok benzer. Bir hastanın bazı kesitleri eğitimde, bazıları "
        "testte olursa model hastayı ezberleyip yüksek ama yanıltıcı bir başarı gösterebilir. Bunu "
        "önlemek için veriyi kesitlere göre değil hastalara göre 5 kata böldük. Bölerken her hastanın "
        "bütün kesitlerinin aynı katta kalmasına ve her katta sınıf oranlarının yaklaşık aynı "
        "olmasına dikkat ettik. Bunun için önce her sınıf için bir katta olması gereken kesit "
        "sayısını hesapladık:"], ic_baslik="2) Hastalara göre bölme")
    h_c = m_alt(m_r("h"), m_r("c"))
    N_c = m_alt(m_r("N"), m_r("c"))
    denklem(doc, h_c + m_r("=") + m_kesir(N_c, m_r("5")))
    p = paragraf(doc, [
        "Burada ", m(N_c), ", ", m(m_r("c")), " sınıfındaki toplam kesit sayısıdır. Sonuçta her "
        "katta 610–615 kesit ve 40–44 hasta oldu; katlar arasında sınıf sayıları en fazla 2 kesit "
        "farklıydı."])
    p.paragraph_format.first_line_indent = Mm(0)

    paragraf(doc, [
        "Tablo I'e bakınca glioma sınıfında 1426, meningioma sınıfında ise 708 kesit olduğu "
        "görülüyor. Hasta sayıları ise birbirine yakın. Bunun sebebi glioma hastalarından daha çok "
        "kesit alınmış olması; bir hastadan 97 kesit bile var. Modellerin glioma sınıfına kaymaması "
        "için her hastadan en fazla 10 kesit aldık. Kesitleri serinin başından sonuna kadar eşit "
        "aralıklarla seçtik. Bu şekilde 1689 kesitlik dengeli bir eğitim kümesi elde ettik. "
        "Sınıflandırma modellerini bu kümeyle eğittik, ama testi her zaman o kattaki bütün "
        "kesitlerle yaptık."],
        ic_baslik="3) Dengeli eğitim kümesi")

    # B. Ön işleme
    alt_baslik(doc, "B", "Ön İşleme")
    paragraf(doc, [
        "MRI görüntülerinde piksel değerlerinin sabit bir birimi yoktur; aynı doku bir çekimde "
        "parlak, başka bir çekimde daha koyu görünebilir. Bu yüzden önce her kesitin parlaklığını "
        "aynı aralığa getirdik. Her kesitte sıfırdan büyük piksellerin %0,5 ve %99,5'lik "
        "değerlerini (", m(m_alt(m_r("p"), m_r("l"))), " ve ", m(m_alt(m_r("p"), m_r("u"))),
        ") bulduk, bu aralığın dışında kalan değerleri kırptık ve sonucu 0–255 aralığına taşıdık:"])
    I_xy = m_r("I") + m_parantez(m_r("x,y"))
    p_l = m_alt(m_r("p"), m_r("l"))
    p_u = m_alt(m_r("p"), m_r("u"))
    kirpilmis = (m_r("min", duz=True)
                 + m_parantez(m_r("max", duz=True) + m_parantez(I_xy + m_r(",") + p_l) + m_r(",") + p_u))
    denklem(doc, m_r("I′") + m_parantez(m_r("x,y")) + m_r("=255·")
            + m_kesir(kirpilmis + m_r("−") + p_l, p_u + m_r("−") + p_l))
    p = paragraf(doc, [
        "Sadece sıfırdan büyük pikselleri kullanmamızın sebebi, görüntünün büyük kısmını kaplayan "
        "siyah arka planın hesabı bozmamasıdır. En uçtaki %0,5'lik değerleri atmak da birkaç çok "
        "parlak pikselin bütün görüntüyü karartmasını önler."])
    p.paragraph_format.first_line_indent = Mm(0)
    paragraf(doc, [
        "Normalizasyondan sonra iki filtre daha denedik. 3×3 medyan filtre her pikseli "
        "komşularının ortanca değeriyle değiştirir; gürültüyü azaltırken kenarları fazla "
        "bulanıklaştırmaz. CLAHE [18] ise görüntüyü 8×8 karoya bölüp her karoda kontrastı ayrı ayrı "
        "artırır. Kontrastın aşırı artıp gürültüyü de büyütmemesi için kırpma sınırını 2,0 aldık. "
        "Şekil 1'de her sınıftan bir örnek üzerinde bu adımlar görülüyor."])
    sekil(doc, "on_isleme.png", 80,
          "Her sınıftan bir örnek kesit üzerinde ön işleme adımları: normalizasyon, "
          "3×3 medyan filtre ve CLAHE.")
    paragraf(doc, [
        "Ana deneylerde yalnızca normalizasyon yapılmış görüntüleri kullandık. Medyan filtre ve "
        "CLAHE'nin sonuca katkısını ise el yapımı özniteliklerle yaptığımız ayrı bir deneyle "
        "ölçtük (Bölüm IV)."])

    # C. U-Net
    alt_baslik(doc, "C", "Segmentasyon: U-Net")
    paragraf(doc, [
        "El yapımı öznitelikleri tümör bölgesinden çıkardığımız için önce tümörün yerini bilmemiz "
        "gerekiyor. Veri kümesinde radyoloğun çizdiği maskeler var, ama gerçek kullanımda yeni bir "
        "hastanın maskesi hazır olmaz. Bu yüzden tümörü otomatik bulmak için bir U-Net [19] eğittik. "
        "U-Net, görüntüyü önce küçültüp özetleyen bir kodlayıcı ile onu tekrar büyütüp her piksel "
        "için tümör olup olmadığını tahmin eden bir çözücüden oluşur. Kodlayıcı olarak ImageNet [20] "
        "üzerinde önceden eğitilmiş ResNet-34 [21] kullandık; böylece ağ, kenar ve doku gibi temel "
        "özellikleri sıfırdan öğrenmek zorunda kalmadı."])
    paragraf(doc, [
        "Kayıp fonksiyonu olarak Dice kaybı ile ikili çapraz entropinin (BCE) toplamını kullandık:"])
    L = lambda alt: m_alt(m_r("ℒ"), m_r(alt, duz=True))
    p_i, g_i = m_alt(m_r("p"), m_r("i")), m_alt(m_r("g"), m_r("i"))
    top_i = lambda ic: m_toplam(m_r("i"), ic)
    denklem(doc, m_r("ℒ=") + L("Dice") + m_r("+") + L("BCE"))
    denklem(doc, L("Dice") + m_r("=1−")
            + m_kesir(m_r("2") + top_i(p_i + g_i), top_i(p_i) + m_r("+") + top_i(g_i)))
    denklem(doc, L("BCE") + m_r("=−") + m_kesir(m_r("1"), m_r("N"))
            + top_i(m_parantez(g_i + m_log(p_i) + m_r("+")
                               + m_parantez(m_r("1−") + g_i) + m_log(m_parantez(m_r("1−") + p_i)),
                               "[", "]")))
    p = paragraf(doc, [
        "Burada ", m(p_i), " modelin ", m(m_r("i")), ". piksel için verdiği tümör olasılığı, ",
        m(g_i), " ise gerçek maskedeki değerdir (tümörse 1, değilse 0). Tümör görüntünün çok küçük "
        "bir kısmını kapladığı için sadece BCE kullanılırsa model her yere \u201ctümör yok\u201d "
        "deyip yine de düşük bir kayıp alabilir. Dice kaybı doğrudan tahmin ile gerçek maskenin "
        "örtüşmesine baktığı için bu sorunu azaltır [22]."])
    p.paragraph_format.first_line_indent = Mm(0)
    paragraf(doc, [
        "Görüntüleri 256×256'ya küçülterek her kat için ayrı bir U-Net eğittik. Sınıflandırmadan "
        "farklı olarak burada amaç tümörün yerini bulmak olduğu için o katın eğitim kısmındaki bütün "
        "kesitleri kullandık. Eğitim hastalarının %10'unu doğrulama için ayırdık ve doğrulamada en "
        "yüksek Dice değerine ulaşılan epoğu seçtik (AdamW, 30 epok, öğrenme oranı 3·10",
        ("−4", {"ust": True}), ", yığın boyutu 16)."])
    paragraf(doc, [
        "Eğitim sırasında her görüntüye rastgele yatay çevirme, ±15° döndürme ve küçük "
        "parlaklık/kontrast değişiklikleri uyguladık (veri artırma). Bu değişiklikler hastanın "
        "cihazda hafif eğik yatması ya da çekimler arasındaki parlaklık farkı gibi gerçekte "
        "karşılaşılabilecek durumları taklit eder. Test görüntülerine hiçbir değişiklik yapmadık."])
    paragraf(doc, [
        "Tahmin edilen maskeyi tekrar 512×512'ye büyüttük. Her kesitte tek bir tümör olduğu için "
        "maskede birden fazla parça çıktığında sadece en büyük parçayı tuttuk. Her kat için ayrı "
        "model eğittiğimizden her kesitin maskesi, o kesiti eğitimde hiç görmemiş bir modelle "
        "çizildi. U-Net'in başarısını Dice katsayısıyla [23] ölçtük:"])
    A, B = m_r("A"), m_r("B")
    mutlak = lambda ic: m_parantez(ic, "|", "|")
    denklem(doc, m_r("Dice", duz=True) + m_parantez(m_r("A,B")) + m_r("=")
            + m_kesir(m_r("2") + mutlak(m_r("A∩B")), mutlak(A) + m_r("+") + mutlak(B)))
    p = paragraf(doc, [
        "Burada ", m(A), " tahmin edilen maske, ", m(B), " radyoloğun çizdiği maskedir. Dice 1 "
        "olduğunda iki maske tamamen örtüşür, 0 olduğunda hiç örtüşmez."])
    p.paragraph_format.first_line_indent = Mm(0)

if __name__ == "__main__":
    belge = belge_olustur()
    icerik(belge)
    belge.save(CIKTI)
    print("yazıldı:", CIKTI)
