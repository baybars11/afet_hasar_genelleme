import glob, json, os
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFont
from shapely import wkt

KOK = os.path.dirname(os.path.abspath(__file__))
SAHNE_DIR, MODEL_DIR = os.path.join(KOK, "sahneler"), os.path.join(KOK, "modeller")
BOYUT, BOYUT_GIRDI, PAY, MIN_KENAR = 64, 96, 1.5, 8
ETIKET = {"no-damage": 0, "major-damage": 1, "destroyed": 1}
AZ_TAHMIN = 5       # hasarlı bulunan bina bundan azsa öncelik listesinde uyarı gösterilir
UYARI_BOS = "⚠️ Model bu sahnede hasarlı bina bulmadı. Bu, hasar olmadığı anlamına gelmez; model bu afeti tanıyamıyor olabilir. Öncelik listesini kullanmayın, sahneyi elle inceleyin."
UYARI_AZ = "⚠️ Liste yalnızca birkaç binaya dayanıyor (hasarlı bulunan bina sayısı 5’ten az). Sıralama güvenilir değildir."
IZGARA, ILK = 8, 5   # öncelik haritası: 8x8 kare, ilk 5 kare listelenir
YESIL, KIRMIZI, GRI = (40, 200, 90), (235, 50, 50), (170, 170, 170)
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OLAY_AD = {
    "palu-tsunami": "Palu tsunamisi (2018)",
    "hurricane-florence": "Florence Kasırgası (2018), su/çamur",
    "hurricane-harvey": "Harvey Kasırgası (2017), sel",
    "santa-rosa-wildfire": "Santa Rosa orman yangını (2017)",
}
MOD = {"Sadece sonra": "son", "Önce + sonra": "onson"}
BILGI = {"Bu afeti eğitimde gördü": "tum", "Bu afeti hiç görmedi": "loeo"}

with open(os.path.join(MODEL_DIR, "esikler.json"), encoding="utf-8") as f:
    ESIK = json.load(f)

SAHNELER = {}
for yol in sorted(glob.glob(os.path.join(SAHNE_DIR, "*_post_disaster.json"))):
    ad = os.path.basename(yol).replace("_post_disaster.json", "")
    olay = ad.split("_")[0]
    if olay in OLAY_AD:
        n = sum(v[0] == olay for v in SAHNELER.values()) + 1
        SAHNELER[f"{OLAY_AD[olay]} – sahne {n}"] = (olay, ad)

_modeller = {}


def model_getir(mod, bilgi, olay):
    ad = f"tum_{mod}" if bilgi == "tum" else f"loeo_{olay}_{mod}"
    if ad not in _modeller:
        m = torchvision.models.resnet18(weights=None)
        if mod == "onson":
            m.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        m.fc = nn.Linear(512, 2)
        sd = torch.load(os.path.join(MODEL_DIR, ad + ".pt"), map_location="cpu", weights_only=True)
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        _modeller[ad] = m.eval()
    return _modeller[ad], ESIK[ad]


def kirp(img, x0, y0, x1, y1):
    w, h = img.size
    yari = max(max(x1 - x0, y1 - y0) * PAY / 2, 12)
    sol = max(0.0, min((x0 + x1) / 2 - yari, w - 2 * yari))
    ust = max(0.0, min((y0 + y1) / 2 - yari, h - 2 * yari))
    kutu = (int(sol), int(ust), int(sol + 2 * yari), int(ust + 2 * yari))
    return np.asarray(img.crop(kutu).resize((BOYUT, BOYUT), Image.BILINEAR))


def tensor(liste):
    x = torch.from_numpy(np.stack(liste)).permute(0, 3, 1, 2).float() / 255
    return (x - ORT) / STD


@torch.inference_mode()
def skorla(m, mod, on, son):
    cikti = []
    for s in range(0, len(son), 64):
        x = tensor(son[s:s + 64])
        if mod == "onson":
            x = torch.cat([tensor(on[s:s + 64]), x], 1)
        x = F.interpolate(x, size=BOYUT_GIRDI, mode="bilinear", align_corners=False)
        cikti.append(torch.softmax(m(x), 1)[:, 1])
    return torch.cat(cikti).numpy()


def auc(y, s):
    p, n = s[y == 1], s[y == 0]
    if len(p) == 0 or len(n) == 0:
        return None
    return float(((p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean()))


def ciz(img, poligonlar, renkler):
    ustu = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ustu)
    for p, r in zip(poligonlar, renkler):
        nokta = list(p.exterior.coords)
        d.polygon(nokta, fill=r + (90,))
        d.line(nokta, fill=r + (255,), width=3)
    return Image.alpha_composite(img.convert("RGBA"), ustu).convert("RGB")


def oncelik(img, pol, y, s, t):
    """Kareleri, içinde hasarlı BULUNAN bina sayısına göre sıralar (eşitlikte skor toplamı). Gerçek etiket yalnızca
    en sondaki kontrol oranlarında kullanılır, sıralamaya girmez."""
    w, h = img.size
    kare = np.array([[min(int((p.bounds[1] + p.bounds[3]) / 2 / h * IZGARA), IZGARA - 1),
                      min(int((p.bounds[0] + p.bounds[2]) / 2 / w * IZGARA), IZGARA - 1)] for p in pol])
    no = kare[:, 0] * IZGARA + kare[:, 1]
    say = lambda agirlik=None: np.bincount(no, weights=agirlik, minlength=IZGARA ** 2)
    bina, hasarli, skor, gercek = say(), say(t), say(s), say(y)
    sira = [k for k in np.lexsort((-skor, -hasarli)) if hasarli[k] > 0][:ILK]
    ad = lambda k: f"{chr(65 + k % IZGARA)}{k // IZGARA + 1}"
    liste = [(i + 1, ad(k), int(hasarli[k]), int(bina[k])) for i, k in enumerate(sira)]
    # çizim
    ustu = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ustu)
    kw, kh, enb = w / IZGARA, h / IZGARA, max(hasarli.max(), 1)
    yazi, kucuk = ImageFont.load_default(size=int(kh * .34)), ImageFont.load_default(size=int(kh * .17))
    for k in range(IZGARA ** 2):
        x, u = (k % IZGARA) * kw, (k // IZGARA) * kh
        dolgu = (235, 80, 20, int(40 + 150 * hasarli[k] / enb)) if hasarli[k] else (0, 0, 0, 0)
        d.rectangle((x, u, x + kw, u + kh), fill=dolgu, outline=(255, 255, 255, 90))
        d.text((x + 6, u + 4), ad(k), font=kucuk, fill=(255, 255, 255, 230), stroke_width=2, stroke_fill=(0, 0, 0, 200))
    for i, k in enumerate(sira):
        x, u = (k % IZGARA) * kw, (k // IZGARA) * kh
        d.rectangle((x + 2, u + 2, x + kw - 2, u + kh - 2), outline=(255, 255, 255, 255), width=5)
        d.text((x + kw / 2, u + kh / 2), str(i + 1), font=yazi, anchor="mm", fill=(255, 255, 255, 255),
               stroke_width=4, stroke_fill=(0, 0, 0, 230))
    harita = Image.alpha_composite(img.convert("RGBA"), ustu).convert("RGB")
    kapsam = float(gercek[sira].sum() / y.sum()) if y.sum() else None      # gerçekte hasarlıların ne kadarı bu karelerde
    pay = float(bina[sira].sum() / len(y))                                 # bütün binaların ne kadarı bu karelerde
    en_iyi = float(np.sort(gercek)[::-1][:ILK].sum() / y.sum()) if y.sum() else None   # ulaşılabilecek en yüksek oran
    return harita, liste, dict(kapsam=kapsam, pay=pay, en_iyi=en_iyi, bulunan=int(t.sum()))


def yuzde(v):
    return "–" if v is None else f"%{100 * v:.0f}"


def oncelik_metni(liste, o, bulunan):
    if not liste:
        return f"### {UYARI_BOS}"
    tablo = "| Sıra | Kare | Hasarlı bulunan | Değerlendirilen bina |\n|---|---|---|---|\n"
    tablo += "\n".join(f"| {a} | {b} | {c} | {e} |" for a, b, c, e in liste)
    uyari = f"### {UYARI_AZ}\n\n" if bulunan < AZ_TAHMIN else ""
    return (uyari + tablo + f"\n\nBu kareler, gerçekte hasarlı binaların {yuzde(o['kapsam'])} kadarını, "
            f"değerlendirilen bütün binaların {yuzde(o['pay'])} kadarını içeriyor.")


def calistir(sahne, girdi, bilgi):
    olay, ad = SAHNELER[sahne]
    mod = MOD[girdi]
    on = Image.open(os.path.join(SAHNE_DIR, ad + "_pre_disaster.png")).convert("RGB")
    son = Image.open(os.path.join(SAHNE_DIR, ad + "_post_disaster.png")).convert("RGB")
    with open(os.path.join(SAHNE_DIR, ad + "_post_disaster.json"), encoding="utf-8") as f:
        binalar = json.load(f)["features"]["xy"]
    pol, y, diger = [], [], []
    for b in binalar:
        p = wkt.loads(b["wkt"])
        x0, y0, x1, y1 = p.bounds
        alt = b["properties"].get("subtype")
        if alt in ETIKET and max(x1 - x0, y1 - y0) >= MIN_KENAR:
            pol.append(p); y.append(ETIKET[alt])
        else:
            diger.append(p)
    y = np.array(y)
    m, esik = model_getir(mod, BILGI[bilgi], olay)
    s = skorla(m, mod, [kirp(on, *p.bounds) for p in pol], [kirp(son, *p.bounds) for p in pol])
    t = (s >= esik).astype(int)
    renk = lambda v: [KIRMIZI if i else YESIL for i in v] + [GRI] * len(diger)
    dogru, kacan, yanlis = int(((t == 1) & (y == 1)).sum()), int(((t == 0) & (y == 1)).sum()), int(((t == 1) & (y == 0)).sum())
    a = auc(y, s)
    ozet = (f"| Bina | Gerçekte hasarlı | Hasarlı bulunan | Doğru bulunan | Kaçırılan | Yanlış alarm | Sahne ROC-AUC |\n"
            f"|---|---|---|---|---|---|---|\n"
            f"| {len(y)} | {int(y.sum())} | {int(t.sum())} | {dogru} | {kacan} | {yanlis} | "
            f"{'–' if a is None else f'{a:.3f}'.replace('.', ',')} |")
    harita, liste, oran = oncelik(son, pol, y, s, t)
    return on, ciz(son, pol + diger, renk(y)), ciz(son, pol + diger, renk(t)), ozet, harita, liste, oran


def arayuz(sahne, girdi, bilgi):
    on, gercek, tahmin, ozet, harita, liste, oran = calistir(sahne, girdi, bilgi)
    return on, gercek, tahmin, ozet, harita, oncelik_metni(liste, oran, oran["bulunan"])


ACIKLAMA = """# Uydu görüntülerinden bina hasar sınıflandırması
Bir afet sahnesi seç. ResNet18 modeli her binayı **hasarlı (kırmızı)** ya da **hasarsız (yeşil)** olarak sınıflandırır.
Gri binalar (hafif hasarlı, sınıflandırılmamış ya da çok küçük) değerlendirmeye girmez.
"Bu afeti hiç görmedi" seçeneği, o afetin eğitimden tamamen çıkarıldığı modeli çalıştırır."""
KAYNAK = """Tek bir sahnedeki sonuç genel başarımı göstermez. Bina sınırları xBD etiketlerinden alınır, sistem binaları kendisi bulmaz.
Araştırma amaçlı bir prototiptir, saha doğrulamasının yerini tutmaz.

Veri: xBD (Gupta vd., 2019), görüntüler Maxar Open Data Program, CC BY-NC-SA 4.0."""

with gr.Blocks(title="Bina hasar sınıflandırması") as demo:
    gr.Markdown(ACIKLAMA)
    with gr.Row():
        sahne = gr.Dropdown(list(SAHNELER), value=next(iter(SAHNELER)), label="Sahne")
        girdi = gr.Radio(list(MOD), value="Sadece sonra", label="Modelin gördüğü görüntü")
        bilgi = gr.Radio(list(BILGI), value="Bu afeti eğitimde gördü", label="Model")
    ozet = gr.Markdown()
    with gr.Row():
        g1 = gr.Image(label="Afet öncesi")
        g2 = gr.Image(label="Afet sonrası: gerçek etiket")
        g3 = gr.Image(label="Afet sonrası: model tahmini")
    gr.Markdown("## Öncelik haritası\nSahne 8×8 kareye bölünür. Kareler, modelin hasarlı bulduğu bina sayısına göre sıralanır; ilk 5 kare numaralıdır. "
                "Modelin kaçırdığı binalar listeye yansımaz, bu yüzden listede olmayan kare hasarsız demek değildir.")
    with gr.Row():
        g4 = gr.Image(label="Öncelik haritası (model tahminine göre)")
        liste = gr.Markdown()
    gr.Markdown(KAYNAK)
    for bilesen in (sahne, girdi, bilgi):
        bilesen.change(arayuz, [sahne, girdi, bilgi], [g1, g2, g3, ozet, g4, liste])
    demo.load(arayuz, [sahne, girdi, bilgi], [g1, g2, g3, ozet, g4, liste])

if __name__ == "__main__":
    demo.launch()
