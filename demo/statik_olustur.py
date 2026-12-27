"""Tüm sahne/girdi/model birleşimlerini hesaplayıp ücretsiz yayınlanabilen statik siteyi site/ klasörüne yazar."""
import csv, json, os
import app

CIKTI = os.path.join(app.KOK, "site")
os.makedirs(os.path.join(CIKTI, "img"), exist_ok=True)
veri, satirlar = {}, []
for i, sahne in enumerate(app.SAHNELER):
    veri[sahne] = {"id": i, "ozet": {}, "liste": {}, "oran": {}}
    for girdi, mod in app.MOD.items():
        for bilgi, b in app.BILGI.items():
            on, gercek, tahmin, ozet, harita, liste, oran = app.calistir(sahne, girdi, bilgi)
            tahmin.save(f"{CIKTI}/img/{i}_{mod}_{b}.jpg", quality=88)
            harita.save(f"{CIKTI}/img/{i}_{mod}_{b}_oncelik.jpg", quality=88)
            veri[sahne]["liste"][f"{mod}_{b}"] = liste
            veri[sahne]["oran"][f"{mod}_{b}"] = [app.yuzde(oran["kapsam"]), app.yuzde(oran["pay"])]
            satirlar.append([sahne, mod, b, " ".join(q[1] for q in liste)] + ["" if oran[a] is None else round(oran[a], 3) for a in ("kapsam", "pay", "en_iyi")])
            veri[sahne]["ozet"][f"{mod}_{b}"] = [h.strip() for h in ozet.split("\n")[2].strip("| ").split("|")]
    on.save(f"{CIKTI}/img/{i}_on.jpg", quality=88)
    gercek.save(f"{CIKTI}/img/{i}_gercek.jpg", quality=88)
    print("tamam:", sahne)

BASLIK = ["sahne", "girdi", "model", "ilk_kareler", "gercek_hasarli_orani", "bina_orani", "ulasilabilecek_en_yuksek"]
with open(os.path.join(app.KOK, "oncelik_ozet.csv"), "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows([BASLIK] + satirlar)
print("\nÖNCELİK HARİTASI ÖZETİ\n" + " | ".join(BASLIK))
for q in satirlar:
    print(" | ".join(map(str, q)))

HTML = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bina hasar sınıflandırması</title><style>
body{font:16px/1.55 system-ui,sans-serif;color:#1d2733;background:#fff;margin:0 auto;max-width:1280px;padding:24px 20px}
h1{font-size:26px;margin:0 0 8px}p{max-width:75ch;margin:0 0 14px}
.kontrol{display:flex;flex-wrap:wrap;gap:16px 28px;margin:20px 0}label{font-size:14px;color:#4a5866}
select{display:block;margin-top:4px;font:inherit;padding:8px 10px;border:1px solid #aab4be;border-radius:6px;background:#fff;color:inherit;max-width:100%}
.resimler{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}figure{margin:0}
figcaption{font-size:14px;margin-bottom:4px}img{width:100%;display:block;border-radius:4px}
.tablo{overflow-x:auto;margin-bottom:18px}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #d5dbe1;padding:6px 16px 6px 0;text-align:left;white-space:nowrap}th{font-size:14px;font-weight:500;color:#4a5866}
h2{font-size:20px;margin:28px 0 6px}.oncelik{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px 28px;align-items:start}.uyari{max-width:75ch;padding:12px 14px;border:1px solid #d9822b;background:#fff4e5;border-radius:6px;font-weight:600}.uyari[hidden]{display:none}footer{margin-top:22px;font-size:14px;color:#4a5866}</style></head><body>
<h1>Uydu görüntülerinden bina hasar sınıflandırması</h1>
<p>ResNet18 modeli her binayı <b>hasarlı (kırmızı)</b> ya da <b>hasarsız (yeşil)</b> olarak sınıflandırır. Gri binalar (hafif hasarlı, sınıflandırılmamış ya da çok küçük) değerlendirmeye girmez. "Bu afeti hiç görmedi" seçeneğinde o afet eğitimden tamamen çıkarılmıştır.</p>
<div class="kontrol"><label>Sahne<select id="s"></select></label>
<label>Modelin gördüğü görüntü<select id="g"><option value="son">Sadece sonra</option><option value="onson">Önce + sonra</option></select></label>
<label>Model<select id="b"><option value="tum">Bu afeti eğitimde gördü</option><option value="loeo">Bu afeti hiç görmedi</option></select></label></div>
<div class="tablo"><table><thead><tr><th>Bina<th>Gerçekte hasarlı<th>Hasarlı bulunan<th>Doğru bulunan<th>Kaçırılan<th>Yanlış alarm<th>Sahne ROC-AUC</tr></thead><tbody><tr id="o"></tr></tbody></table></div>
<div class="resimler"><figure><figcaption>Afet öncesi</figcaption><img id="i1" alt="Afet öncesi uydu görüntüsü"></figure>
<figure><figcaption>Afet sonrası: gerçek etiket</figcaption><img id="i2" alt="Gerçek hasar etiketleri"></figure>
<figure><figcaption>Afet sonrası: model tahmini</figcaption><img id="i3" alt="Model tahminleri"></figure></div>
<h2>Öncelik haritası</h2>
<p>Sahne 8×8 kareye bölünür. Kareler, modelin hasarlı bulduğu bina sayısına göre sıralanır; ilk 5 kare numaralıdır. Modelin kaçırdığı binalar listeye yansımaz, bu yüzden listede olmayan kare hasarsız demek değildir.</p>
<p id="u" class="uyari" role="status" hidden></p>
<div class="oncelik"><img id="i4" alt="Öncelik haritası"><div><div class="tablo"><table><thead><tr><th>Sıra<th>Kare<th>Hasarlı bulunan<th>Değerlendirilen bina</tr></thead><tbody id="l"></tbody></table></div><p id="n"></p></div></div>
<footer><p>Tahminler önceden hesaplanmıştır. Tek bir sahnedeki sonuç genel başarımı göstermez. Bina sınırları xBD etiketlerinden alınır, sistem binaları kendisi bulmaz. Araştırma amaçlı bir prototiptir, saha doğrulamasının yerini tutmaz.</p>
<p>Veri: xBD (Gupta vd., 2019), görüntüler Maxar Open Data Program, CC BY-NC-SA 4.0. Görüntülerin üzerine bina sınırları ve renkler eklenmiştir.</p></footer>
<script>const V=__VERI__,q=i=>document.getElementById(i);
for(const s in V)q('s').add(new Option(s,s));
function ciz(){const v=V[q('s').value],k=q('g').value+'_'+q('b').value;
q('i1').src=`img/${v.id}_on.jpg`;q('i2').src=`img/${v.id}_gercek.jpg`;q('i3').src=`img/${v.id}_${k}.jpg`;
q('o').innerHTML=v.ozet[k].map(x=>`<td>${x}</td>`).join('');
q('i4').src=`img/${v.id}_${k}_oncelik.jpg`;q('l').innerHTML=v.liste[k].map(r=>'<tr>'+r.map(x=>`<td>${x}</td>`).join('')+'</tr>').join('');
q('n').textContent=v.liste[k].length?`Bu kareler, gerçekte hasarlı binaların ${v.oran[k][0]} kadarını, değerlendirilen bütün binaların ${v.oran[k][1]} kadarını içeriyor.`:'';
const h=+v.ozet[k][2],u=h===0?__BOS__:h<__AZ__?__AZM__:'';q('u').textContent=u;q('u').hidden=!u}
['s','g','b'].forEach(i=>q(i).onchange=ciz);ciz()</script></body></html>"""
with open(f"{CIKTI}/index.html", "w", encoding="utf-8") as f:
    f.write(HTML.replace("__BOS__", json.dumps(app.UYARI_BOS, ensure_ascii=False)).replace("__AZM__", json.dumps(app.UYARI_AZ, ensure_ascii=False)).replace("__AZ__", str(app.AZ_TAHMIN)).replace("__VERI__", json.dumps(veri, ensure_ascii=False)))
print("Site hazır:", CIKTI)
