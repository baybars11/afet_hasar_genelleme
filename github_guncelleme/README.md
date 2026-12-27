# Uydu Görüntülerinden Bina Hasar Sınıflandırması ve Görülmemiş Afetlerde Genelleme

Afet öncesi ve sonrası uydu görüntülerinden binaları hasarlı/hasarsız olarak sınıflandıran ve modelin **eğitimde görmediği afetlerde** ne kadar çalıştığını ölçen Seçmeli Tasarım Dersi I projesi.

Berke Kaan Demiral, Atatürk Üniversitesi Bilgisayar Mühendisliği. Danışman: Doç. Dr. Ferhat Bozkurt.

**Demo:** https://phenomenal-treacle-3d2954.netlify.app

![Demodaki öncelik haritası](gorseller/oncelik_haritasi.png)

*Web demosundaki öncelik haritası: Palu tsunamisi, bu afeti eğitimde hiç görmemiş model. Görüntü: xBD / Maxar Open Data Program, CC BY-NC-SA 4.0; kareler ve renkler eklenmiştir.*

## Ana sonuçlar

ResNet-18, 13 test olayının ortalama ROC-AUC değeri, 3 tohum:

| Eğitim koşulu | Sadece sonra | Önce+sonra |
|---|---|---|
| Olay eğitimde var, sahneler yeni (TÜM) | 0,965 | 0,962 |
| Olay eğitimden çıkarıldı (LOEO) | 0,865 | 0,870 |
| Olayın tüm hasar grubu çıkarıldı (LOMO) | 0,800 | 0,797 |

![Olay bazında TÜM, LOEO ve LOMO sonuçları](gorseller/tum_loeo_lomo.png)

- Olay içi başarım, yeni bir afetteki başarımı olduğundan yüksek gösterir.
- Aynı hasar türünden örnek görmemek ek kayba yol açar: −0,065 [−0,070; −0,061] (sadece sonra). Veri miktarı eşitlendiğinde de kaybın büyük kısmı kalır (tek tohumlu kontrol).
- Yangın ve tornado yeni olaya iyi aktarılır, su kaynaklı hasar en zorudur.
- Etiketsiz alan uyarlaması (AdaBN) işe yaramamıştır: ROC-AUC 13 olayın hepsinde düşmüştür, ortalama −0,045 [−0,052; −0,038] (tek tohum).
- Model bina çevresinden de yararlanır: resmî test setindeki sekiz eğitim olayında bina kapatıldığında ROC-AUC 0,966'dan 0,699'a iner ama şans düzeyinin üzerinde kalır. Sonuç, kapatılan bölge üç farklı yolla doldurulduğunda da geçerlidir (0,68–0,74).
- xBD resmî test setinde (48.577 bina) ROC-AUC 0,948, F1 0,680 (sadece sonra). Hafif hasarlı binalar hariç tutulduğu ve hazır bina sınırları kullanıldığı için xView2 puanlarıyla doğrudan karşılaştırılamaz.

## Yöntem

- **Veri:** xBD train ve Tier3 paketlerinden 17 olay, 118.251 bina kırpıntısı (64×64).
- **Etiket:** hasarsız = 0, ciddi hasarlı ve yıkık = 1. Hafif hasarlı binalar çıkarıldı.
- **Bölme:** her olayda sahne bazında %70 eğitim, %15 doğrulama, %15 test.
- **Modeller:** piksel farkı, Random Forest, küçük CNN, ResNet-18, EfficientNet-B0.
- **Belirsizlik:** 3 tohum (ResNet-18 ana deneyleri) ve sahne düzeyinde bootstrap.
- **Ek analizler:** eşik kalibrasyonu, veri miktarı kontrolü, yalnızca afet öncesi görüntüyle kontrol, AdaBN, kapatma deneyi ve Grad-CAM.

## Dosyalar

| Yol | İçerik |
|---|---|
| `afet_hasar_genelleme.ipynb` | Kırpma, eğitim ve analizler (Google Colab) |
| `demo/app.py` | Canlı Gradio demosu ve öncelik haritası |
| `demo/statik_olustur.py` | Tahminleri önceden hesaplayıp statik site üretir |
| `sonuclar/` | Sonuç tabloları (CSV) |
| `gorseller/` | Bu sayfadaki görseller |

## Çalıştırma

1. [xview2.org](https://xview2.org) adresinden kayıt olup "Challenge training set", "Tier3" ve "Challenge test set" paketlerini indirin. Veri bu depoda yer almaz.
2. Defteri Colab'da T4 GPU ile açın. Ara dosyalar ve sonuçlar Google Drive'da `MyDrive/afet_hasar` klasörüne yazılır. Oturum yenilenirse önce "Oturum kurulumu" hücresini çalıştırın.
3. Defterdeki "Demo modelleri" hücresi `modeller/` ve `sahneler/` klasörlerini hazırlar. Ardından `demo/` klasöründe:

```bash
pip install -r ../requirements.txt
python app.py              # canlı demo
python statik_olustur.py   # statik site (site/ klasörü)
```

Model ağırlıkları depoda yer almaz.

## Tekrarlanabilirlik

- Veri bölmesi sabit tohumla (0) yapılır. ResNet-18 ana deneyleri 0, 1 ve 2 tohumlarıyla; veri miktarı kontrolü, yalnızca afet öncesi görüntü kontrolü, AdaBN ve Grad-CAM tohum 0 ile yürütülmüştür.
- Son oturumdaki sürümler (27.12.2026, Google Colab, T4 GPU): Python 3.13.18, PyTorch 2.14.1, torchvision 0.29.1, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, scikit-image 0.25.2. Önceki oturumların sürümleri kaydedilmemiştir.

## Sınırlılıklar

- Bina tespiti yapılmaz, xBD'nin bina sınırları kullanılır.
- Veride deprem hasarı çok azdır; sonuçlar modelin bir depremde nasıl çalışacağını göstermez.
- Öncelik haritası modelin bulduğu binalara dayanır. Listenin boş olması hasar olmadığı anlamına gelmez; demo bu durumda uyarı gösterir.
- Araştırma prototipidir, saha doğrulamasının yerini tutmaz.

## Veri ve lisans

xBD: Gupta, R. vd. (2019), *xBD: A Dataset for Assessing Building Damage from Satellite Imagery*, arXiv:1911.09296. Görüntüler Maxar Open Data Program, CC BY-NC-SA 4.0. Bu depodaki uydu görüntüsü içeren şekiller aynı lisans koşullarına tabidir.
