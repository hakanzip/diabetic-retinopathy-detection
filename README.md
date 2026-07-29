# Göz Hastalığı Tespiti: Diyabetik Retinopati Var mı, Yok mu?

Göz muayenesinde doktorun saniyeler içinde fark ettiği şeyi makineye öğretiyoruz. Retina fotoğrafından çıkarılmış ölçümlere bakıp hastalık belirtisi var mı yok mu diye karar verdireceğiz.

## Veri seti

UCI Machine Learning Repository, "Diabetic Retinopathy Debrecen" (id=329), `ucimlrepo` paketiyle doğrudan API'den çekildi. Bu bir görüntü veri seti değil: Messidor retina görüntü setinden önceden çıkarılmış 19 sayısal/ikili özellik var (mikroanevrizma sayımı `ma1`-`ma6`, eksüda lekesi ölçümü `exudate1`-`exudate8`, makula-optik disk mesafesi, optik disk çapı, görüntü kalitesi ve ön-tarama sonucu gibi). Hedef: `Class`, 1 = diyabetik retinopati (DR) belirtisi var, 0 = yok.

Ham veri 1151 satırdı, iki temizlik adımından sonra 1146 satıra indi. İlki ilginç bir kusur: `ucimlrepo`'dan gelen tabloda "exudate3" adlı sütun hem isim hem değer olarak iki kez geliyordu (satır satır karşılaştırdık, tamamı birebir aynı çıktı). Orijinal makalede (Antal & Hajdu, 2014) 8 ayrı eksüda özelliği tanımlı olduğu için ikinci kopyayı `exudate4` diye yeniden adlandırdık, ama içeriği hâlâ `exudate3`'ün birebir kopyası; gerçek `exudate4` ölçümüne erişimimiz yok. Sütunu silmedik, veri setinde tuttuk. Korelasyon ısı haritasında bu ikisi arasında r=1.00 çıkması da bu durumu doğruluyor.

İkincisi: 5 satır çifti (10 satır) tüm özniteliklerde birebir aynıydı, muhtemelen aynı görüntünün pipeline'dan iki kez geçmesinden kaynaklanıyor. Sınıf etiketinde çelişki yoktu, her çiftin iki satırı da aynı Class değerine sahipti. Eğitim/test ayrımından önce bu tekrarları sildik; aksi halde aynı satırın bir kopyası eğitimde, diğeri testte kalıp yapay olarak şişirilmiş bir skor üretebilirdi.

Temizlik sonrası sınıf dağılımı dengeli: DR var 606 (%52.9), DR yok 540 (%47.1). Eksik değer yok. `quality` (görüntü kalitesi) sütununda sadece 4 satır kötü kalite işaretli, hepsi de DR yok grubunda. n çok küçük olduğu için bunu bir örüntü saymadık, satırları silmedik.

İlginç bir bulgu da şu: `ma1`-`ma6` (aynı mikroanevrizma sayımının farklı güven eşiklerindeki hali) birbiriyle 0.86-1.00 korelasyonlu, yani altı sütun aynı bilgiyi neredeyse altı kez tekrar ediyor. Buna karşın klinik ön-tarama bayrağı (`pre_screening`) hedefle sadece 0.078 korelasyonlu, ham lezyon sayımları (`ma1`-`ma4`, 0.20-0.29) çok daha güçlü bir sinyal taşıyor. Yani modelin ham ölçümlere dayanması, hazır ön-tarama sonucundan daha bilgilendirici çıktı.

## Modeller

Üç model eğitildi, hepsi `GridSearchCV` ile (veri küçük olduğu için tam ızgara taraması yapılabildi) 5 katlı çapraz doğrulama ve F1 skoruna göre ayarlandı. Tüm modellerde `StandardScaler` ile ölçeklenmiş veri kullanıldı (ağaç tabanlı modelleri etkilemiyor, ama aynı pipeline'da tutarlılık için).

Karar Ağacı derinlik, dallanma eşiği ve kriter (gini/entropy) üzerinden tarandı; en iyi kombinasyon `criterion=gini`, `max_depth=None`, `min_samples_leaf=4`, `min_samples_split=10` çıktı. SVM mesafeye dayalı olduğu için ölçekleme zorunlu; `probability=True` ile Platt ölçeklendirmesi açılarak ROC/PR eğrileri için olasılık üretimi sağlandı, çekirdek (rbf/linear), C ve gamma tarandı, en iyisi `kernel=rbf`, `C=100`, `gamma=0.01` oldu. Üçüncü ve daha gelişmiş model olarak XGBoost eklendi: ağaçları sırayla eğitip her birinin bir öncekinin hatasını düzeltmeye çalıştığı bir gradyan artırma yöntemi. Ağaç sayısı, derinlik ve öğrenme oranı tarandı, en iyisi `n_estimators=200`, `max_depth=2`, `learning_rate=0.2` ile geldi.

Değerlendirmeyi accuracy'ye bırakmadık: precision, recall, F1, ROC-AUC ve PR-AUC (precision-recall eğrisi altında kalan alan) birlikte izlendi.

## Sonuçlar (test seti, 230 örnek)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | CV F1 (ortalama) |
|---|---|---|---|---|---|---|---|
| Karar Ağacı | 0.6696 | 0.7130 | 0.6311 | 0.6696 | 0.7073 | 0.7019 | 0.6295 |
| **SVM** | **0.7174** | 0.8132 | 0.6066 | **0.6948** | **0.8286** | **0.8546** | **0.7451** |
| XGBoost | 0.6826 | 0.7634 | 0.5820 | 0.6605 | 0.7483 | 0.8002 | 0.7150 |

SVM tüm metriklerde önde: en yüksek F1, ROC-AUC, PR-AUC ve CV F1. Karışıklık matrisine bakıldığında (`gorseller/06_karisiklik_matrisi.png`) 122 gerçek DR-var vakasından 74'ü doğru yakalanmış (recall %60.7), 48'i kaçmış; 108 gerçek DR-yok vakasından 91'i doğru (precision %81.3). Bu recall seviyesi bir tarama aracı için düşük sayılır, kaçırılan 48 vaka klinik açıdan ciddi bir eksik. Bu veri seti üzerinde literatürde (Antal & Hajdu, 2014) daha yüksek doğruluklar bildirilmiş, ama onlar birden fazla sınıflandırıcının birleştirildiği ansambl yöntemleri kullanıyor; burada amaç üç temel algoritmayı dürüstçe karşılaştırmak, üretim kalitesinde bir tarama sistemi iddia etmiyoruz.

## Küçük örneklem uyarısı

Test seti 230 örnek (100 eşiğini aşıyor, tamamen anlamsız değil) ama modeller arasındaki 0.01-0.04'lük F1 farkı yine de örnekleme gürültüsüne bağlanabilir. Tablodaki CV F1 sütunu (5 katlı, 916 eğitim satırı üzerinde) tekil test skorundan daha güvenilir bir gösterge; orada da SVM en önde (0.7451), bu da tek seferlik bir tesadüf olmadığını destekliyor.

## Görsellerden iki bulgu

`gorseller/04_korelasyon_isi_haritasi.png` yukarıda bahsedilen iki bulguyu görsel olarak doğruluyor: `exudate3`/`exudate4` arasında r=1.00 (kopya sütun) ve `ma1`-`ma6` bloğunda 0.86-1.00 arasında yoğun kırmızı bir küme (aynı bilginin tekrarı). İleri bir iterasyonda bu iki aileyi tek birer bileşene indirgemek (ör. PCA ya da basitçe ortalama alarak) modeli sadeleştirebilir, denenmedi.

`gorseller/03_svm_karar_siniri.png` SVM'nin en önemli 2 öznitelik üzerindeki (XGBoost önem sıralamasından, aşırı sıfır-şişkin `exudate5`-`exudate8` hariç tutularak seçilen `ma6` ve `exudate1`) karar sınırını gösteriyor. Eğri belirgin bir diyagonal ayrım çiziyor ama iki sınıf bölgesinin ortasında geniş bir gri alan (belirsizlik bandı) var. Bu da yalnızca 2 özniteliğe bakıldığında ayrımın net olmadığını, gerçek modelin 19 özniteliğin tamamına ihtiyaç duyduğunu gösteriyor.

## Dosyalar

- `proje.py`: çalıştırılabilir ana script (jupytext light format).
- `proje.ipynb`: `jupyter nbconvert --execute` ile baştan sona çalıştırılmış, çıktıları diskte duran defter (18 kod hücresi, hatasız).
- `veri/diabetic_retinopathy_debrecen_temiz.csv`: temizlenmiş (kopya satırlar silinmiş, `exudate4` yeniden adlandırılmış) 1146 satırlık veri.
- `veri/model_karsilastirma_sonuclari.csv`: yukarıdaki tablonun ham hali.
- `gorseller/`: 6 görsel — hastalık dağılımı (donut), sınıfa göre öznitelik dağılımları (violin, 6 panel), SVM karar sınırı (contour), korelasyon ısı haritası, ROC + Precision-Recall eğrileri (3 model birlikte), karışıklık matrisi. Plotly ile üretilenler hem `.png` hem etkileşimli `.html`; seaborn ile üretilen korelasyon haritası sadece `.png`.

## Kullanılan kütüphaneler

- [ucimlrepo](https://github.com/uci-ml-repo/ucimlrepo), UCI veri setini doğrudan çekme
- [scikit-learn](https://scikit-learn.org/stable/): Karar Ağacı, SVM, `GridSearchCV`, `StandardScaler`, metrikler
- [XGBoost](https://xgboost.readthedocs.io/), gradyan artırma sınıflandırıcısı
- [pandas](https://github.com/pandas-dev/pandas), veri işleme
- [numpy](https://github.com/numpy/numpy), sayısal işlemler
- [scipy](https://scipy.org/), çarpıklık (skewness) hesaplaması
- [Plotly](https://plotly.com/python/), etkileşimli görseller (donut, violin, contour, subplot)
- [Kaleido](https://github.com/plotly/Kaleido), Plotly grafiklerinin PNG'ye dönüştürülmesi
- [seaborn](https://seaborn.pydata.org/), korelasyon ısı haritası
- [matplotlib](https://matplotlib.org/), seaborn'un alt katmanı
- [jupytext](https://jupytext.readthedocs.io/), `.py` <-> `.ipynb` dönüşümü

## Notlar (varsayımlar ve bilinçli kararlar)

- İkinci "exudate3" sütunu `exudate4` olarak yeniden adlandırıldı, silinmedi. Gerekçe: orijinal makalede 8 eksüda özelliği tanımlı, sütun silinirse öznitelik sayısı literatürle uyuşmaz hale gelirdi. Güven: yüksek (satır satır doğrulandı).
- 5 tam tekrar eden satır çifti, eğitim/test ayrımından önce silindi (1151 → 1146). Gerekçe: aynı satırın train ve test'e bölünmesi veri sızıntısına (leakage) yol açardı. Güven: yüksek.
- `quality=0` olan 4 satır silinmedi. Gerekçe: n=4 güvenilir bir örüntü çıkarmaya yetmiyor, silmek keyfi bir müdahale olurdu. Güven: düşük-orta, ileride bu satırların modele gürültü kattığı görülürse yeniden değerlendirilebilir.
- SVM karar sınırı görseli için öznitelik seçiminde aşırı sıfır-şişkin (`exudate5`-`exudate8`, çarpıklık katsayısı 8-12) öznitelikler adaylıktan çıkarıldı; `log1p` dönüşümü bile denendiğinde (violin panelinde uygulandı) bu özniteliklerin dağılımı 2B karar sınırında okunaksız kalıyordu. Bu sadece görselleştirme kararı, modelleme/skor hesaplaması etkilenmedi.
- GridSearchCV skorlama metriği olarak F1 seçildi (accuracy yerine), çünkü sınıflar hafif dengesiz ve DR-var vakasını kaçırmak (false negative) klinik olarak daha maliyetli.
