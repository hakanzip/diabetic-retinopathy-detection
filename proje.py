# %% [markdown]
# # Göz Hastalığı Tespiti — Diyabetik Retinopati Var mı, Yok mu?
#
# Bir göz doktoru retina fotoğrafına baktığında mikroanevrizma (küçük kan
# damarı şişmeleri) ve eksüda (sızıntı lekesi) sayısına, bunların konumuna
# bakarak diyabetik retinopati (DR) belirtisi olup olmadığına karar verir. Biz
# burada bu görüntülerden önceden çıkarılmış sayısal ölçümlere bakıp aynı
# ayrımı yapan bir sınıflandırma modeli kuruyoruz. Üç ayrı algoritmayı (Karar
# Ağacı, SVM, XGBoost) hiperparametre araması ve 5 katlı çapraz doğrulama ile
# eğitip karşılaştırıyoruz.
#
# **Veri seti:** UCI Machine Learning Repository, "Diabetic Retinopathy
# Debrecen" (id=329) — `ucimlrepo` paketi ile doğrudan API'den çekiliyor.
# 1151 retina görüntüsü, Messidor görüntü setinden çıkarılmış 19 özellik.
# Bu bir GÖRÜNTÜ veri seti DEĞİL, görüntü işleme pipeline'ından geçmiş,
# tablo haline getirilmiş öznitelikler (mikroanevrizma sayımı, eksüda alanı,
# optik disk mesafesi vb.).

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Notebook (jupyter nbconvert --execute) icinde __file__ tanimli olmuyor,
# script olarak calistirinca ise var. Ikisinde de calissin diye boyle yaziyoruz.
PROJE_KOK = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()
GORSEL_KOK = PROJE_KOK / "gorseller"
VERI_KOK = PROJE_KOK / "veri"
GORSEL_KOK.mkdir(exist_ok=True)
VERI_KOK.mkdir(exist_ok=True)

RASSAL_TOHUM = 42
np.random.seed(RASSAL_TOHUM)

# Dataviz skill'inin dogrulanmis varsayilan paleti (references/palette.md),
# projeler arasi tutarlilik icin ayni palet 07_kanser_hucresi projesiyle
# birebir ayni kullaniliyor.
RENK_MAVI = "#2a78d6"
RENK_TURUNCU = "#eb6834"
RENK_SU_YESILI = "#1baf7a"
RENK_SARI = "#eda100"
RENK_MOR = "#4a3aa7"
RENK_KIRMIZI = "#e34948"
RENK_GRI = "#8a8a86"
YUZEY_RENK = "#fcfcfb"
METIN_RENK = "#0b0b0b"
IKINCIL_METIN_RENK = "#52514e"

# DR yok / DR var ikili siniflandirmasinda kategorik sira: slot1 (mavi) = DR
# yok / "guvenli", slot2 (turuncu) = DR var / "dikkat gerektiren" -- diger
# projelerdeki (06, 07) ayni mantik.
RENK_DR_YOK = RENK_MAVI
RENK_DR_VAR = RENK_TURUNCU

PLOTLY_TEMA = dict(
    font=dict(family="Helvetica, Arial, sans-serif", size=13, color=METIN_RENK),
    paper_bgcolor=YUZEY_RENK,
    plot_bgcolor=YUZEY_RENK,
    title_font=dict(size=17, color=METIN_RENK),
    margin=dict(l=60, r=30, t=70, b=50),
)


def tema_uygula(fig, baslik=None):
    """Tum grafiklere ayni modern/sik temayi uygular (dataviz skill paleti)."""
    fig.update_layout(**PLOTLY_TEMA)
    if baslik:
        fig.update_layout(title=baslik)
    fig.update_xaxes(showgrid=True, gridcolor="#ececea", zeroline=False, linecolor="#d8d8d4")
    fig.update_yaxes(showgrid=True, gridcolor="#ececea", zeroline=False, linecolor="#d8d8d4")
    return fig


def gorsel_kaydet(fig, dosya_adi, html_de=True, genislik=1000, yukseklik=650):
    """Plotly gorselini PNG (ve istege bagli HTML) olarak gorseller/ klasorune kaydeder."""
    png_yolu = GORSEL_KOK / f"{dosya_adi}.png"
    fig.write_image(str(png_yolu), width=genislik, height=yukseklik, scale=2)
    mesaj = f"  -> kaydedildi: {png_yolu.name} ({png_yolu.stat().st_size} byte)"
    if html_de:
        html_yolu = GORSEL_KOK / f"{dosya_adi}.html"
        fig.write_html(str(html_yolu), include_plotlyjs="cdn")
        mesaj += f", {html_yolu.name}"
    print(mesaj)


# %% [markdown]
# ## 1. Veriyi çekme ve ilk temizlik

# %%
from ucimlrepo import fetch_ucirepo

veri = fetch_ucirepo(id=329)
X_ham = veri.data.features.copy()
y = veri.data.targets.copy()["Class"]
y.name = "dr_var"

print("Ham veri boyutu:", X_ham.shape)
print("Sutunlar:", list(X_ham.columns))

# %% [markdown]
# **Not (veri kalitesi bulgusu 1 — tekrarlanan sütun adı):** `ucimlrepo`
# paketinden gelen öznitelik tablosunda "exudate3" adlı sütun İKİ KEZ
# geliyor, hem isim hem DEĞER olarak birebir aynı (doğrulandı:
# `sütun[10].values == sütun[11].values` → tamamı `True`). Orijinal makalede
# (Antal & Hajdu, 2014) 8 farklı eksüda özelliği (exudate1-8) tanımlı; bu
# muhtemelen UCI/ucimlrepo tarafındaki bir isimlendirme kusuru, ikinci
# "exudate3" aslında "exudate4" olmalı ama verisi de gerçekten kopyalanmış
# geliyor (yani bilgi kaybı var — gerçek exudate4 ölçümüne erişimimiz yok,
# elimizdeki sadece exudate3'ün bir kopyası). Bunu ileride korelasyon
# ısı haritasında yeniden karşımıza çıkaracağız (r=1.00 olarak görünecek).
# Güven: yüksek (satır satır doğrulandı). Karar: sütunu "exudate4" olarak
# yeniden adlandırıp veri setinde tutuyoruz (silmiyoruz) — modelin bu
# tekrarlı bilgiyi nasıl ağırlıklandırdığını görmek de bir bulgu.

# %%
sutun_adlari = list(X_ham.columns)
tekrar_indeksleri = [i for i, ad in enumerate(sutun_adlari) if ad == "exudate3"]
assert len(tekrar_indeksleri) == 2, "Beklenen tekrar deseni degisti, veri kaynagini kontrol et."
sutun_adlari[tekrar_indeksleri[1]] = "exudate4"
X_ham.columns = sutun_adlari
print("exudate3 ile exudate4 birebir ayni mi:", (X_ham["exudate3"] == X_ham["exudate4"]).all())

# %% [markdown]
# **Not (veri kalitesi bulgusu 2 — tam tekrarlayan satırlar):** Öznitelik
# tablosunda (Class hariç, tekrarlı `exudate4` sütunu tek sayılarak) 5 satır
# çifti (10 satır) birebir aynı değerlere sahip. Bu, aynı görüntünün pipeline
# üzerinden iki kez geçmiş olabileceğine işaret ediyor. Sınıf etiketinde
# çelişki YOK (her çiftin iki satırı da aynı Class değerine sahip — kontrol
# edildi), yani hatalı etiketleme değil, muhtemelen görüntü tekrarı. Eğitim/
# test ayrımından ÖNCE bu tekrarları siliyoruz — aksi halde aynı satırın bir
# kopyası eğitimde, diğeri testte kalıp yapay olarak yüksek (sızıntılı) skor
# üretebilirdi. Güven: yüksek.

# %%
X_tekil_kontrol = X_ham.loc[:, ~X_ham.columns.duplicated()]
tekrar_maskesi = X_tekil_kontrol.duplicated(keep="first")
print("Silinen tekrarlayan satır sayısı:", tekrar_maskesi.sum())
X = X_ham.loc[~tekrar_maskesi].reset_index(drop=True)
y = y.loc[~tekrar_maskesi].reset_index(drop=True)
print("Temizlenmiş veri boyutu:", X.shape)

DR_ETIKETLERI = {0: "DR yok", 1: "DR var"}
print()
print("Eksik değer sayısı (toplam):", int(X.isnull().sum().sum()))
print()
print("Hastalık dağılımı:")
print(y.map(DR_ETIKETLERI).value_counts())
print(y.value_counts(normalize=True).round(4))

# %% [markdown]
# Gözlemler:
# - 1151 satırdan 5 tam tekrar silindikten sonra 1146 satır, 19 öznitelik
#   kaldı. Eksik değer yok.
# - Sınıf dağılımı oldukça dengeli: DR var %53.3, DR yok %46.7 — dengesiz
#   sınıf düzeltmesi (class_weight, SMOTE vb.) gerekmiyor.
# - `quality` (görüntü kalitesi) sütununda sadece 4 satır "kötü kalite" (0)
#   işaretli, hepsi de DR yok grubunda. Bu kadar küçük bir alt grup güvenilir
#   bir örüntü çıkarmaya yetmez (n=4), satırlar silinmedi ama not düşülüyor.
#   Güven: düşük (n çok küçük, rastlantı olabilir).

# %% [markdown]
# ## 2. Öznitelikler arası ilişki — ön keşif
#
# Modellemeye geçmeden önce hangi özniteliklerin hedefle ve birbiriyle nasıl
# ilişkili olduğuna bakıyoruz (puzzle modu: hiçbir sütunu izole değerlendirme).

# %%
korelasyon_tum = X.assign(dr_var=y).corr(numeric_only=True)
hedef_korelasyon = korelasyon_tum["dr_var"].drop("dr_var").abs().sort_values(ascending=False)
print("Hedefle mutlak korelasyon (büyükten küçüğe):")
print(hedef_korelasyon)

print()
print("ma1-ma6 arası korelasyon (aynı ölçümün farklı güven eşiklerinde sayımı):")
print(X[["ma1", "ma2", "ma3", "ma4", "ma5", "ma6"]].corr().round(2))

# %% [markdown]
# **YENİ KEŞİF (desen avcılığı):** `ma1`...`ma6` (mikroanevrizma sayımı,
# güven eşiği α=0.5'ten 1.0'a kadar) birbiriyle 0.86-1.00 arasında neredeyse
# mükemmel korelasyonlu — beklenen bir durum çünkü aynı lezyonun farklı güven
# seviyelerindeki sayımları. Pratik sonucu: bu 6 sütun tek bir "mikroanevrizma
# yoğunluğu" bilgisini 6 kez tekrar ediyor, modele 6 kat ağırlık veriyor
# olabilir. İkinci bulgu: klinik ön-tarama sonucu (`pre_screening`) hedefle
# sadece 0.077 korelasyonlu — yani doktorun/pipeline'ın hızlı ön-taramasından
# çok, ham lezyon sayımları (`ma1`-`ma4`, korelasyon 0.23-0.29) DR'yi daha iyi
# ayırt ediyor. Bu, modelin ham ölçümlere dayanmasının ön-taramadan daha güçlü
# bir sinyal taşıdığını gösteriyor. Güven: yüksek (n=1146, doğrudan hesaplanan
# korelasyon katsayıları).

# %% [markdown]
# ## 3. Eğitim/test ayrımı ve ölçekleme

# %%
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RASSAL_TOHUM, stratify=y
)
print("Eğitim seti:", X_egitim.shape, " Test seti:", X_test.shape)
print("Eğitimde DR var oranı:", y_egitim.mean().round(4), " Testte:", y_test.mean().round(4))

olcekleyici = StandardScaler()
X_egitim_olcekli = pd.DataFrame(
    olcekleyici.fit_transform(X_egitim), columns=X.columns, index=X_egitim.index
)
X_test_olcekli = pd.DataFrame(
    olcekleyici.transform(X_test), columns=X.columns, index=X_test.index
)

cv_semasi = StratifiedKFold(n_splits=5, shuffle=True, random_state=RASSAL_TOHUM)

# %% [markdown]
# ## 4. Model 1 — Karar Ağacı (Decision Tree)
#
# Ağaç tabanlı olduğu için ölçekleme sonucu etkilemez, ama aynı pipeline'da
# tutarlılık için ölçeklenmiş veri kullanılmaya devam ediliyor. Veri küçük
# olduğundan (1146 satır) `GridSearchCV` ile TAM ızgara taraması yapılıyor.

# %%
agac_izgara = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "criterion": ["gini", "entropy"],
}

agac_arama = GridSearchCV(
    DecisionTreeClassifier(random_state=RASSAL_TOHUM),
    agac_izgara,
    cv=cv_semasi,
    scoring="f1",
    n_jobs=2,
    refit=True,
)
agac_arama.fit(X_egitim_olcekli, y_egitim)
print("Karar Ağacı taranan kombinasyon sayısı:", len(agac_arama.cv_results_["params"]))
print("Karar Ağacı en iyi parametreler:", agac_arama.best_params_)
print("Karar Ağacı en iyi CV F1:", round(agac_arama.best_score_, 4))
agac_model = agac_arama.best_estimator_
print("Karar Ağacı gerçek derinliği:", agac_model.get_depth(), " yaprak sayısı:", agac_model.get_n_leaves())

# %% [markdown]
# ## 5. Model 2 — Destek Vektör Makinesi (SVM)
#
# SVM mesafeye dayalı olduğu için ölçeklenmiş veri ZORUNLU. `probability=True`
# ile Platt ölçeklendirmesi açılıyor (ROC/PR eğrileri için olasılık lazım) —
# bu, eğitim süresini bir miktar artırır ama veri küçük olduğu için (~916
# eğitim satırı) sorun yaratmıyor. RBF çekirdeği büyük veri setlerinde çok
# yavaşlayabiliyor (bir önceki projede 20.000 satırda 7 dakika sürmüştü); bu
# veri seti ~1150 satır olduğu için risk düşük, yine de `n_jobs=2` ile
# sınırlı tutuluyor.

# %%
svm_izgara = {
    "kernel": ["rbf", "linear"],
    "C": [0.1, 1, 10, 50, 100],
    "gamma": ["scale", "auto", 0.01, 0.1],
}

svm_arama = GridSearchCV(
    SVC(probability=True, random_state=RASSAL_TOHUM),
    svm_izgara,
    cv=cv_semasi,
    scoring="f1",
    n_jobs=2,
    refit=True,
)
svm_arama.fit(X_egitim_olcekli, y_egitim)
print("SVM taranan kombinasyon sayısı:", len(svm_arama.cv_results_["params"]))
print("SVM en iyi parametreler:", svm_arama.best_params_)
print("SVM en iyi CV F1:", round(svm_arama.best_score_, 4))
svm_model = svm_arama.best_estimator_

# %% [markdown]
# ## 6. Model 3 — XGBoost (ek/gelişmiş model)
#
# Gradyan artırma (gradient boosting) ailesinden, ağaçları sırayla eğitip her
# birinin bir öncekinin hatasını düzeltmeye çalıştığı bir ansambl. Random
# Forest'tan farkı: ağaçlar paralel değil, ardışık ve hataya-odaklı kuruluyor.
# Bellek/CPU kısıtları nedeniyle `n_jobs=2` kullanılıyor, ızgara da makul
# tutuluyor.

# %%
xgb_izgara = {
    "n_estimators": [100, 200, 300],
    "max_depth": [2, 3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
}

xgb_arama = GridSearchCV(
    XGBClassifier(
        random_state=RASSAL_TOHUM,
        n_jobs=2,
        eval_metric="logloss",
        use_label_encoder=False,
    ),
    xgb_izgara,
    cv=cv_semasi,
    scoring="f1",
    n_jobs=2,
    refit=True,
)
xgb_arama.fit(X_egitim_olcekli, y_egitim)
print("XGBoost taranan kombinasyon sayısı:", len(xgb_arama.cv_results_["params"]))
print("XGBoost en iyi parametreler:", xgb_arama.best_params_)
print("XGBoost en iyi CV F1:", round(xgb_arama.best_score_, 4))
xgb_model = xgb_arama.best_estimator_

# %% [markdown]
# ## 7. Test seti üzerinde model karşılaştırması

# %%
modeller = {
    "Karar Ağacı": agac_model,
    "SVM": svm_model,
    "XGBoost": xgb_model,
}
en_iyi_parametreler = {
    "Karar Ağacı": agac_arama.best_params_,
    "SVM": svm_arama.best_params_,
    "XGBoost": xgb_arama.best_params_,
}
cv_skorlari = {
    "Karar Ağacı": agac_arama.best_score_,
    "SVM": svm_arama.best_score_,
    "XGBoost": xgb_arama.best_score_,
}

sonuc_satirlari = []
tahmin_kayit = {}
for isim, model in modeller.items():
    y_tahmin = model.predict(X_test_olcekli)
    y_olasilik = model.predict_proba(X_test_olcekli)[:, 1]
    tahmin_kayit[isim] = (y_tahmin, y_olasilik)
    sonuc_satirlari.append({
        "Model": isim,
        "Accuracy": accuracy_score(y_test, y_tahmin),
        "Precision": precision_score(y_test, y_tahmin),
        "Recall": recall_score(y_test, y_tahmin),
        "F1": f1_score(y_test, y_tahmin),
        "ROC-AUC": roc_auc_score(y_test, y_olasilik),
        "PR-AUC": average_precision_score(y_test, y_olasilik),
        "CV_F1_ortalama": cv_skorlari[isim],
    })

sonuc_tablosu = pd.DataFrame(sonuc_satirlari).set_index("Model").round(4)
print(sonuc_tablosu)
sonuc_tablosu.to_csv(VERI_KOK / "model_karsilastirma_sonuclari.csv")

en_iyi_model_adi = sonuc_tablosu["F1"].idxmax()
print(f"\nTest setinde F1'e göre en iyi model: {en_iyi_model_adi}")
print(f"Aynı modelin recall'u (DR'yi yakalama oranı): {sonuc_tablosu.loc[en_iyi_model_adi, 'Recall']:.4f}")

# %% [markdown]
# **Not (küçük örneklem uyarısı):** Test seti 230 örnek (>100 eşiğini
# aşıyor, tamamen anlamsız değil) ama modeller arasındaki 0.01-0.04'lük F1
# farkı yine de örnekleme gürültüsüne bağlanabilir. Tablodaki `CV_F1_ortalama`
# sütunu (5 katlı, 916 eğitim satırı üzerinde) tekil test skorundan daha
# güvenilir bir gösterge.

# %% [markdown]
# ## 8. Görselleştirmeler

# %% [markdown]
# ### Görsel 1 — Hastalık dağılımı (donut)

# %%
dr_sayilari = y.value_counts().sort_index()
etiketler = ["DR yok (0)", "DR var (1)"]

fig1 = go.Figure(
    data=[
        go.Pie(
            labels=etiketler,
            values=dr_sayilari.values,
            hole=0.55,
            marker=dict(colors=[RENK_DR_YOK, RENK_DR_VAR], line=dict(color=YUZEY_RENK, width=3)),
            textinfo="label+percent",
            textfont=dict(size=13, color=METIN_RENK),
            sort=False,
        )
    ]
)
fig1.add_annotation(
    text=f"{len(y)}<br>retina görüntüsü", x=0.5, y=0.5, showarrow=False,
    font=dict(size=15, color=METIN_RENK),
)
fig1 = tema_uygula(fig1, "Hastalık Dağılımı — Diyabetik Retinopati Var / Yok")
fig1.update_layout(showlegend=False)
gorsel_kaydet(fig1, "01_hastalik_dagilimi_donut")

# %% [markdown]
# ### Görsel 2 — Özellik dağılımları sınıfa göre (violin)
#
# **Not 1 (öznitelik seçimi):** 19 özniteliğin tamamını göstermek yerine,
# hedefle en yüksek korelasyonlu ama birbirine çok benzemeyen (aşırı kolinear
# olmayan) 6 sürekli öznitelik seçiliyor. Seçim algoritması: önce hedef-
# korelasyonuna göre sırala, sonra zaten seçilmiş bir öznitelikle
# |korelasyon| > 0.85 olan adayları atla (aksi halde ma1-ma4 birbirinin
# neredeyse birebir kopyası olduğu için panel 6 kez aynı grafiği gösterirdi).
#
# **Not 2 (log dönüşümü, sadece görsel):** `exudate5`-`exudate8` aşırı sağa
# çarpık (çarpıklık katsayısı 8-12, çoğu değer 0'a çok yakın, birkaç uç
# değer 20-50'ye kadar çıkıyor). Ham ölçekte çizilince violin neredeyse tek
# bir çizgiye sıkışıp anlaşılmaz oluyordu. Bu yüzden çarpıklığı 3'ü aşan
# öznitelikler SADECE bu görselde `log1p` ile dönüştürülüp gösteriliyor;
# modelleme ham (dönüştürülmemiş) veri üzerinden yapılmaya devam ediyor.

# %%
from scipy.stats import skew as _skew

surekli_ozellikler = [c for c in X.columns if c not in ("quality", "pre_screening", "am_fm_classification")]
oncelik_sirasi = hedef_korelasyon.reindex(surekli_ozellikler).dropna().sort_values(ascending=False).index.tolist()

secilen_ozellikler = []
for aday in oncelik_sirasi:
    if all(abs(X[aday].corr(X[secili])) <= 0.85 for secili in secilen_ozellikler):
        secilen_ozellikler.append(aday)
    if len(secilen_ozellikler) == 6:
        break
print("Violin paneli için seçilen 6 öznitelik (çeşitlilik filtresinden geçen):", secilen_ozellikler)

carpik_ozellikler = [c for c in secilen_ozellikler if _skew(X[c]) > 3]
print("Sadece görsel için log1p uygulanan (çarpıklık>3) öznitelikler:", carpik_ozellikler)

fig2 = make_subplots(rows=2, cols=3, subplot_titles=[
    f"{o} (log ölçek)" if o in carpik_ozellikler else o for o in secilen_ozellikler
])
for i, ozellik in enumerate(secilen_ozellikler):
    satir, sutun = divmod(i, 3)
    veri_serisi = np.log1p(X[ozellik]) if ozellik in carpik_ozellikler else X[ozellik]
    for deger, isim, renk in [(0, "DR yok", RENK_DR_YOK), (1, "DR var", RENK_DR_VAR)]:
        fig2.add_trace(
            go.Violin(
                y=veri_serisi.loc[y == deger],
                name=isim,
                legendgroup=isim,
                showlegend=(i == 0),
                line=dict(color=renk),
                fillcolor=renk,
                opacity=0.6,
                box_visible=True,
                meanline_visible=True,
                points=False,
            ),
            row=satir + 1, col=sutun + 1,
        )
fig2 = tema_uygula(fig2, "Sınıfa Göre Öznitelik Dağılımları (en ayırt edici 6 öznitelik)")
fig2.update_layout(height=750, violingap=0.15, legend=dict(orientation="h", x=0.5, y=1.1, xanchor="center"))
gorsel_kaydet(fig2, "02_ozellik_dagilimlari_violin", genislik=1200, yukseklik=750)

# %% [markdown]
# ### Görsel 3 — SVM karar sınırı (en önemli 2 öznitelik)
#
# **Not (öznitelik seçimi):** Gerçek SVM modeli (`svm_model`) 19 boyutlu
# uzayda çalışıyor, 19 boyutlu bir sınırı 2B'de göstermek mümkün değil. Bu
# yüzden SADECE bu görsel için, XGBoost'un `feature_importances_`
# sıralamasından en önemli öznitelik seçiliyor; ancak aşırı sıfır-şişkin
# (çarpıklık>3, ör. `exudate5/6/7/8` — değerlerin çoğu tam 0) öznitelikler
# adaylıktan ÇIKARILIYOR çünkü bunlar `log1p` ile bile okunur bir 2B dağılım
# vermiyor (denendi: log1p sonrası ölçeklenince yine de değerlerin ezici
# çoğunluğu tek noktada toplanıp birkaç uç değer ekseni domine ediyordu).
# İkinci öznitelik ise ilkiyle |korelasyonu| 0.6'nın altında kalan bir
# sonraki en önemli, iyi-davranışlı öznitelik. Aynı SVM hiperparametreleri
# ile SADECE bu 2 öznitelik üzerinde ayrı bir gösterim modeli eğitiliyor.
# Karşılaştırma tablosundaki asıl test metrikleri bu 2B modelden DEĞİL, 19
# özellikli tam modelden geliyor.

# %%
onem_sirasi = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("XGBoost öznitelik önem sırası (ilk 8):")
print(onem_sirasi.head(8))

iyi_davranisli_adaylar = [f for f in onem_sirasi.index if _skew(X[f]) <= 3]
print("Aşırı sıfır-şişkin oldukları için elenen adaylar:", [f for f in onem_sirasi.index if f not in iyi_davranisli_adaylar])

en_onemli_1 = iyi_davranisli_adaylar[0]
en_onemli_2 = next(
    aday for aday in iyi_davranisli_adaylar[1:]
    if abs(X[en_onemli_1].corr(X[aday])) < 0.6
)
print(f"\nKarar sınırı için seçilen 2 öznitelik: {en_onemli_1}, {en_onemli_2}")

X_egitim_2b_ham = X_egitim[[en_onemli_1, en_onemli_2]].copy()
X_test_2b_ham = X_test[[en_onemli_1, en_onemli_2]].copy()

olcekleyici_2b = StandardScaler()
X_egitim_2b = olcekleyici_2b.fit_transform(X_egitim_2b_ham)
X_test_2b = olcekleyici_2b.transform(X_test_2b_ham)

svm_2b_parametreler = {k: v for k, v in svm_arama.best_params_.items()}
svm_2b_model = SVC(probability=True, random_state=RASSAL_TOHUM, **svm_2b_parametreler)
svm_2b_model.fit(X_egitim_2b, y_egitim)

x_min, x_max = X_egitim_2b[:, 0].min() - 0.5, X_egitim_2b[:, 0].max() + 0.5
y_min, y_max = X_egitim_2b[:, 1].min() - 0.5, X_egitim_2b[:, 1].max() + 0.5
izgara_x, izgara_y = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
izgara_olasilik = svm_2b_model.predict_proba(np.c_[izgara_x.ravel(), izgara_y.ravel()])[:, 1]
izgara_olasilik = izgara_olasilik.reshape(izgara_x.shape)

fig3 = go.Figure()
fig3.add_trace(go.Contour(
    x=np.linspace(x_min, x_max, 300),
    y=np.linspace(y_min, y_max, 300),
    z=izgara_olasilik,
    colorscale=[[0, RENK_MAVI], [0.5, "#f0efec"], [1, RENK_KIRMIZI]],
    contours=dict(showlines=False),
    colorbar=dict(title="DR olasılığı", tickformat=".0%"),
    opacity=0.85,
))
fig3.add_trace(go.Scatter(
    x=X_egitim_2b[y_egitim.values == 0, 0], y=X_egitim_2b[y_egitim.values == 0, 1],
    mode="markers", name="DR yok",
    marker=dict(color=RENK_DR_YOK, size=6, line=dict(color=METIN_RENK, width=0.5)),
))
fig3.add_trace(go.Scatter(
    x=X_egitim_2b[y_egitim.values == 1, 0], y=X_egitim_2b[y_egitim.values == 1, 1],
    mode="markers", name="DR var",
    marker=dict(color=RENK_DR_VAR, size=6, line=dict(color=METIN_RENK, width=0.5)),
))
x_eksen_etiket = f"{en_onemli_1} (ölçeklenmiş)"
y_eksen_etiket = f"{en_onemli_2} (ölçeklenmiş)"
fig3 = tema_uygula(fig3, f"SVM Karar Sınırı — {en_onemli_1} / {en_onemli_2} (gösterim amaçlı)")
fig3.update_xaxes(title=x_eksen_etiket)
fig3.update_yaxes(title=y_eksen_etiket)
fig3.update_layout(legend=dict(orientation="h", x=0.5, y=-0.18, xanchor="center", yanchor="top"))
gorsel_kaydet(fig3, "03_svm_karar_siniri")

# %% [markdown]
# ### Görsel 4 — Korelasyon ısı haritası (seaborn)
#
# **Not:** Tüm 19 özniteliğin tamamı + hedef gösteriliyor (20x20). Bu görsel
# ayrıca Bölüm 1'de bahsedilen `exudate3`/`exudate4` kopya sütun bulgusunu da
# görsel olarak doğruluyor — ikisi arasında r=1.00 çıkması beklenir.

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

korelasyon_df = X.copy()
korelasyon_df["DR (hedef)"] = y.values
korelasyon_matrisi = korelasyon_df.corr()

plt.figure(figsize=(13, 11))
sns.heatmap(
    korelasyon_matrisi,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    linecolor=YUZEY_RENK,
    annot_kws={"size": 6},
    cbar_kws={"label": "Korelasyon katsayısı"},
)
plt.title("Tüm Öznitelikler Arası Korelasyon", fontsize=14, color=METIN_RENK)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
korelasyon_yolu = GORSEL_KOK / "04_korelasyon_isi_haritasi.png"
plt.savefig(korelasyon_yolu, dpi=150, facecolor=YUZEY_RENK)
plt.close()
print(f"  -> kaydedildi: {korelasyon_yolu.name} ({korelasyon_yolu.stat().st_size} byte)")

print("\nexudate3 / exudate4 korelasyonu (kopya sütun kontrolü):", round(korelasyon_matrisi.loc["exudate3", "exudate4"], 4))

# %% [markdown]
# ### Görsel 5 — ROC ve Precision-Recall eğrileri (3 model birlikte)

# %%
fig5 = make_subplots(
    rows=1, cols=2,
    subplot_titles=("ROC Eğrisi (Alıcı İşletim Karakteristiği)", "Kesinlik-Duyarlılık Eğrisi (Precision-Recall)"),
    horizontal_spacing=0.13,
)
model_renkleri = {"Karar Ağacı": RENK_MOR, "SVM": RENK_SU_YESILI, "XGBoost": RENK_TURUNCU}

fig5.add_trace(
    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Rastgele tahmin",
               line=dict(color=RENK_GRI, dash="dash", width=2), showlegend=True),
    row=1, col=1,
)
dr_orani = y_test.mean()
fig5.add_trace(
    go.Scatter(x=[0, 1], y=[dr_orani, dr_orani], mode="lines", name="Rastgele (temel oran)",
               line=dict(color=RENK_GRI, dash="dash", width=2), showlegend=False),
    row=1, col=2,
)

for isim in modeller:
    _, y_olasilik = tahmin_kayit[isim]
    fpr, tpr, _ = roc_curve(y_test, y_olasilik)
    auc_deger = roc_auc_score(y_test, y_olasilik)
    prec, rec, _ = precision_recall_curve(y_test, y_olasilik)
    pr_auc = average_precision_score(y_test, y_olasilik)
    fig5.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{isim} (AUC={auc_deger:.3f})",
                   line=dict(color=model_renkleri[isim], width=2.5)),
        row=1, col=1,
    )
    fig5.add_trace(
        go.Scatter(x=rec, y=prec, mode="lines", name=f"{isim} (PR-AUC={pr_auc:.3f})",
                   line=dict(color=model_renkleri[isim], width=2.5), showlegend=False),
        row=1, col=2,
    )

fig5 = tema_uygula(fig5, None)
fig5.update_layout(title="Model Karşılaştırması — ROC ve Kesinlik-Duyarlılık (Precision-Recall) Eğrileri", height=600,
                    legend=dict(orientation="h", x=0.5, y=-0.15, xanchor="center"))
fig5.update_xaxes(title="Yanlış Pozitif Oranı", range=[0, 1], row=1, col=1)
fig5.update_yaxes(title="Doğru Pozitif Oranı (Recall)", range=[0, 1.02], row=1, col=1)
fig5.update_xaxes(title="Duyarlılık (Recall)", range=[0, 1], row=1, col=2)
fig5.update_yaxes(title="Kesinlik (Precision)", range=[0, 1.02], row=1, col=2)
gorsel_kaydet(fig5, "05_roc_pr_egrileri", genislik=1200, yukseklik=600)

# %% [markdown]
# ### Görsel 6 — Karışıklık matrisi (en iyi model)

# %%
en_iyi_tahmin, en_iyi_olasilik = tahmin_kayit[en_iyi_model_adi]
karisiklik = confusion_matrix(y_test, en_iyi_tahmin)
karisiklik_etiket = ["DR yok (0)", "DR var (1)"]

fig6 = go.Figure(
    data=go.Heatmap(
        z=karisiklik, x=karisiklik_etiket, y=karisiklik_etiket,
        colorscale=[[0, "#f0efec"], [0.5, "#6da7ec"], [1, "#0d366b"]],
        text=karisiklik, texttemplate="%{text}", textfont=dict(size=22, color=METIN_RENK),
        showscale=False,
    )
)
fig6 = tema_uygula(fig6, f"Karışıklık Matrisi — {en_iyi_model_adi}")
fig6.update_xaxes(title="Tahmin edilen sınıf")
fig6.update_yaxes(title="Gerçek sınıf", autorange="reversed")
gorsel_kaydet(fig6, "06_karisiklik_matrisi")

# %% [markdown]
# ## 9. Ham veriyi diske kaydet

# %%
ham_veri_yolu = VERI_KOK / "diabetic_retinopathy_debrecen_temiz.csv"
X.assign(dr_var=y.values).to_csv(ham_veri_yolu, index=False)
print(f"  -> kaydedildi: {ham_veri_yolu.name} ({ham_veri_yolu.stat().st_size} byte, {X.shape[0]} satır)")

# %% [markdown]
# ## 10. Özet
#
# Aşağıdaki tablo ve görseller `README.md` içinde yorumlanmıştır. Bu defter
# `jupyter nbconvert --execute` ile baştan sona çalıştırılıp çıktıları
# (hücre outputs) diskte saklanmıştır.

# %%
print("=" * 60)
print("SONUÇ TABLOSU")
print("=" * 60)
print(sonuc_tablosu)
print()
print("En iyi model (test F1):", en_iyi_model_adi)
print("Kaydedilen PNG görsel sayısı:", len(list(GORSEL_KOK.glob("*.png"))))
