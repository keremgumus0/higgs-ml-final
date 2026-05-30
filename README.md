# HIGGS: Özellik Seçimi ve Hiperparametre Optimizasyonu

Üsküdar Üniversitesi  Makine Öğrenmesi Final Ödevi

## Proje

HIGGS veri setinden (11M örnek, 28 özellik) alınan rastgele 100.000 örnek üzerinde, filtre tabanlı özellik seçimi ve nested cross-validation ile hiperparametre optimizasyonu uygulanır. KNN, SVM, MLP ve XGBoost modelleri iki ayrı deneyle karşılaştırılır: Deney A iç döngüde en iyi öznitelik sayısını seçer, Deney B iç döngüde en iyi hiperparametreleri arar.

Pipeline: IQR ile aykırı değer analizi ve clipping, MinMaxScaler ile [0,1] ölçekleme, ANOVA F-score ile özellik seçimi, dış 5 / iç 3 katlı nested cross-validation. Tüm dönüşümler sızıntıyı önlemek için cross-validation içinde fit edilir.

## Sonuç

XGBoost her iki deneyde de en başarılı modeldir (Deney B ROC-AUC 0.778). Sıralama: XGBoost > MLP (0.766) > SVM (0.751) > KNN (0.689). En iyi kombinasyon, ANOVA F-score ile seçilen öznitelikler üzerinde XGBoost'tur (öğrenme oranı 0.1, derinlik 3, 200 ağaç).

## İçerik

- `MakineOgrenmesi_254329006_Final.ipynb` - Google Colab notebook (tüm kod, grafikler ve çıktılar)
- `HIGGS_Rapor.docx` - Final raporu (gömülü grafikler ve sonuç tabloları)

Ortam: Python 3.12, scikit-learn 1.6.1, XGBoost 3.2.0 (CUDA), Tesla T4. Tekrarlanabilirlik için `random_state=42`. Veri seti: https://archive.ics.uci.edu/ml/datasets/HIGGS
