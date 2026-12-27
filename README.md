# ML Workbench — Canlı Tarayıcı İçi Model Eğitimi & Karar Sınırı Stüdyosu

Hiçbir hazır harici ML kütüphanesi veya sabit sayı olmadan, doğrudan tarayıcı içinde **KNN**, **Bagged Random Forest (Gini Karar Ağaçları)**, **Softmax Lojistik Regresyon** ve **Polinom Ridge Regresyon** modellerini eğiten, **2D karar sınırını** piksel bazında çizen ve gerçek **Train/Test** metriklerini hesaplayan etkileşimli makine öğrenmesi laboratuvarı.

## Öne Çıkan Özellikler

- **4 Sentetik & Klasik Problem:** İki Ay (Non-Linear), Iris 2D (3 Sınıf), 3-Sınıf Sarmal ve Polinom Regresyon + gürültü / örnek sayısı / train-test oranı kontrolü.
- **Gerçek Zamanlı Eğitim & Hiperparametreler:** KNN (`K`), Karar Ormanı (`n_estimators`, `max_depth`), Lojistik Regresyon (`LR`, `Epochs`) ve Polinom Ridge (`Derece`, `λ`).
- **Etkileşimli Tuval:** Tuvale tıklayarak kendi eğitim noktanı ekle ve karar sınırının anında nasıl güncellendiğini gör.
- **Canlı Kıyaslama & Karışıklık Matrisi:** Tüm modelleri aynı Train/Test bölmesi üzerinde yarıştırıp Accuracy, Macro-F1, R², RMSE ve eğitim süresini kıyasla.

## Canlı Demo

- [ardakaya.tr/ml-lab](https://ardakaya.tr/ml-lab/)
- Python Scikit-learn Pipeline Repoları: [subu-operasyonel-yz-ml](https://github.com/arda0009/subu-operasyonel-yz-ml)
