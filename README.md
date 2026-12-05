# Otel Rezervasyon İptal Tahmin Sistemi

**Makine Öğrenmesi Yöntemleri ile Otel Rezervasyon İptallerinin Tahmini ve Karar Destek Sistemi Geliştirilmesi**

Bir otel rezervasyonunun iptal edilme olasılığını rezervasyon anındaki bilgilerle tahmin eden ve rezervasyonu
düşük / orta / yüksek risk grubuna ayıran Streamlit uygulaması.

- **Model:** Random Forest + sigmoid (Platt) kalibrasyonu
- **Test performansı:** ROC-AUC 0,819 · F1 0,626 · Recall 0,71 · Precision 0,56 (karar eşiği 0,30)
- **Veri:** Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.

## Uygulamayı çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Testler

```bash
python tests/test_senaryolar.py
```

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `app.py` | Streamlit arayüzü |
| `app_logic.py` | Girdi oluşturma, doğrulama, tahmin, risk kategorisi, "ne olursa" analizi, toplu tahmin |
| `preprocessing.py` | Temizlik, özellik mühendisliği ve ön işleme pipeline'ı (model dosyası bunu kullanır) |
| `modeling.py` | Model değerlendirme fonksiyonları |
| `models/karar_destek_modeli.joblib` | Eğitilmiş ve kalibre edilmiş model |
| `models/karar_ayarlari.json` | Karar eşiği, risk bantları, önerilen aksiyonlar, test performansı |
| `data/ornek_rezervasyonlar.csv` | Toplu analiz için örnek dosya |
| `data/train.csv`, `data/test.csv` | Temizlenmiş eğitim ve test verisi |
| `tests/test_senaryolar.py` | Farklı rezervasyon senaryolarıyla testler |
