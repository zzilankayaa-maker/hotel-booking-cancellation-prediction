"""
Uygulama mantığının senaryo testleri (G6).
Çalıştırma: proje klasöründe  `python -m pytest tests -q`  ya da  `python tests/test_senaryolar.py`
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_logic as al          # noqa: E402
import preprocessing as pp      # noqa: E402

MODEL = al.load_model()
AYAR = al.load_settings()

TEMEL = dict(hotel="City Hotel", arrival=dt.date(2017, 7, 14), lead_time=60, nights=3, adults=2, children=0,
             babies=0, meal="BB", market_segment="Online TA", distribution_channel="TA/TO",
             customer_type="Transient", deposit_type="No Deposit", reserved_room_type="A", has_agent=True,
             has_company=False, adr=110.0, special_requests=0, waiting_days=0, is_repeated_guest=False,
             previous_cancellations=0, previous_bookings_not_canceled=0)


def tahmin(**degisiklik):
    b = al.build_booking(**{**TEMEL, **degisiklik})
    hatalar, uyarilar = al.validate(b)
    return (al.predict(MODEL, b, AYAR) if not hatalar else None), hatalar, uyarilar


def test_dusuk_riskli_senaryo():
    # Tatil oteli, doğrudan rezervasyon, 3 gün önce, 2 özel istek, sadık misafir
    p, h, _ = tahmin(hotel="Resort Hotel", market_segment="Direct", distribution_channel="Direct", has_agent=False,
                     lead_time=3, special_requests=2, is_repeated_guest=True, previous_bookings_not_canceled=3, adr=80)
    assert not h and p.risk == "Düşük" and p.probability < 0.15


def test_yuksek_riskli_senaryo():
    # Online acente, 300 gün önce, özel istek yok, daha önce iptal etmiş misafir
    p, h, _ = tahmin(lead_time=300, previous_cancellations=1, adr=150)
    assert not h and p.risk == "Yüksek" and p.decision == "İptal edilmesi bekleniyor"


def test_ozel_istek_riski_dusurur():
    p0, _, _ = tahmin(special_requests=0)
    p2, _, _ = tahmin(special_requests=2)
    assert p2.probability < p0.probability


def test_lead_time_riski_artirir():
    p_kisa, _, _ = tahmin(lead_time=2)
    p_uzun, _, _ = tahmin(lead_time=250)
    assert p_uzun.probability > p_kisa.probability


def test_iade_edilmez_depozito_riski_artirir():
    p_yok, _, _ = tahmin()
    p_nr, _, _ = tahmin(deposit_type="Non Refund")
    assert p_nr.probability > p_yok.probability


def test_misafirsiz_rezervasyon_hata_verir():
    p, h, _ = tahmin(adults=0, children=0, babies=0)
    assert p is None and any("misafir" in x for x in h)


def test_asiri_ucret_hata_verir():
    p, h, _ = tahmin(adr=2500)
    assert p is None and h


def test_gecersiz_kategori_hata_verir():
    b = al.build_booking(**TEMEL); b["meal"] = "Her şey dahil"
    h, _ = al.validate(b)
    assert h


def test_egitim_araligi_disi_uyari_verir():
    p, h, u = tahmin(lead_time=900)
    assert p is not None and not h and any("aralığın" in x for x in u)


def test_sifir_gece_uyari_verir():
    p, h, u = tahmin(nights=0)
    assert p is not None and any("day-use" in x for x in u)


def test_risk_kategorisi_sinirlari():
    assert al.risk_category(0.0, AYAR) == "Düşük"
    assert al.risk_category(0.2999, AYAR) == "Düşük"
    assert al.risk_category(0.30, AYAR) == "Orta"
    assert al.risk_category(0.5999, AYAR) == "Orta"
    assert al.risk_category(0.60, AYAR) == "Yüksek"
    assert al.risk_category(1.0, AYAR) == "Yüksek"


def test_formdan_uretilen_girdi_veriyle_ayni_tahmini_verir():
    # Test verisindeki rezervasyonları form alanlarından yeniden oluştur; model aynı olasılığı vermeli
    _, X_test, _, _ = pp.load_splits(Path(__file__).resolve().parents[1] / "data")
    ornek = X_test.sample(200, random_state=1)
    satirlar = []
    for _, r in ornek.iterrows():
        varis = dt.date(int(r.arrival_date_year), pp.MONTHS.index(r.arrival_date_month) + 1, int(r.arrival_date_day_of_month))
        satirlar.append(al.build_booking(
            hotel=r.hotel, arrival=varis, lead_time=r.lead_time, nights=int(r.stays_in_weekend_nights + r.stays_in_week_nights),
            adults=r.adults, children=r.children, babies=r.babies, meal=r.meal, market_segment=r.market_segment,
            distribution_channel=r.distribution_channel, customer_type=r.customer_type, deposit_type=r.deposit_type,
            reserved_room_type=r.reserved_room_type, has_agent=pd.notna(r.agent), has_company=pd.notna(r.company),
            adr=r.adr, special_requests=r.total_of_special_requests, waiting_days=r.days_in_waiting_list,
            is_repeated_guest=r.is_repeated_guest, previous_cancellations=r.previous_cancellations,
            previous_bookings_not_canceled=r.previous_bookings_not_canceled))
    form = pd.concat(satirlar, ignore_index=True)
    assert np.allclose(MODEL.predict_proba(form)[:, 1], MODEL.predict_proba(ornek)[:, 1])


def test_ne_olursa_analizi():
    b = al.build_booking(**TEMEL)
    t = al.what_if(MODEL, b)
    assert len(t) >= 4 and t["İptal olasılığı"].between(0, 100).all()
    satir = t[t["Senaryo"].str.startswith("Özel istek sayısı 1")]
    assert len(satir) == 1 and satir["Değişim (puan)"].iloc[0] < 0


def test_toplu_tahmin_ve_hatali_satir():
    df = al.example_csv()
    bozuk = df.head(2).copy(); bozuk.loc[bozuk.index[0], "adults"] = 0
    bozuk.loc[bozuk.index[0], "children"] = 0; bozuk.loc[bozuk.index[0], "babies"] = 0
    sonuc, sorunlar = al.predict_batch(MODEL, pd.concat([df, bozuk], ignore_index=True), AYAR)
    assert len(sonuc) == len(df) + 1 and len(sorunlar) == 1
    assert {"iptal_olasiligi_%", "risk", "karar", "onerilen_aksiyon"} <= set(sonuc.columns)


def test_toplu_tahmin_eksik_sutun():
    try:
        al.predict_batch(MODEL, al.example_csv().drop(columns=["adr"]), AYAR)
        assert False
    except ValueError as e:
        assert "adr" in str(e)


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_")]
    basarisiz = 0
    for ad, f in testler:
        try:
            f(); print(f"  GEÇTİ    {ad}")
        except Exception as e:  # noqa: BLE001
            basarisiz += 1; print(f"  KALDI    {ad}  → {type(e).__name__}: {e}")
    print(f"\n{len(testler) - basarisiz}/{len(testler)} test geçti.")
    sys.exit(1 if basarisiz else 0)
