"""
Otel Rezervasyon İptal Riski – uygulama mantığı (G6).

Streamlit arayüzünden (app.py) bağımsızdır; böylece tahmin mantığı arayüz olmadan test edilebilir.
  - build_booking(): formdaki kullanıcı dostu alanları modelin ham girdi sütunlarına çevirir
  - validate():      girdileri kontrol eder (hatalar + eğitim aralığı dışı uyarıları)
  - predict():       iptal olasılığı, karar, risk kategorisi ve aksiyon
  - what_if():       "şu değişseydi risk ne olurdu?" analizi
  - predict_batch(): CSV ile toplu tahmin
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import preprocessing as pp

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "karar_destek_modeli.joblib"
SETTINGS_PATH = BASE / "models" / "karar_ayarlari.json"

# ---------------------------------------------------------------------------
# Seçenekler (eğitim verisinde görülen değerler) ve Türkçe etiketleri
# ---------------------------------------------------------------------------
OPTIONS = {
    "hotel": {"City Hotel": "Şehir oteli", "Resort Hotel": "Tatil oteli"},
    "meal": {"BB": "Oda + kahvaltı (BB)", "HB": "Yarım pansiyon (HB)", "FB": "Tam pansiyon (FB)",
             "SC": "Yemeksiz (SC)"},
    "market_segment": {"Online TA": "Online seyahat acentesi", "Offline TA/TO": "Geleneksel acente / tur operatörü",
                       "Direct": "Doğrudan (otelin kendisi)", "Corporate": "Kurumsal", "Groups": "Grup",
                       "Complementary": "Ücretsiz (ikram)", "Aviation": "Havayolu (mürettebat)"},
    "distribution_channel": {"TA/TO": "Acente / tur operatörü", "Direct": "Doğrudan", "Corporate": "Kurumsal",
                             "GDS": "Küresel dağıtım sistemi (GDS)"},
    "customer_type": {"Transient": "Bireysel", "Transient-Party": "Bireysel (başka rezervasyonla bağlantılı)",
                      "Contract": "Sözleşmeli", "Group": "Grup"},
    "deposit_type": {"No Deposit": "Depozito yok", "Refundable": "İade edilebilir depozito",
                     "Non Refund": "İade edilmez depozito"},
    "reserved_room_type": {k: f"Oda tipi {k}" for k in ["A", "B", "C", "D", "E", "F", "G", "H", "L"]},
}

# Eğitim verisindeki aralıklar: bu aralığın dışındaki değerlerde model tahmini daha az güvenilirdir
TRAIN_RANGES = {
    "lead_time": (0, 737), "adr": (0, 510), "adults": (0, 55), "children": (0, 10), "babies": (0, 10),
    "stays_in_weekend_nights": (0, 19), "stays_in_week_nights": (0, 50), "previous_cancellations": (0, 26),
    "previous_bookings_not_canceled": (0, 72), "days_in_waiting_list": (0, 391),
    "total_of_special_requests": (0, 5),
}
FIELD_TR = {
    "lead_time": "Rezervasyonun varıştan kaç gün önce yapıldığı", "adr": "Ortalama gecelik ücret",
    "adults": "Yetişkin sayısı", "children": "Çocuk sayısı", "babies": "Bebek sayısı",
    "stays_in_weekend_nights": "Hafta sonu gecesi", "stays_in_week_nights": "Hafta içi gecesi",
    "previous_cancellations": "Önceki iptal sayısı", "previous_bookings_not_canceled": "Önceki (iptal edilmemiş) konaklama sayısı",
    "days_in_waiting_list": "Bekleme listesinde geçen gün", "total_of_special_requests": "Özel istek sayısı",
}
RISK_STYLE = {"Düşük": ("🟢", "#2e7d32"), "Orta": ("🟡", "#f9a825"), "Yüksek": ("🔴", "#c62828")}


# ---------------------------------------------------------------------------
# Model ve ayarlar
# ---------------------------------------------------------------------------
def load_model():
    return joblib.load(MODEL_PATH)


def load_settings() -> dict:
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Formdan model girdisine
# ---------------------------------------------------------------------------
def split_nights(arrival: dt.date, nights: int) -> tuple[int, int]:
    """Konaklamayı veri setindeki tanıma uygun olarak hafta sonu ve hafta içi gecelerine ayırır.

    Not: Veri setindeki varış tarihleriyle karşılaştırıldığında 'hafta sonu gecesi' olarak sayılan geceler,
    takvimde Pazar ve Pazartesi'ye başlayan gecelere karşılık geliyor (test verisinden 3.000 rezervasyonda
    %100 uyum). Muhtemelen veri setindeki tarihlerde bir günlük kayma var. Model eğitimde bu kodlamayı
    gördüğü için uygulamada da aynı kural kullanılır.
    """
    weekend = sum(1 for i in range(nights) if (arrival + dt.timedelta(days=i)).weekday() in (6, 0))
    return weekend, nights - weekend


def build_booking(*, hotel: str, arrival: dt.date, lead_time: int, nights: int, adults: int, children: int,
                  babies: int, meal: str, market_segment: str, distribution_channel: str, customer_type: str,
                  deposit_type: str, reserved_room_type: str, has_agent: bool, has_company: bool, adr: float,
                  special_requests: int, waiting_days: int, is_repeated_guest: bool, previous_cancellations: int,
                  previous_bookings_not_canceled: int) -> pd.DataFrame:
    """Kullanıcı dostu form alanlarından modelin beklediği 24 ham sütunluk tek satırlık tablo üretir."""
    weekend, week = split_nights(arrival, nights)
    row = {
        "hotel": hotel, "lead_time": int(lead_time),
        "arrival_date_year": arrival.year, "arrival_date_month": pp.MONTHS[arrival.month - 1],
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": weekend, "stays_in_week_nights": week,
        "adults": int(adults), "children": int(children), "babies": int(babies), "meal": meal,
        "market_segment": market_segment, "distribution_channel": distribution_channel,
        "is_repeated_guest": int(bool(is_repeated_guest)), "previous_cancellations": int(previous_cancellations),
        "previous_bookings_not_canceled": int(previous_bookings_not_canceled),
        "reserved_room_type": reserved_room_type, "deposit_type": deposit_type,
        # Model yalnızca acente/şirket olup olmadığını kullanır; ID'nin değeri önemli değildir
        "agent": 1.0 if has_agent else np.nan, "company": 1.0 if has_company else np.nan,
        "days_in_waiting_list": int(waiting_days), "customer_type": customer_type, "adr": float(adr),
        "total_of_special_requests": int(special_requests),
    }
    return pd.DataFrame([row])[pp.RAW_INPUT_COLS]


# ---------------------------------------------------------------------------
# Doğrulama
# ---------------------------------------------------------------------------
def validate(booking: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(hatalar, uyarılar). Hata varsa tahmin yapılmaz; uyarı varsa tahmin yapılır ama kullanıcı bilgilendirilir."""
    errors, warnings = [], []
    r = booking.iloc[0]
    missing = [c for c in pp.RAW_INPUT_COLS if c not in booking.columns]
    if missing:
        return [f"Eksik alanlar: {', '.join(missing)}"], []

    if r["adults"] + r["children"] + r["babies"] <= 0:
        errors.append("En az bir misafir olmalıdır.")
    if r["adults"] == 0 and (r["children"] + r["babies"]) > 0:
        warnings.append("Yetişkin olmadan yalnızca çocuk/bebek içeren rezervasyon alışılmadık bir durumdur.")
    for c in ["lead_time", "adr", "adults", "children", "babies", "previous_cancellations",
              "previous_bookings_not_canceled", "days_in_waiting_list", "total_of_special_requests",
              "stays_in_weekend_nights", "stays_in_week_nights"]:
        if pd.isna(r[c]) or r[c] < 0:
            errors.append(f"{FIELD_TR[c]} negatif ya da boş olamaz.")
    if r["adr"] > 1000:
        errors.append("Gecelik ücret 1.000 €'dan yüksek olamaz (veri girişi hatası olabilir).")
    for col, options in OPTIONS.items():
        if r[col] not in options:
            errors.append(f"'{r[col]}' değeri {col} için geçerli bir seçenek değil.")
    if errors:
        return errors, warnings

    for c, (lo, hi) in TRAIN_RANGES.items():
        if not lo <= r[c] <= hi:
            warnings.append(f"{FIELD_TR[c]} ({r[c]:g}) modelin eğitildiği aralığın ({lo}–{hi}) dışında; "
                            "tahmin daha az güvenilir olabilir.")
    if r["stays_in_weekend_nights"] + r["stays_in_week_nights"] == 0:
        warnings.append("Gece sayısı 0: aynı gün giriş-çıkış (day-use) rezervasyonu olarak değerlendirilecek.")
    if r["adr"] == 0 and r["market_segment"] != "Complementary":
        warnings.append("Gecelik ücret 0 €; bu genellikle yalnızca ücretsiz (ikram) rezervasyonlarda görülür.")
    if r["reserved_room_type"] == "L":
        warnings.append("Oda tipi L eğitim verisinde çok nadir (6 rezervasyon); model bu bilgiyi kullanamaz.")
    return errors, warnings


# ---------------------------------------------------------------------------
# Tahmin
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    probability: float
    decision: str
    risk: str
    action: str


def risk_category(p: float, settings: dict) -> str:
    for name, (lo, hi) in settings["risk_bantlari"].items():
        if lo <= p < hi or (name == "Yüksek" and p >= lo):
            return name
    return "Yüksek"


def predict(model, booking: pd.DataFrame, settings: dict) -> Prediction:
    p = float(model.predict_proba(booking)[0, 1])
    risk = risk_category(p, settings)
    decision = "İptal edilmesi bekleniyor" if p >= settings["karar_esigi"] else "Gerçekleşmesi bekleniyor"
    return Prediction(p, decision, risk, settings["aksiyonlar"][risk])


def what_if(model, booking: pd.DataFrame) -> pd.DataFrame:
    """Rezervasyonun tek bir özelliği değişseydi iptal olasılığı ne olurdu?"""
    base = float(model.predict_proba(booking)[0, 1])
    r = booking.iloc[0]
    scenarios = []

    def add(label, **changes):
        if all(r[k] == v for k, v in changes.items()):
            return
        b = booking.copy()
        for k, v in changes.items():
            b[k] = v
        scenarios.append((label, float(model.predict_proba(b)[0, 1])))

    add(f"Özel istek sayısı {int(r['total_of_special_requests']) + 1} olsaydı",
        total_of_special_requests=min(int(r["total_of_special_requests"]) + 1, 5))
    if r["total_of_special_requests"] > 0:
        add("Hiç özel istek olmasaydı", total_of_special_requests=0)
    if r["lead_time"] > 14:
        add("Rezervasyon varıştan 7 gün önce yapılsaydı", lead_time=7)
    if r["lead_time"] < 180:
        add("Rezervasyon varıştan 180 gün önce yapılsaydı", lead_time=180)
    add("Doğrudan otelden rezervasyon yapılsaydı", market_segment="Direct", distribution_channel="Direct",
        agent=np.nan)
    add("Online acenteden rezervasyon yapılsaydı", market_segment="Online TA", distribution_channel="TA/TO", agent=1.0)
    add("Depozito alınmasaydı", deposit_type="No Deposit")
    add("İade edilmez depozito alınsaydı", deposit_type="Non Refund")
    if r["previous_cancellations"] == 0:
        add("Misafir daha önce bir kez iptal etmiş olsaydı", previous_cancellations=1)
    else:
        add("Misafirin önceki iptali olmasaydı", previous_cancellations=0)

    out = pd.DataFrame(scenarios, columns=["Senaryo", "İptal olasılığı"])
    out["Değişim (puan)"] = (out["İptal olasılığı"] - base) * 100
    out["İptal olasılığı"] = out["İptal olasılığı"] * 100
    return out.sort_values("Değişim (puan)").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Toplu tahmin
# ---------------------------------------------------------------------------
def predict_batch(model, df: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, list[str]]:
    """CSV'deki rezervasyonlar için tahmin. Geçersiz satırlar atlanır ve nedenleri raporlanır."""
    missing = [c for c in pp.RAW_INPUT_COLS if c not in df.columns]
    if missing:
        raise ValueError("CSV'de şu sütunlar eksik: " + ", ".join(missing))
    df = df.copy()
    df["meal"] = df["meal"].replace({"Undefined": "SC"})
    df["children"] = df["children"].fillna(0)
    problems, ok = [], []
    for i in range(len(df)):
        errs, _ = validate(df.iloc[[i]][pp.RAW_INPUT_COLS])
        ok.append(not errs)
        if errs:
            problems.append(f"Satır {i + 1}: " + " ".join(errs))
    ok = np.array(ok)
    out = df.loc[ok].copy()
    if len(out):
        p = model.predict_proba(out[pp.RAW_INPUT_COLS])[:, 1]
        out.insert(0, "iptal_olasiligi_%", (p * 100).round(1))
        out.insert(1, "risk", [risk_category(x, settings) for x in p])
        out.insert(2, "karar", np.where(p >= settings["karar_esigi"], "İptal edilmesi bekleniyor", "Gerçekleşmesi bekleniyor"))
        out.insert(3, "onerilen_aksiyon", [settings["aksiyonlar"][risk_category(x, settings)] for x in p])
        out = out.sort_values("iptal_olasiligi_%", ascending=False)
    return out, problems


def example_csv() -> pd.DataFrame:
    """Toplu analiz için örnek dosya (test verisinden 50 rezervasyon, hedef sütun olmadan)."""
    path = BASE / "data" / "ornek_rezervasyonlar.csv"
    return pd.read_csv(path)
