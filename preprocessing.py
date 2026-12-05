"""
Otel Rezervasyon İptal Tahmini – ortak ön işleme modülü (G2).

G3 (modeller), G4 (optimizasyon) ve Streamlit uygulaması bu dosyayı kullanır.
Böylece eğitimde ve uygulamada birebir aynı işlemler yapılır.

Akış:
    df_ham  --clean_data-->  df_temiz  --split_data-->  X_train, X_test, y_train, y_test
    Model = Pipeline([("ozellik", FunctionTransformer(add_features)),
                      ("onisleme", ColumnTransformer(...)),
                      ("model", <sınıflandırıcı>)])
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "is_canceled"

# ---------------------------------------------------------------------------
# G1 sütun kararları
# ---------------------------------------------------------------------------
# Doğrudan silinen 8 sütun (sızıntı veya gereksiz)
DROP_COLS = [
    "reservation_status",          # kesin sızıntı: hedefin kendisi
    "reservation_status_date",     # kesin sızıntı: iptal/çıkış tarihi
    "assigned_room_type",          # sızıntı: oda varışta atanıyor
    "booking_changes",             # sızıntı şüphesi: varışa kadar birikiyor
    "required_car_parking_spaces", # sızıntı şüphesi: otopark isteyenlerde iptal %0
    "country",                     # sızıntı şüphesi (PRT örüntüsü) + 177 kategori
    "arrival_date_week_number",    # ay bilgisini tekrarlıyor
    "arrival_date_year",           # modele girmiyor (yalnızca varış tarihini kurmak için okunur)
]
# Önce yeni özelliğe dönüştürülüp sonra ham hali modele verilmeyen sütunlar
TRANSFORM_COLS = ["agent", "company", "arrival_date_day_of_month"]

# Modele giren ham girdiler (kullanıcının / Streamlit'in vermesi gereken alanlar)
# Not: arrival_date_year yalnızca haftanın gününü hesaplamak için okunur.
RAW_INPUT_COLS = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "meal",
    "market_segment", "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "deposit_type", "agent", "company",
    "days_in_waiting_list", "customer_type", "adr", "total_of_special_requests",
]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Özellik mühendisliği sonrası modelin gördüğü sütunlar
CAT_FEATURES = ["hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
                "reserved_room_type", "deposit_type", "customer_type"]
# Sağa çok çarpık sayısal değişkenler: log(1+x) + ölçekleme
SKEWED_FEATURES = ["lead_time", "days_in_waiting_list", "previous_cancellations",
                   "previous_bookings_not_canceled"]
NUM_FEATURES = ["stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
                "adr", "total_of_special_requests", "toplam_gece", "toplam_misafir", "adr_kisi_basi"]
BIN_FEATURES = ["is_repeated_guest", "cocuklu_mu", "acente_var_mi", "sirket_var_mi",
                "varis_hafta_sonu_mu"]
MODEL_FEATURES = CAT_FEATURES + SKEWED_FEATURES + NUM_FEATURES + BIN_FEATURES


# ---------------------------------------------------------------------------
# 1) Temizlik – satır bazlı kurallar, istatistik öğrenmez → bölmeden önce güvenli
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame, drop_duplicates: bool = True, verbose: bool = False):
    """Hatalı kayıtları siler, basit düzeltmeleri yapar, tekrar eden kayıtları atar.

    Dönüş: (temiz_df, rapor) – rapor her adımda kaç satır silindiğini içerir.
    """
    df = df.copy()
    rapor = [("Başlangıç", len(df), 0)]

    def adim(ad, maske):
        nonlocal df
        n = int(maske.sum())
        df = df.loc[~maske]
        rapor.append((ad, len(df), n))

    # Basit düzeltmeler (satır silmez)
    df["children"] = df["children"].fillna(0).astype(int)
    df["meal"] = df["meal"].replace({"Undefined": "SC"})

    toplam_misafir = df["adults"] + df["children"] + df["babies"]
    adim("Misafir sayısı 0", toplam_misafir == 0)
    adim("Negatif adr", df["adr"] < 0)
    adim("Uç adr (> 1000 €)", df["adr"] > 1000)
    adim("market_segment = Undefined", df["market_segment"] == "Undefined")
    adim("distribution_channel = Undefined", df["distribution_channel"] == "Undefined")

    # Sızıntılı / gereksiz sütunlar silinir (hedef + ham girdiler kalır)
    df = df[RAW_INPUT_COLS + [TARGET]]

    if drop_duplicates:
        # Tekrar, modelin GÖRDÜĞÜ özellikler + hedef üzerinden tanımlanır.
        gorunen = add_features(df)[MODEL_FEATURES].assign(**{TARGET: df[TARGET].values})
        adim("Tekrar eden kayıtlar", gorunen.duplicated().values)

    df = df.reset_index(drop=True)
    rapor = pd.DataFrame(rapor, columns=["adım", "kalan_satır", "silinen"])
    if verbose:
        print(rapor.to_string(index=False))
    return df, rapor


# ---------------------------------------------------------------------------
# 2) Özellik mühendisliği – satır bazlı; pipeline'ın ilk adımı olarak çalışır
# ---------------------------------------------------------------------------
def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Ham girdilerden yeni özellikler üretir ve modelin kullanacağı sütunları döndürür."""
    X = X.copy()
    children = X["children"].fillna(0)

    X["toplam_gece"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    X["toplam_misafir"] = X["adults"] + children + X["babies"]
    X["adr_kisi_basi"] = np.where(X["toplam_misafir"] > 0, X["adr"] / X["toplam_misafir"].clip(lower=1), 0.0)
    X["cocuklu_mu"] = ((children + X["babies"]) > 0).astype(int)
    X["acente_var_mi"] = X["agent"].notna().astype(int)
    X["sirket_var_mi"] = X["company"].notna().astype(int)

    ay_no = X["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    tarih = pd.to_datetime(dict(year=X["arrival_date_year"], month=ay_no,
                                day=X["arrival_date_day_of_month"]), errors="coerce")
    X["varis_hafta_sonu_mu"] = (tarih.dt.dayofweek >= 4).astype(int)  # Cuma, Cumartesi, Pazar varışları

    return X[MODEL_FEATURES]


# ---------------------------------------------------------------------------
# 3) Kodlama + ölçekleme – istatistik ÖĞRENİR → yalnızca eğitim verisine fit edilir
# ---------------------------------------------------------------------------
def build_preprocessor(scale: bool = True) -> Pipeline:
    """Özellik üretimi + kodlama/ölçekleme pipeline'ı.

    scale=False: ağaç tabanlı modeller için ölçekleme yapılmaz (sonuç değişmez, sadece daha sade).
    """
    if scale:
        skewed = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("olcek", StandardScaler())])
        num = StandardScaler()
    else:
        skewed = "passthrough"
        num = "passthrough"

    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)

    ct = ColumnTransformer(
        [("kategorik", cat, CAT_FEATURES),
         ("carpik_sayisal", skewed, SKEWED_FEATURES),
         ("sayisal", num, NUM_FEATURES),
         ("ikili", "passthrough", BIN_FEATURES)],
        verbose_feature_names_out=False,
    )
    return Pipeline([("ozellik", FunctionTransformer(add_features, feature_names_out=_model_feature_names)),
                     ("donusum", ct)])


def _model_feature_names(transformer, input_features):
    # Modül düzeyinde tanımlı (lambda değil) → pipeline joblib ile kaydedilebilir
    return np.asarray(MODEL_FEATURES, dtype=object)


# ---------------------------------------------------------------------------
# 4) Bölme
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2):
    X = df[RAW_INPUT_COLS]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def load_splits(data_dir: str = "data"):
    """G2'de kaydedilen eğitim/test setlerini yükler (G3, G4 bunu kullanır)."""
    from pathlib import Path
    d = Path(data_dir)
    tr = pd.read_csv(d / "train.csv")
    te = pd.read_csv(d / "test.csv")
    return tr[RAW_INPUT_COLS], te[RAW_INPUT_COLS], tr[TARGET], te[TARGET]
