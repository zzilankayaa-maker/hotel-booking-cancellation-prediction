"""
Otel Rezervasyon İptal Riski Analizi – Streamlit uygulaması (G6)

Çalıştırma:  streamlit run app.py
"""
import datetime as dt

import pandas as pd
import streamlit as st

import app_logic as al

st.set_page_config(page_title="Otel Rezervasyon İptal Riski", page_icon="🏨", layout="wide")


@st.cache_resource(show_spinner="Model yükleniyor...")
def kaynaklar():
    return al.load_model(), al.load_settings()


model, ayar = kaynaklar()
genel_oran = ayar["genel_iptal_orani"]
label = lambda alan: (lambda k: al.OPTIONS[alan][k])   # noqa: E731  (seçeneklerin Türkçe gösterimi)

# --------------------------------------------------------------------------- kenar çubuğu
with st.sidebar:
    st.header("🏨 Hakkında")
    st.write("Bu uygulama, bir otel rezervasyonunun **iptal edilme olasılığını** rezervasyon anındaki "
             "bilgilerle tahmin eder ve rezervasyonu risk grubuna ayırır.")
    st.markdown(f"**Model:** {ayar['model']}")
    tp = ayar["test_performansi"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{tp['ROC-AUC']:.3f}")
    c2.metric("F1-Score", f"{tp['F1-Score']:.3f}")
    c1.metric("Recall", f"{tp['Recall']:.2f}")
    c2.metric("Precision", f"{tp['Precision']:.2f}")
    st.caption(f"Bağımsız test verisi (16.495 rezervasyon), karar eşiği %{ayar['karar_esigi'] * 100:.0f}.")
    st.divider()
    st.markdown("**Risk grupları**")
    for ad, (lo, hi) in ayar["risk_bantlari"].items():
        simge = al.RISK_STYLE[ad][0]
        bt = ayar["risk_bandi_test"][ad]
        st.markdown(f"{simge} **{ad}** (%{lo * 100:.0f}–%{hi * 100:.0f}): test verisindeki payı "
                    f"%{bt['rezervasyon_payi']:.0f}, gerçek iptal oranı %{bt['gercek_iptal_orani']:.0f}")
    st.divider()
    st.caption("Veri: Antonio, Almeida ve Nunes (2019), *Hotel Booking Demand Datasets*, Data in Brief 22. "
               "Portekiz'deki iki otelin 2015–2017 rezervasyonları.")

st.title("🏨 Otel Rezervasyon İptal Riski Analizi")
st.caption("Makine Öğrenmesi Yöntemleri ile Otel Rezervasyon İptallerinin Tahmini ve Karar Destek Sistemi")

sekme1, sekme2, sekme3 = st.tabs(["📝 Tek rezervasyon", "📂 Toplu analiz (CSV)", "ℹ️ Model hakkında"])

# --------------------------------------------------------------------------- 1) tek rezervasyon
with sekme1:
    with st.form("rezervasyon"):
        st.subheader("Rezervasyon bilgileri")
        a, b, c = st.columns(3)
        with a:
            st.markdown("**🏨 Otel ve tarih**")
            hotel = st.selectbox("Otel türü", list(al.OPTIONS["hotel"]), format_func=label("hotel"))
            varis = st.date_input("Varış tarihi", value=dt.date.today() + dt.timedelta(days=60), format="DD.MM.YYYY")
            lead_time = st.number_input("Rezervasyon varıştan kaç gün önce yapıldı?", 0, 1000, 60, step=1,
                                        help="Rezervasyon tarihi ile varış tarihi arasındaki gün sayısı (lead time).")
            geceler = st.number_input("Gece sayısı", 0, 60, 3, step=1)
            bekleme = st.number_input("Bekleme listesinde geçen gün", 0, 500, 0, step=1)
        with b:
            st.markdown("**👥 Misafirler ve konaklama**")
            yetiskin = st.number_input("Yetişkin", 0, 60, 2, step=1)
            cocuk = st.number_input("Çocuk", 0, 10, 0, step=1)
            bebek = st.number_input("Bebek", 0, 10, 0, step=1)
            meal = st.selectbox("Pansiyon tipi", list(al.OPTIONS["meal"]), format_func=label("meal"))
            oda = st.selectbox("Rezerve edilen oda tipi", list(al.OPTIONS["reserved_room_type"]),
                               format_func=label("reserved_room_type"))
            adr = st.number_input("Ortalama gecelik ücret (€)", 0.0, 1000.0, 110.0, step=5.0)
            istek = st.number_input("Özel istek sayısı", 0, 10, 0, step=1,
                                    help="Yüksek kat, bebek yatağı, belirli bir yatak tipi gibi istekler.")
        with c:
            st.markdown("**🧾 Satış ve ödeme**")
            segment = st.selectbox("Rezervasyon kaynağı (pazar segmenti)", list(al.OPTIONS["market_segment"]),
                                   format_func=label("market_segment"))
            kanal = st.selectbox("Dağıtım kanalı", list(al.OPTIONS["distribution_channel"]),
                                 format_func=label("distribution_channel"))
            musteri = st.selectbox("Müşteri tipi", list(al.OPTIONS["customer_type"]), format_func=label("customer_type"))
            depozito = st.selectbox("Depozito türü", list(al.OPTIONS["deposit_type"]), format_func=label("deposit_type"))
            acente = st.checkbox("Seyahat acentesi aracılığıyla", value=True)
            sirket = st.checkbox("Bir şirket adına / şirket ödüyor", value=False)
            st.markdown("**🔁 Misafir geçmişi**")
            sadik = st.checkbox("Daha önce bu otelde konaklamış")
            onceki_iptal = st.number_input("Önceki iptal sayısı", 0, 30, 0, step=1)
            onceki_konaklama = st.number_input("Önceki (iptal edilmemiş) rezervasyon sayısı", 0, 80, 0, step=1)
        gonder = st.form_submit_button("🔍 İptal riskini hesapla", type="primary")

    if gonder:
        rez = al.build_booking(
            hotel=hotel, arrival=varis, lead_time=lead_time, nights=geceler, adults=yetiskin, children=cocuk,
            babies=bebek, meal=meal, market_segment=segment, distribution_channel=kanal, customer_type=musteri,
            deposit_type=depozito, reserved_room_type=oda, has_agent=acente, has_company=sirket, adr=adr,
            special_requests=istek, waiting_days=bekleme, is_repeated_guest=sadik,
            previous_cancellations=onceki_iptal, previous_bookings_not_canceled=onceki_konaklama)
        hatalar, uyarilar = al.validate(rez)
        for h in hatalar:
            st.error(h)
        for u in uyarilar:
            st.warning(u)

        if not hatalar:
            sonuc = al.predict(model, rez, ayar)
            simge, renk = al.RISK_STYLE[sonuc.risk]
            st.divider()
            st.subheader("Sonuç")
            k1, k2, k3 = st.columns([1.2, 1, 1.6])
            k1.metric("İptal olasılığı", f"%{sonuc.probability * 100:.1f}",
                      delta=f"{sonuc.probability * 100 - genel_oran:+.1f} puan (ortalama %{genel_oran:.1f})",
                      delta_color="inverse")
            k2.markdown(f"<div style='font-size:0.9rem;color:gray'>Risk grubu</div>"
                        f"<div style='font-size:2rem;font-weight:700;color:{renk}'>{simge} {sonuc.risk}</div>",
                        unsafe_allow_html=True)
            k3.markdown(f"<div style='font-size:0.9rem;color:gray'>Model kararı (eşik %{ayar['karar_esigi'] * 100:.0f})</div>"
                        f"<div style='font-size:1.4rem;font-weight:600'>{sonuc.decision}</div>", unsafe_allow_html=True)
            st.progress(min(sonuc.probability, 1.0))
            {"Düşük": st.success, "Orta": st.warning, "Yüksek": st.error}[sonuc.risk](f"**Önerilen aksiyon:** {sonuc.action}")
            bt = ayar["risk_bandi_test"][sonuc.risk]
            st.caption(f"Test verisinde {sonuc.risk.lower()} risk grubundaki rezervasyonların gerçek iptal oranı: "
                       f"%{bt['gercek_iptal_orani']:.0f}")

            st.markdown("#### Ne değişseydi risk nasıl değişirdi?")
            st.caption("Diğer bütün bilgiler aynı kalırken yalnızca bir bilgi değiştirildiğinde modelin verdiği olasılık. "
                       "Bunlar modelin öğrendiği ilişkilerdir, neden-sonuç ilişkisi değildir.")
            ne_olursa = al.what_if(model, rez)
            st.dataframe(
                ne_olursa.style.format({"İptal olasılığı": "%{:.1f}", "Değişim (puan)": "{:+.1f}"})
                .map(lambda v: f"color: {'#2e7d32' if v < 0 else '#c62828'}", subset=["Değişim (puan)"]),
                hide_index=True)

            with st.expander("Modele giden veri"):
                st.dataframe(rez.T.rename(columns={0: "değer"}).astype(str))

# --------------------------------------------------------------------------- 2) toplu analiz
with sekme2:
    st.subheader("Birden fazla rezervasyonu analiz et")
    st.write("Rezervasyonları veri setindeki sütun adlarıyla içeren bir CSV dosyası yükleyin. "
             "Uygulama her rezervasyonun iptal olasılığını, risk grubunu ve önerilen aksiyonu hesaplar.")
    ornek = al.example_csv()
    st.download_button("⬇️ Örnek CSV dosyasını indir (50 rezervasyon)", ornek.to_csv(index=False).encode("utf-8"),
                       "ornek_rezervasyonlar.csv", "text/csv")
    dosya = st.file_uploader("CSV dosyası", type="csv")
    ornekle = st.checkbox("Ya da örnek dosyayı kullan")
    veri = pd.read_csv(dosya) if dosya is not None else (ornek if ornekle else None)

    if veri is not None:
        try:
            sonuc_t, sorunlar = al.predict_batch(model, veri, ayar)
        except ValueError as e:
            st.error(str(e))
        else:
            for s in sorunlar[:10]:
                st.warning(s)
            if len(sorunlar) > 10:
                st.warning(f"... ve {len(sorunlar) - 10} geçersiz satır daha.")
            if len(sonuc_t):
                say = sonuc_t["risk"].value_counts().reindex(["Düşük", "Orta", "Yüksek"], fill_value=0)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Analiz edilen rezervasyon", f"{len(sonuc_t):,}")
                m2.metric("🟢 Düşük risk", f"{say['Düşük']:,}")
                m3.metric("🟡 Orta risk", f"{say['Orta']:,}")
                m4.metric("🔴 Yüksek risk", f"{say['Yüksek']:,}")
                st.metric("Beklenen iptal sayısı (olasılıkların toplamı)",
                          f"{sonuc_t['iptal_olasiligi_%'].sum() / 100:.1f}")
                st.bar_chart(say.rename("rezervasyon"))
                st.dataframe(sonuc_t, hide_index=True)
                st.download_button("⬇️ Sonuçları indir", sonuc_t.to_csv(index=False).encode("utf-8"),
                                   "iptal_riski_sonuclari.csv", "text/csv")

# --------------------------------------------------------------------------- 3) model hakkında
with sekme3:
    st.subheader("Model hakkında")
    st.markdown(f"""
**Veri:** Hotel Booking Demand veri seti (Antonio, Almeida ve Nunes, 2019). Portekiz'deki bir şehir ve bir tatil
otelinin 2015–2017 rezervasyonları. Hatalı kayıtlar, sızıntılı sütunlar ve tekrar eden kayıtlar temizlendikten
sonra 82.472 rezervasyon kaldı; bunların %80'iyle model eğitildi, %20'siyle test edildi.

**Model:** Beş algoritma (Lojistik Regresyon, Karar Ağacı, Random Forest, Naive Bayes, SVM) hiperparametre
optimizasyonu sonrasında 5 katlı çapraz doğrulama ile karşılaştırıldı. En iyi sonucu **Random Forest** verdi.
Olasılıkların gerçek iptal oranlarıyla örtüşmesi için **sigmoid (Platt) kalibrasyonu** uygulandı.

**Karar eşiği:** %{ayar['karar_esigi'] * 100:.0f}. Eğitim verisinde F1-Score'u en yüksek yapan değer. Otel için bir
iptali kaçırmak, gereksiz bir hatırlatmadan daha maliyetli kabul edildi.
""")
    st.markdown("**Bağımsız test verisindeki performans**")
    st.dataframe(pd.DataFrame(ayar["test_performansi"], index=["Test"]).round(3))
    st.markdown("""
**İptal riskini en çok etkileyen bilgiler:** rezervasyonun varıştan ne kadar önce yapıldığı, özel istek sayısı,
rezervasyon kaynağı (pazar segmenti), müşteri tipi ve gecelik ücret.

**Sınırlılıklar**
- Model iki Portekiz otelinin 2015–2017 verisiyle eğitildi. Başka bir otelde kullanılmadan önce o otelin
  verisiyle yeniden eğitilmeli ve doğrulanmalıdır.
- Model yalnızca rezervasyon anındaki bilgileri kullanır; misafirin iletişim geçmişi gibi bilgiler yoktur.
- Tahminler istatistiksel ilişkilere dayanır; neden-sonuç ilişkisi göstermez.
""")
