from flask import Flask, render_template, request, session, redirect, url_for
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch, joblib, os, pandas as pd
from veritabani import VeritabaniYardimcisi
from datetime import datetime

app = Flask(__name__)
app.secret_key = "medpulse_ultra_premium_2026"
db = VeritabaniYardimcisi()

# --- AYARLAR ---
GIZLI_DOKTOR_KODU = "ANKARA2026"
KRITIK_SEMPTOMLAR = ["nefes", "gögüs", "göğüs", "kalp", "kanama", "bilinç", "bayılma", "şiddetli", "morarma", "felç", "kriz"]
RISK_KELIMELERI = {
    "Solunum": ["nefes", "hırıltı", "bogul", "boğul", "morarma"],
    "Kalp / Göğüs": ["gögüs", "göğüs", "kalp", "çarpıntı", "baski", "baskı"],
    "Nörolojik": ["bilinç", "bayılma", "felç", "uyuşma", "konuşamama", "kriz"],
    "Kanama / Travma": ["kanama", "kırık", "travma", "düşme", "çarpma"],
    "Şiddetli Ağrı": ["şiddetli", "dayanılmaz", "çok ağrı", "ağrım çok"],
}

ORNEK_SIKAYETLER = [
    "Başım dönüyor, midem bulanıyor ve halsizim.",
    "Göğsümde baskı var, nefes almakta zorlanıyorum.",
    "Boğazım ağrıyor, ateşim var ve yutkunamıyorum.",
    "Bileğimi burktum, üstüne basınca çok ağrıyor.",
]

# 🔥 YAPAY ZEKANIN ÜRETTİĞİ HASTALIK ADINA GÖRE DİNAMİK POLİKLİNİK BULAN MOTOR
def poliklinik_bul(hastalik_adi):
    h = hastalik_adi.lower()
    
    # 1. Cildiye (Dermatoloji)
    if any(k in h for k in ["akne", "sivilce", "egzama", "mantar", "kurdeşen", "uyuz", "sedef", "deri", "dermatit", "uçuk", "aft", "leke"]):
        return "Cildiye (Dermatoloji)"
    
    # 2. Göz Hastalıkları (Oftalmoloji)
    elif any(k in h for k in ["göz", "katarakt", "miyop", "hipermetrop", "astigmat", "glokom", "retina", "oftalmoloji"]):
        return "Göz Hastalıkları (Oftalmoloji)"
    
    # 3. Kulak Burun Boğaz (KBB)
    elif any(k in h for k in ["sinüzit", "faranjit", "larenjit", "kulak", "burun", "boğaz", "bademcik", "tonsilit", "otit"]):
        return "Kulak Burun Boğaz (KBB)"
    
    # 4. Kardiyoloji
    elif any(k in h for k in ["hipertansiyon", "aritmi", "kalp", "anjina", "iskemik", "damar", "çarpıntı"]):
        return "Kardiyoloji"
    
    # 5. Ortopedi ve Travmatoloji
    elif any(k in h for k in ["kırık", "burkulma", "burkul", "burktum", "çatlak", "kas spazmı", "eklem", "bağ yırtılması", "travma", "çıkık", "alçı"]):
        return "Ortopedi ve Travmatoloji"
    
    # 6. Genel Cerrahi
    elif any(k in h for k in ["apendisit", "safra", "fıtık", "tümör", "hemoroid", "kist"]):
        return "Genel Cerrahi"
    
    # 7. Nöroloji
    elif any(k in h for k in ["migren", "alzheimer", "felç", "inme", "epilepsi", "parkinson", "demans"]):
        return "Nöroloji"
    
    # 8. Psikiyatri Polikliniği
    elif any(k in h for k in ["anksiyete", "depresyon", "panik", "bipolar", "stres", "fobi"]):
        return "Psikiyatri Polikliniği"
    
    # 9. Kadın Hastalıkları ve Doğum
    elif any(k in h for k in ["hamile", "gebe", "jinekoloji", "hormonal", "adet", "yumurtalık", "rahim", "doğum"]):
        return "Kadın Hastalıkları ve Doğum"
    
    # 10. Çocuk Sağlığı ve Hastalıkları (Pediatri)
    elif any(k in h for k in ["çocuk", "pediatri", "kızamık", "suçiçeği", "kabakulak"]):
        return "Çocuk Sağlığı ve Hastalıkları (Pediatri)"
    
    # 11. Diğer tüm sistemik durumlar Dahiliye'ye
    else:
        return "Dahiliye (İç Hastalıkları)"

# Veri setini yükle ve referans sınırlarını hesapla
df = pd.read_csv("chatbot_veriseti.csv", encoding="utf-8-sig")
hastalik_referans_sayilari = df['hastalık'].value_counts().to_dict()

# Model Yükleme
MODEL_PATH = "bert_model"
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
label_encoder = joblib.load(os.path.join(MODEL_PATH, "label_encoder.joblib"))

def aciliyet_analizi(metin):
    metin_l = metin.lower()
    return 1 if any(k in metin_l for k in KRITIK_SEMPTOMLAR) else 0

def risk_etiketleri_bul(metin):
    metin_l = metin.lower()
    return [etiket for etiket, kelimeler in RISK_KELIMELERI.items() if any(k in metin_l for k in kelimeler)]

def hasta_yol_haritasi(acil, bolum, guven_orani):
    if acil:
        return [
            "112'yi arayın veya en yakın acil servise başvurun.",
            "Tek başınıza araç kullanmayın; mümkünse bir yakınınızdan destek alın.",
            "Bu ekranı takip koduyla birlikte sağlık personeline gösterebilirsiniz.",
        ]
    if guven_orani < 0.65:
        return [
            "Şikayetinizi süre, şiddet, yaş ve ek belirtilerle yeniden yazın.",
            "Belirtiler artarsa veya yeni bir kritik belirti eklenirse acile başvurun.",
            "Kesin değerlendirme için aile hekiminizden veya ilgili uzmandan randevu alın.",
        ]
    return [
        f"{bolum} için randevu planlayın.",
        "Belirtilerin başlangıç zamanı, ateş, kullanılan ilaçlar ve alerjileri not edin.",
        "Şikayet kötüleşirse veya acil belirti gelişirse acil servise başvurun.",
    ]

def vaka_ozeti_hazirla(vakalar):
    toplam = len(vakalar)
    bekleyen = len([v for v in vakalar if v["durum"] == "beklemede"])
    acil = len([v for v in vakalar if v["aciliyet"] == 1])
    onayli = len([v for v in vakalar if v["durum"] == "dogru"])
    return {
        "toplam": toplam,
        "bekleyen": bekleyen,
        "acil": acil,
        "onayli": onayli,
    }

@app.route("/", methods=["GET", "POST"])
def index():
    if "sohbet" not in session: session["sohbet"] = []
    view = request.args.get("view", "sohbet")

    tum_vakalar = db.tum_vakalari_getir()
    
    canli_istatistik = {}
    for v in tum_vakalar:
        if v['durum'] == 'dogru' and v['gercek_teshis']:
            aktif_hastalik = v['gercek_teshis']
        else:
            aktif_hastalik = v['cevap']
            
        if aktif_hastalik in canli_istatistik:
            canli_istatistik[aktif_hastalik] += 1
        else:
            canli_istatistik[aktif_hastalik] = 1

    if not canli_istatistik:
        CHART_LABELS = ["Henüz Aktif Vaka Yok"]
        CHART_DATA = [0]
    else:
        CHART_LABELS = list(canli_istatistik.keys())
        CHART_DATA = list(canli_istatistik.values())

    onaylananlar = [v for v in tum_vakalar if v['durum'] == 'dogru']
    dogruluk_orani = round((len(onaylananlar) / len(tum_vakalar)) * 100) if tum_vakalar else 100

    if request.method == "POST" and view == "sohbet":
        metin = request.form.get("mesaj", "").strip()
        if metin:
            su_an = datetime.now().strftime("%H:%M")
            session["sohbet"].append({"tip": "kullanici", "icerik": metin, "zaman": su_an})
            
            # Model Çıkarımı
            inputs = tokenizer(metin, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)[0]
                top_probs, top_indices = torch.topk(probs, k=3)
                
                tahminler = []
                for i in range(3):
                    lbl = label_encoder.inverse_transform([top_indices[i].item()])[0]
                    tahminler.append({"hastalik": lbl, "oran": round(top_probs[i].item()*100, 1), 
                                      "renk": "bg-danger" if i==0 else "bg-warning"})

                # DİNAMİK VAKA REFERANS SİMÜLASYONU
                en_iyi_hastalik = tahminler[0]["hastalik"]
                guven_orani = tahminler[0]["oran"] / 100
                
                # 🔥 EĞER GÜVEN ORANI %65'İN ALTINDAYSA (İLGİSİZ METİN GİRİLMİŞSE)
                if guven_orani < 0.65:
                    en_iyi_hastalik = "Tespit Edilemedi"
                    oneri = "Girdiğiniz metinden bir sağlık sorunu tespit edilemedi. Lütfen tıbbi belirtilerinizi daha detaylı yazınız (Örn: Başım dönüyor ve midem bulanıyor)."
                    bolum = "-"
                    acil = aciliyet_analizi(metin)
                    risk_etiketleri = risk_etiketleri_bul(metin)
                    ref_sayisi = 0
                    ref_yuzde = 0
                    tahminler = [{"hastalik": "Tespit Edilemedi", "oran": 0, "renk": "bg-secondary"}]
                else:
                    toplam_vaka = hastalik_referans_sayilari.get(en_iyi_hastalik, 0)
                    
                    ref_sayisi = int(toplam_vaka * (0.7 + (guven_orani * 0.3)))
                    ref_yuzde = int((ref_sayisi / toplam_vaka) * 100) if toplam_vaka > 0 else 0

                    try:
                        oneri = df[df["hastalık"] == en_iyi_hastalik]["öneri"].unique()[0]
                    except:
                        oneri = "Belirtileriniz için lütfen en yakın uzman hekime başvurun."

                    acil = aciliyet_analizi(metin)
                    risk_etiketleri = risk_etiketleri_bul(metin)
                    
                    # 🔥 ESKİYE DÖNÜŞ: Poliklinik sadece ve sadece YZ'nin ürettiği 'en_iyi_hastalik' etiketine göre seçiliyor.
                    bolum = poliklinik_bul(en_iyi_hastalik)
                
                
                tkod = db.vaka_kaydet(metin, en_iyi_hastalik, acil, session.get("kullanici", "Misafir"))
                
                session["sohbet"].append({
                    "tip": "bot", "tahminler": tahminler, "oneri": oneri, 
                    "onerilen_bolum": bolum, "takip_kodu": tkod, "aciliyet": acil,
                    "referans_sayisi": ref_sayisi, "referans_yuzde": ref_yuzde,
                    "risk_etiketleri": risk_etiketleri,
                    "guven_seviyesi": "Yüksek" if guven_orani >= 0.80 else "Orta" if guven_orani >= 0.65 else "Düşük",
                    "yol_haritasi": hasta_yol_haritasi(acil, bolum, guven_orani),
                    "zaman": su_an
                })
            session.modified = True
            return redirect(url_for("index", view="sohbet"))

    return render_template("index.html", view=view, veriler=tum_vakalar, 
                           sohbet=session.get("sohbet"), chart_labels=CHART_LABELS,
                           chart_data=CHART_DATA, dogruluk_orani=dogruluk_orani,
                           ozet=vaka_ozeti_hazirla(tum_vakalar),
                           ornek_sikayetler=ORNEK_SIKAYETLER)

@app.route("/onayla", methods=["POST"])
def onayla():
    db.vaka_guncelle(request.form.get("vaka_id"), "dogru", 
                     request.form.get("gercek_teshis"), request.form.get("doktor_notu"))
    return redirect(url_for("index", view="incelemeler"))

@app.route("/sorgula", methods=["POST"])
def sorgula():
    kod = request.form.get("takip_kod", "").strip().upper()
    vaka = db.vaka_getir_kodla(kod)
    return render_template("sorgu_sonuc.html", vaka=vaka) if vaka else "<h3>Vaka bulunamadı.</h3>"

@app.route("/doktor_giris", methods=["GET", "POST"])
def giris():
    if request.method == "POST":
        s = db.doktor_giris(request.form.get("kullanici"), request.form.get("parola"))
        if s:
            session["kullanici"], session["rol"] = s[0], s[1]
            return redirect(url_for("index", view="incelemeler"))
    return render_template("doktor_auth.html", mod="giris")

@app.route("/doktor_kayit", methods=["GET", "POST"])
def kayit():
    if request.method == "POST":
        if request.form.get("davet_kodu") == GIZLI_DOKTOR_KODU:
            db.doktor_kayit(request.form.get("kullanici"), request.form.get("parola"))
            return redirect(url_for("giris"))
    return render_template("doktor_auth.html", mod="kayit")

@app.route("/cikis")
def cikis():
    session.clear()
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
