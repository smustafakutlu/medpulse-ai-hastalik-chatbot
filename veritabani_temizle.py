import sqlite3

def veritabanini_sifirla():
    try:
        # Veritabanına bağlan
        baglanti = sqlite3.connect("veritabani.db")
        imlec = baglanti.cursor()
        
        # degerlendirmeler (hasta şikayetleri) tablosundaki tüm verileri sil
        imlec.execute("DELETE FROM degerlendirmeler")
        
        # ID sayaçlarını sıfırla (yeni kayıtlar tekrar 1'den başlasın)
        imlec.execute("DELETE FROM sqlite_sequence WHERE name='degerlendirmeler'")
        
        baglanti.commit()
        baglanti.close()
        print("\n✅ BAŞARILI: Veritabanındaki tüm vaka ve şikayet kayıtları tamamen silindi!")
        print("İstatistikleriniz ve hasta geçmişiniz sıfırlandı.\n")
    except Exception as e:
        print("\n❌ HATA:", e)

if __name__ == "__main__":
    onay = input("Tüm hasta şikayetlerini silmek istediğinize emin misiniz? (E/H): ")
    if onay.lower() == 'e':
        veritabanini_sifirla()
    else:
        print("İptal edildi. Hiçbir kayıt silinmedi.")
