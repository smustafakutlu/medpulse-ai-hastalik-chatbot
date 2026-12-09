import sqlite3
import random
import string
import hashlib  # <--- SHA-256 algoritması için bu siber güvenlik kütüphanesini ekledik
 
class VeritabaniYardimcisi:
    def __init__(self, db_adi="veritabani.db"):
        self.db_adi = db_adi
        self.tablolari_olustur()
 
    def baglanti_getir(self):
        return sqlite3.connect(self.db_adi)
 
    def tablolari_olustur(self):
        with self.baglanti_getir() as baglanti:
            imlec = baglanti.cursor()
            # Doktorlar Tablosu
            imlec.execute("""
                CREATE TABLE IF NOT EXISTS kullanicilar (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kullanici_adi TEXT UNIQUE NOT NULL,
                    parola TEXT NOT NULL,
                    rol TEXT DEFAULT 'doktor'
                )
            """)
            # Vakalar Tablosu
            imlec.execute("""
                CREATE TABLE IF NOT EXISTS degerlendirmeler (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kullanici TEXT DEFAULT 'Misafir',
                    soru TEXT NOT NULL,
                    cevap TEXT NOT NULL,
                    durum TEXT DEFAULT 'beklemede',
                    gercek_teshis TEXT,
                    doktor_notu TEXT,
                    takip_kodu TEXT UNIQUE,
                    aciliyet INTEGER DEFAULT 0,
                    tarih TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            baglanti.commit()
 
    # --- EKLEDİĞİMİZ GÜVENLİK YARDIMCISI ---
    def _parolayi_hashle(self, parola):
        """
        Düz metin halindeki şifreyi alır, SHA-256 algoritmasından geçirir
        ve geriye 64 karakterlik, şifresi çözülemez matematiksel bir özet (hash) döner.
        """
        return hashlib.sha256(parola.encode('utf-8')).hexdigest()
 
    def doktor_kayit(self, kullanici, parola):
        try:
            # Şifreyi veritabanına yazmadan önce SHA-256 ile özetliyoruz
            guvenli_parola = self._parolayi_hashle(parola)
           
            with self.baglanti_getir() as baglanti:
                imlec = baglanti.cursor()
                imlec.execute("INSERT INTO kullanicilar (kullanici_adi, parola) VALUES (?, ?)", (kullanici, guvenli_parola))
                baglanti.commit()
                return True
        except: return False
 
    def doktor_giris(self, kullanici, parola):
        # Giriş yapmaya çalışan doktorun şifresinin özetini alıp veritabanındakiyle kıyaslıyoruz
        guvenli_parola = self._parolayi_hashle(parola)
       
        with self.baglanti_getir() as baglanti:
            imlec = baglanti.cursor()
            imlec.execute("SELECT kullanici_adi, rol FROM kullanicilar WHERE kullanici_adi = ? AND parola = ?", (kullanici, guvenli_parola))
            return imlec.fetchone()
 
    def vaka_kaydet(self, soru, cevap, aciliyet, kullanici="Misafir"):
        kod = "MP-" + ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        with self.baglanti_getir() as baglanti:
            imlec = baglanti.cursor()
            imlec.execute("INSERT INTO degerlendirmeler (kullanici, soru, cevap, takip_kodu, aciliyet) VALUES (?, ?, ?, ?, ?)", (kullanici, soru, cevap, kod, aciliyet))
            baglanti.commit()
        return kod
 
    def vaka_getir_kodla(self, kod):
        with self.baglanti_getir() as baglanti:
            baglanti.row_factory = sqlite3.Row
            imlec = baglanti.cursor()
            imlec.execute("SELECT * FROM degerlendirmeler WHERE takip_kodu = ?", (kod.upper(),))
            return imlec.fetchone()
 
    def tum_vakalari_getir(self):
        with self.baglanti_getir() as baglanti:
            baglanti.row_factory = sqlite3.Row
            imlec = baglanti.cursor()
            imlec.execute("SELECT * FROM degerlendirmeler ORDER BY aciliyet DESC, id DESC")
            return imlec.fetchall()
 
    def vaka_guncelle(self, vaka_id, durum, gercek_teshis, doktor_notu):
        with self.baglanti_getir() as baglanti:
            imlec = baglanti.cursor()
            imlec.execute("UPDATE degerlendirmeler SET durum=?, gercek_teshis=?, doktor_notu=? WHERE id=?", (durum, gercek_teshis, doktor_notu, vaka_id))
            baglanti.commit()