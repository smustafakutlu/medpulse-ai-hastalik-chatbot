# Hastalık Belirti Tahmin Sistemi

Bu proje, kullanıcıların belirttiği sağlık semptomlarına göre olası hastalıkları tahmin eden ve önerilerde bulunan bir yapay zeka destekli web uygulamasıdır. Uygulama, doğal dil işleme (NLP) tabanlı bir sınıflandırma modeli (BERT) ile çalışmakta olup Flask çatısı altında geliştirilmiştir.

## Özellikler

- BERT modeliyle hastalık sınıflandırması
- Flask tabanlı web arayüzü
- Kullanıcı ve doktor giriş sistemi
- Belirtilere göre tahmin ve öneri üretimi
- Tahmin sonrası doğru/yanlış değerlendirme özelliği
- Doktorların yaptığı değerlendirmeleri listeleme
- Sadece ilgili doktora özel silme butonu
- SQLite veritabanı ile kullanıcı ve değerlendirme yönetimi

## Kullanılan Teknolojiler

- Python 3
- Flask
- HuggingFace Transformers (BERT)
- scikit-learn
- pandas
- joblib
- SQLite
- HTML, CSS, Bootstrap 5

## Kurulum

1. Depoyu klonlayın:
    ```bash
    git clone https://github.com/Ahmetbaran4/hastalik-chatbot.git
    cd hastalik-chatbot
    ```

2. Gereksinimleri yükleyin:
    ```bash
    pip install -r requirements.txt
    ```

3. Uygulamayı başlatın:
    ```bash
    python app.py
    ```

4. Tarayıcınızda şu adrese gidin:
    ```
    http://127.0.0.1:5000
    ```

## Proje Yapısı

- `app.py` : Ana uygulama dosyası
- `veritabani.py` : Veritabanı işlemleri ve yardımcı fonksiyonlar
- `templates/` : HTML tabanlı arayüz sayfaları
- `static/` : Stil dosyaları ve görseller
- `bert_model/` : Eğitilmiş BERT modeli (yerel klasör)
- `chatbot_veriseti.csv` : Belirti-hastalık-öneri verisi
- `requirements.txt` : Proje bağımlılıkları

## Notlar

- Model klasörü (`bert_model/`) `.gitignore` dosyasına dahil edilmiştir.
- Veritabanı dosyası (`veritabani.db`) da versiyon kontrolüne alınmamıştır.
- Kullanıcı kayıt/giriş sistemi basit düzeyde uygulanmıştır. Üretim ortamı için şifre hashleme önerilir.

## Geliştirici

Bu proje Ahmet Baran tarafından geliştirilmiştir.  
Amacı, sağlık alanında yapay zeka tabanlı çözümler geliştirmek isteyen geliştiricilere yol göstermektir.

