import joblib

print("Label Encoder (joblib) dosyası okunuyor...\n" + "="*40)

# Dosyayı yükle
le = joblib.load("bert_model/label_encoder.joblib")

# İçindeki hastalık listesini yazdır
print(f"Toplam Hastalık Sayısı: {len(le.classes_)}\n")
for index, hastalik in enumerate(le.classes_):
    print(f"{index + 1}. {hastalik}")
