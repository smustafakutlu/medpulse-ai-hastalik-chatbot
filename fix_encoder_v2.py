import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import os

# Veriyi yukle
try:
    # Virgül veya Noktalı Virgül kontrolü yaparak yükle
    df = pd.read_csv('chatbot_veriseti.csv', sep=None, engine='python')
    print("Dosyadaki basliklar sunlar:", df.columns.tolist())
    
    # 'hastalik' kelimesine en benzeyen sutunu bul (buyuk/kucuk harf duyarsiz)
    target_col = None
    for col in df.columns:
        if 'hastal' in col.lower():
            target_col = col
            break
            
    if target_col:
        print(f"Buldum! Aranan sutun: {target_col}")
        le = LabelEncoder()
        le.fit(df[target_col])
        
        output_path = os.path.join('bert_model', 'label_encoder.joblib')
        joblib.dump(le, output_path)
        print('--- Basarili: Sozluk (label_encoder.joblib) olusturuldu! ---')
    else:
        print("HATA: Dosyada 'hastalik' ile ilgili bir baslik bulunamadi.")
except Exception as e:
    print(f"Bir hata olustu: {e}")
