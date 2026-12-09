import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import os

# Veriyi yukle
df = pd.read_csv('chatbot_veriseti.csv')

# Hastalik isimlerini sayilara ceviren sozluk (Encoder) olustur
le = LabelEncoder()
le.fit(df['hastalik'])

# Eksik olan dosyayi bert_model klasorune kaydet
output_path = os.path.join('bert_model', 'label_encoder.joblib')
joblib.dump(le, output_path)

print('--- Sozluk (label_encoder.joblib) basariyla olusturuldu! ---')
