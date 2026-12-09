import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import os

# Veriyi yukle
try:
    df = pd.read_csv('chatbot_veriseti.csv')
    num_labels = len(df['hastalik'].unique())
except:
    num_labels = 3 # Veriseti bulunamazsa varsayilan

# Modeli hazirla
model_name = "dbmdz/distilbert-base-turkish-cased"
tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# Klasoru olustur ve kaydet
if not os.path.exists('bert_model'):
    os.makedirs('bert_model')

model.save_pretrained('bert_model')
tokenizer.save_pretrained('bert_model')

print('--- Basarili: bert_model klasoru olusturuldu! ---')
