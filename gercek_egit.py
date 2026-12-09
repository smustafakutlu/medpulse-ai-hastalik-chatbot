import pandas as pd
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 1. Veriyi hazirla
df = pd.read_csv('chatbot_veriseti.csv', sep=None, engine='python')
target_col = [c for c in df.columns if 'hastal' in c.lower()][0]
text_col = df.columns[0]

le = LabelEncoder()
df['labels'] = le.fit_transform(df[target_col])
texts = df[text_col].astype(str).tolist()
labels = df['labels'].tolist()

# 2. Tokenizer ve Model hazirla
model_name = "dbmdz/distilbert-base-turkish-cased"
tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=len(le.classes_))

# 3. Veriyi formatla
encodings = tokenizer(texts, truncation=True, padding=True)
class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self): return len(self.labels)

# 4. EGITIM (Ders Calisma)
args = TrainingArguments(output_dir='./res', num_train_epochs=20, per_device_train_batch_size=4, save_strategy="no")
trainer = Trainer(model=model, args=args, train_dataset=ChatDataset(encodings, labels))

print("--- EGITIM BASLIYOR (Bu 1-2 dakika surebilir) ---")
trainer.train()

# 5. Kaydet
model.save_pretrained('bert_model')
tokenizer.save_pretrained('bert_model')
joblib.dump(le, os.path.join('bert_model', 'label_encoder.joblib'))
print("--- EGITIM BITTI! Artik zeki bir modelin var. ---")
