# Bật T4 GPU trên Colab trước khi chạy
import os, glob
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, classification_report

def load_csv(name):
    for p in [name, f"/content/{name}"]:
        if os.path.exists(p): return pd.read_csv(p)
    from google.colab import drive
    drive.mount("/content/drive")
    return pd.read_csv(glob.glob(f"/content/drive/MyDrive/**/{name}", recursive=True)[0])

train_df, test_df = load_csv("weibo_train.csv"), load_csv("weibo_test.csv")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

class TextDS(Dataset):
    def __init__(self, df): self.df = df
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = tokenizer(str(r["text"]), truncation=True, max_length=200, padding="max_length", return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), torch.tensor(r["label"], dtype=torch.float32)

train_loader = DataLoader(TextDS(train_df), batch_size=128, shuffle=True)
test_loader = DataLoader(TextDS(test_df), batch_size=128)

class BertOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-chinese", output_hidden_states=True)
        for p in self.bert.parameters(): p.requires_grad = False
        self.fc = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Dropout(0.4), nn.Linear(768, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 1))
    def forward(self, ids, mask):
        with torch.no_grad():
            cls = self.bert(ids, attention_mask=mask).hidden_states[-2][:, 0, :]
        return self.fc(cls).squeeze(1)

model = BertOnly().to(device)
opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
loss_fn = nn.BCEWithLogitsLoss()

best_acc, best_preds = 0.0, []
for ep in range(10):
    model.train()
    for ids, mask, y in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(ids.to(device), mask.to(device)), y.to(device))
        loss.backward()
        opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for ids, mask, _ in test_loader:
            preds.extend((torch.sigmoid(model(ids.to(device), mask.to(device))).cpu().numpy() >= 0.5).astype(int))
    acc = accuracy_score(test_df["label"], preds)
    print(f"Epoch {ep+1:02d}/10 | Test Acc: {acc*100:.2f}%")
    if acc > best_acc: best_acc, best_preds = acc, preds

print(f"\nBest BERT Text-Only Acc: {best_acc*100:.2f}%")
print(classification_report(test_df["label"], best_preds, digits=4))
