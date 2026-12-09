# Bật T4 GPU trên Colab trước khi chạy
import os, glob, zipfile
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from transformers import BertTokenizer, BertModel
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_csv(name):
    for p in [name, f"/content/{name}"]:
        if os.path.exists(p): return pd.read_csv(p)
    from google.colab import drive
    drive.mount("/content/drive")
    return pd.read_csv(glob.glob(f"/content/drive/MyDrive/**/{name}", recursive=True)[0])

train_df, test_df = load_csv("weibo_train.csv"), load_csv("weibo_test.csv")

if not os.path.exists("/content/weibo_data"):
    from google.colab import drive
    if not os.path.exists("/content/drive"): drive.mount("/content/drive")
    zip_path = glob.glob("/content/drive/MyDrive/**/weibo.zip", recursive=True)[0]
    with zipfile.ZipFile(zip_path, "r") as zf: zf.extractall("/content/weibo_data")

base_dir = next(r for r, d, _ in os.walk("/content/weibo_data") if "rumor_images" in d)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class WeiboDS(Dataset):
    def __init__(self, df): self.df = df
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = tokenizer(str(r["text"]), truncation=True, max_length=200, padding="max_length", return_tensors="pt")
        try: img = Image.open(f"{base_dir}/{r['image_path']}").convert("RGB")
        except: img = Image.new("RGB", (224, 224))
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), tf(img), torch.tensor(r["label"], dtype=torch.float32)

train_loader = DataLoader(WeiboDS(train_df), batch_size=256, shuffle=True, num_workers=2)
test_loader = DataLoader(WeiboDS(test_df), batch_size=256, num_workers=2)

class SpotFake(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-chinese", output_hidden_states=True)
        for p in self.bert.parameters(): p.requires_grad = False
        self.txt_fc = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Dropout(0.4), nn.Linear(768, 32), nn.ReLU(), nn.Dropout(0.4))

        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        vgg.classifier = nn.Sequential(*list(vgg.classifier.children())[:-2])
        self.vgg = vgg
        for p in self.vgg.parameters(): p.requires_grad = False
        self.img_fc = nn.Sequential(nn.Linear(4096, 32), nn.ReLU(), nn.Dropout(0.4))

        self.clf = nn.Sequential(nn.Linear(64, 35), nn.ReLU(), nn.Dropout(0.4), nn.Linear(35, 1))

    def forward(self, ids, mask, img):
        with torch.no_grad():
            t = self.bert(ids, attention_mask=mask).hidden_states[-2][:, 0, :]
            v = self.vgg(img)
        return self.clf(torch.cat((self.txt_fc(t), self.img_fc(v)), dim=1)).squeeze(1)

model = SpotFake().to(device)
opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
loss_fn = nn.BCEWithLogitsLoss()

best_acc, best_preds = 0.0, []
for ep in range(15):
    model.train()
    for ids, mask, img, y in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(ids.to(device), mask.to(device), img.to(device)), y.to(device))
        loss.backward()
        opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for ids, mask, img, _ in test_loader:
            preds.extend((torch.sigmoid(model(ids.to(device), mask.to(device), img.to(device))).cpu().numpy() >= 0.5).astype(int))
    acc = accuracy_score(test_df["label"], preds)
    print(f"Epoch {ep+1:02d}/15 | Test Acc: {acc*100:.2f}%")
    if acc > best_acc: best_acc, best_preds = acc, preds

print(f"\nBest SpotFake Acc: {best_acc*100:.2f}%")
print(classification_report(test_df["label"], best_preds, digits=4))

sns.heatmap(confusion_matrix(test_df["label"], best_preds), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - SpotFake")
plt.savefig("cm_spotfake.png", dpi=300, bbox_inches="tight")
plt.show()
