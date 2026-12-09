import os, glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_csv(name):
    for p in [name, f"/content/{name}"]:
        if os.path.exists(p): return pd.read_csv(p)
    from google.colab import drive
    drive.mount("/content/drive")
    return pd.read_csv(glob.glob(f"/content/drive/MyDrive/**/{name}", recursive=True)[0])

train_df, test_df = load_csv("weibo_train.csv"), load_csv("weibo_test.csv")

vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=30000, sublinear_tf=True)
X_train = vec.fit_transform(train_df["text"].astype(str))
X_test = vec.transform(test_df["text"].astype(str))

model = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_train, train_df["label"])
y_pred = model.predict(X_test)

print(f"Logistic Regression Accuracy: {accuracy_score(test_df['label'], y_pred)*100:.2f}%")
print(classification_report(test_df["label"], y_pred, digits=4))

sns.heatmap(confusion_matrix(test_df["label"], y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.savefig("cm_logistic_regression.png", dpi=300, bbox_inches="tight")
plt.show()
