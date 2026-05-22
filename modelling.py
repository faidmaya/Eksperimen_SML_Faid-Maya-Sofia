import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

X_train = pd.read_csv('preprocessing/data_preprocessing/X_train.csv')
X_test = pd.read_csv('preprocessing/data_preprocessing/X_test.csv')
y_train = pd.read_csv('preprocessing/data_preprocessing/y_train.csv').values.ravel()
y_test = pd.read_csv('preprocessing/data_preprocessing/y_test.csv').values.ravel()

mlflow.sklearn.autolog()

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("test_accuracy", accuracy)
    
    # Buat confusion matrix dan log sebagai artifact
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    mlflow.log_artifact('confusion_matrix.png')
    
    print(f"✅ Akurasi: {accuracy:.4f}")
    print("✅ Artifact confusion_matrix.png berhasil di-log.")
