import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# Load dataset
df = pd.read_csv('iris.csv')
print(df.head())

# Encode species column
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])  # Example: Setosa:0, Versicolor:1, Virginica:2
print("Species encoding:", dict(zip(le.classes_, le.transform(le.classes_))))

# Features and Target
x = df.drop('species', axis=1)
y = df['species']

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

# Normalize features
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Train Gaussian Naive Bayes
model = GaussianNB()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# For multiclass, calculate overall metrics (macro-averaged)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Error Rate: {error_rate:.4f}")
print(f"Precision (Macro Avg): {precision:.4f}")
print(f"Recall (Macro Avg): {recall:.4f}")

# Optional: Display scatter plot
plt.scatter(y_test, y_pred)
plt.title("True vs Predicted")
plt.xlabel("True Labels")
plt.ylabel("Predicted Labels")
plt.grid(True)
plt.show()
