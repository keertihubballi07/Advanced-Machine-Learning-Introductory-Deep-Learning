import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import tkinter as tk
from tkinter import messagebox

# ================== LOAD DATA ==================

df = pd.read_csv(r'C:\Users\Keerti\OneDrive\Desktop\Demo\Teen_Mental_Health_Dataset.csv')

# ================== FEATURES ==================

X = df[['age', 'daily_social_media_hours', 'sleep_hours',
        'stress_level', 'anxiety_level', 'addiction_level']]

y = df['depression_label']

# ================== SPLIT DATA ==================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================== TRAIN MODEL ==================

model = LogisticRegression()
model.fit(X_train, y_train)

# ================== CALCULATE ACCURACY ==================

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ================== GUI FUNCTION ==================

def predict():
    try:
        age = float(entry_age.get())
        social = float(entry_social.get())
        sleep = float(entry_sleep.get())
        stress = float(entry_stress.get())
        anxiety = float(entry_anxiety.get())
        addiction = float(entry_addiction.get())

        # Prediction
        result = model.predict([[age, social, sleep, stress, anxiety, addiction]])[0]

        # Probability (extra feature 🔥)
        prob = model.predict_proba([[age, social, sleep, stress, anxiety, addiction]])[0][1]

        if result == 1:
            output = "Depression Detected 😔"
        else:
            output = "No Depression 😊"

        messagebox.showinfo(
            "Result",
            f"{output}\n\nProbability: {prob:.2f}\nAccuracy: {accuracy:.2f}"
        )

    except:
        messagebox.showerror("Error", "Please enter valid numeric values")

# ================== GUI WINDOW ==================

root = tk.Tk()
root.title("Depression Prediction App")
root.geometry("320x320")

# Labels & Inputs
tk.Label(root, text="Age").grid(row=0, column=0)
entry_age = tk.Entry(root)
entry_age.grid(row=0, column=1)

tk.Label(root, text="Daily Social Media Hours").grid(row=1, column=0)
entry_social = tk.Entry(root)
entry_social.grid(row=1, column=1)

tk.Label(root, text="Sleep Hours").grid(row=2, column=0)
entry_sleep = tk.Entry(root)
entry_sleep.grid(row=2, column=1)

tk.Label(root, text="Stress Level (1-10)").grid(row=3, column=0)
entry_stress = tk.Entry(root)
entry_stress.grid(row=3, column=1)

tk.Label(root, text="Anxiety Level (1-10)").grid(row=4, column=0)
entry_anxiety = tk.Entry(root)
entry_anxiety.grid(row=4, column=1)

tk.Label(root, text="Addiction Level (1-10)").grid(row=5, column=0)
entry_addiction = tk.Entry(root)
entry_addiction.grid(row=5, column=1)

# Button
tk.Button(root, text="Predict", command=predict).grid(row=6, column=0, columnspan=2)

# Run
root.mainloop()