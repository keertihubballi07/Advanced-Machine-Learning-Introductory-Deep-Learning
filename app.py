from flask import Flask, render_template, request, redirect, session
import sqlite3
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)
app.secret_key = "secret123"

# ================= DATABASE =================

def create_table():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS users (username TEXT, password TEXT)')
    conn.commit()
    conn.close()

create_table()

# ================= ML MODEL =================

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

X = df[['age', 'daily_social_media_hours', 'sleep_hours',
        'stress_level', 'anxiety_level', 'addiction_level']]
y = df['depression_label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ================= ROUTES =================

@app.route('/')
def login():
    return render_template('login.html')

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/register_user', methods=['POST'])
def register_user():
    username = request.form['username']
    password = request.form['password']

    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute("INSERT INTO users VALUES (?, ?)", (username, password))
    conn.commit()
    conn.close()

    return redirect('/')

@app.route('/login_user', methods=['POST'])
def login_user():
    username = request.form['username']
    password = request.form['password']

    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    user = c.fetchone()
    conn.close()

    if user:
        session['user'] = username
        return redirect('/home')
    else:
        return "Invalid Login ❌"

@app.route('/home')
def home():
    if 'user' in session:
        return render_template('index.html', accuracy=round(accuracy * 100, 2))
    return redirect('/')

@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    social = float(request.form['social'])
    sleep = float(request.form['sleep'])
    stress = float(request.form['stress'])
    anxiety = float(request.form['anxiety'])
    addiction = float(request.form['addiction'])

    features = [[age, social, sleep, stress, anxiety, addiction]]

    result = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]

    if result == 1:
        output = "Depression Detected 😔"
    else:
        output = "No Depression 😊"

    return render_template('index.html',
                           prediction_text=output,
                           probability=round(prob, 2),
                           accuracy=round(accuracy * 100, 2))

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/')

# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True)