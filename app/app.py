import os
import json
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
import numpy as np
import tensorflow as tf
import sqlite3

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.secret_key = 'your_secret_key_here'

# Initialize database
def init_db():
    with sqlite3.connect('users.db') as conn:
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS users
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, password TEXT)''')
        conn.commit()

# Add user to database
def add_user(username, password):
    hashed_password = generate_password_hash(password)
    with sqlite3.connect('users.db') as conn:
        c = conn.cursor()
        c.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, hashed_password))
        conn.commit()

# Get user from database
def get_user(username):
    with sqlite3.connect('users.db') as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        return c.fetchone()

# Ensure the upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Preprocess the image
def preprocess_image(image_path):
    img = Image.open(image_path).resize((150, 150))
    img_array = np.array(img).reshape(1, 150, 150, 3)
    return img_array

# Load model and class indices based on detection type
def load_model_and_indices(detection_type):
    model_map = {
        "brain": ("brain_tumor_detection_model.h5", "class_indices1.json"),
        "kidney": ("kidney_tumor_detection_model.h5", "class_indices2.json"),
        "liver": ("liver_tumor_detection_model.h5", "class_indices3.json"),
        "skin": ("skin_tumor_detection_model.h5", "class_indices4.json"),
    }
    model_file, class_file = model_map[detection_type]
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model", model_file)
    class_indices_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), class_file)
    
    model = tf.keras.models.load_model(model_path)
    class_indices = json.load(open(class_indices_path))
    return model, class_indices

@app.before_request
def require_login():
    if request.endpoint not in ['login', 'signup', 'static'] and 'user' not in session:
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = get_user(username)
        if user and check_password_hash(user[2], password):
            session['user'] = username
            return redirect(url_for('index'))
        else:
            error_message = "Invalid username or password. Please try again."
            return render_template('home.html', error_message=error_message)
    return render_template('index.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if get_user(username):
            error_message = "Username already exists. Please choose another."
            return render_template('signup.html', error_message=error_message)

        add_user(username, password)
        success_message = "Signup successful! You can now log in."
        return render_template('home.html', success_message=success_message)

    return render_template('signup.html')



@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        detection_type = request.form.get('detection_type')
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            model, class_indices = load_model_and_indices(detection_type)
            img_array = preprocess_image(file_path)
            prediction = model.predict(img_array).argmax()
            predicted_class_name = class_indices[str(prediction)]
            return render_template('index.html', prediction=predicted_class_name, image_url=file_path)
    return render_template('index.html')

# Function to check if the file extension is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

if __name__ == '__main__':
    init_db()  # Ensure the database is initialized when app starts
    app.run(debug=True)
