import os
import joblib
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'thesis_final_secure_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fraud_enterprise.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- DATABASE MODELS ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    email = db.Column(db.String(100))
    password = db.Column(db.String(100))
    role = db.Column(db.String(20), default='Member') # Administrator or Member
    joined = db.Column(db.DateTime, default=datetime.utcnow)

class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    amount = db.Column(db.Float)
    time_val = db.Column(db.Float)
    risk_score = db.Column(db.Float)
    status = db.Column(db.String(20))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class SystemSetting(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(50), unique=True)
    value = db.Column(db.String(50))

# --- INITIALIZE DATABASE ---
with app.app_context():
    db.create_all()
    if not User.query.filter_by(username='admin').first():
        db.session.add(User(username='admin', email='admin@fraudshield.io', 
                            password=generate_password_hash('admin123'), role='Administrator'))
        db.session.add(SystemSetting(key='global_threshold', value='50'))
        db.session.commit()

# --- LOAD AI ASSETS ---
try:
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
except:
    print("Error: Model files not found. Run train.py first!")

# --- AUTHENTICATION ROUTES ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        u, e, p = request.form.get('username'), request.form.get('email'), request.form.get('password')
        if User.query.filter_by(username=u).first():
            flash("Username already exists!", "danger")
            return redirect(url_for('register'))
        
        new_user = User(username=u, email=e, password=generate_password_hash(p), role='Member')
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful! Please login.", "success")
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = User.query.filter_by(username=request.form.get('username')).first()
        if u and check_password_hash(u.password, request.form.get('password')):
            session['user'] = u.username
            session['role'] = u.role
            return redirect(url_for('dashboard'))
        flash("Invalid Credentials", "danger")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- MAIN ROUTES ---
@app.route('/')
def dashboard():
    if 'user' not in session: return redirect(url_for('login'))
    total = Transaction.query.count()
    fraud = Transaction.query.filter_by(status='REJECTED').count()
    recent = Transaction.query.order_by(Transaction.timestamp.desc()).limit(5).all()
    feat_imp = list(model.feature_importances_)
    return render_template('dashboard.html', total=total, fraud=fraud, recent=recent, feat_imp=feat_imp)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session: return redirect(url_for('login'))
    t, a = float(request.form.get('time')), float(request.form.get('amount'))
    thresh = float(SystemSetting.query.filter_by(key='global_threshold').first().value)
    
    scaled = scaler.transform([[t, a]])
    risk = round(model.predict_proba(scaled)[0][1] * 100, 2)
    stat = "REJECTED" if risk >= thresh else "APPROVED"
    
    db.session.add(Transaction(amount=a, time_val=t, risk_score=risk, status=stat))
    db.session.commit()
    flash(f"Analysis Complete: Transaction {stat}", "success" if stat=="APPROVED" else "danger")
    return redirect(url_for('dashboard'))

@app.route('/history')
def history():
    if 'user' not in session: return redirect(url_for('login'))
    logs = Transaction.query.order_by(Transaction.timestamp.desc()).all()
    return render_template('history.html', logs=logs)

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    if 'user' not in session: return redirect(url_for('login'))
    if session.get('role') != 'Administrator':
        flash("Unauthorized: Admins only.", "danger")
        return redirect(url_for('dashboard'))
    
    obj = SystemSetting.query.filter_by(key='global_threshold').first()
    if request.method == 'POST':
        obj.value = request.form.get('threshold')
        db.session.commit()
        flash("Sensitivity Updated!", "success")
    return render_template('settings.html', threshold=obj.value)

@app.route('/profile')
def profile():
    if 'user' not in session: return redirect(url_for('login'))
    u = User.query.filter_by(username=session['user']).first()
    return render_template('profile.html', user=u)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)