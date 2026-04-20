import os
import json
import yaml
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, make_response
from werkzeug.utils import secure_filename
import base64
import io
from PIL import Image, ImageDraw, ImageFont
import uuid
import random
import string
import pymysql
from functools import wraps

app = Flask(__name__)
app.secret_key = 'honeysuckle_agriculture_secret_key_2024'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'results'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

sys_path = os.path.dirname(os.path.abspath(__file__))
sys_path = os.path.dirname(sys_path)
import sys
sys.path.insert(0, sys_path)

from core.disease_detector import DiseaseDetector, create_disease_detector
from core.growth_assessment import GrowthAssessment, create_growth_assessment
from core.prevention import PreventionRecommender, create_prevention_recommender
from utils.preprocessing import ImagePreprocessor, CLAHEEnhancer

disease_detector = None
growth_assessment = None
prevention_recommender = None
preprocessor = None

HISTORY_FILE = 'history_records.json'

history_records = []

DB_CONFIG = {
    'host': '47.105.109.237',
    'user': 'root',
    'password': 'Harden1313.',
    'database': 'honeysuckle_system',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def get_db_connection():
    """Get MySQL database connection."""
    try:
        conn = pymysql.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        print(f"Database connection failed: {e}")
        return None

def init_database():
    """Initialize database and create tables if not exist."""
    try:
        conn = get_db_connection()
        if not conn:
            print("Warning: Could not connect to MySQL database. Login functionality will be unavailable.")
            return

        with conn.cursor() as cursor:
            cursor.execute("CREATE DATABASE IF NOT EXISTS honeysuckle_system CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            cursor.execute("USE honeysuckle_system")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    email VARCHAR(100) UNIQUE NOT NULL,
                    password VARCHAR(255) NOT NULL,
                    reg_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    last_login DATETIME DEFAULT NULL,
                    is_active TINYINT(1) DEFAULT 1,
                    INDEX idx_username (username),
                    INDEX idx_email (email)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
        conn.commit()
        print("Database initialized successfully")
    except Exception as e:
        print(f"Database initialization error: {e}")
        print("Warning: Login functionality will be unavailable until database is accessible.")
    finally:
        if conn:
            conn.close()

def load_history():
    """Load history from file."""
    global history_records
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history_records = json.load(f)
            print(f"Loaded {len(history_records)} history records")
        except Exception as e:
            print(f"Failed to load history: {e}")
            history_records = []

def save_history():
    """Save history to file."""
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history_records, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Failed to save history: {e}")

def load_config():
    """
    Load configuration from YAML file.
    """
    config_path = os.path.join(sys_path, 'configs', 'config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return None

def initialize_models():
    """
    Initialize all models and components.
    """
    global disease_detector, growth_assessment, prevention_recommender, preprocessor

    cfg = load_config()

    disease_detector = create_disease_detector(cfg.get('detection') if cfg else None)
    growth_assessment = create_growth_assessment()
    prevention_recommender = create_prevention_recommender(cfg.get('prevention') if cfg else None)
    preprocessor = ImagePreprocessor(cfg.get('preprocessing') if cfg else None)

    print("All models initialized successfully")

def generate_captcha_text(length=4):
    """Generate random 4-digit captcha text."""
    return ''.join(random.choices(string.digits, k=length))

def create_captcha_image(text):
    """Create captcha image from text."""
    width, height = 120, 40
    image = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(image)

    font = ImageFont.load_default()
    for i, char in enumerate(text):
        x = 20 + i * 25
        y = 10  # 固定位置，避免文字偏移过大
        color = (0, 0, 100)  # 固定深蓝色，提高对比度
        draw.text((x, y), char, fill=color, font=font)

    for _ in range(5):  # 减少干扰线数量
        x1, y1 = random.randint(0, width), random.randint(0, height)
        x2, y2 = random.randint(0, width), random.randint(0, height)
        color = (200, 200, 200)  # 浅灰色干扰线，减少对文字的干扰
        draw.line([(x1, y1), (x2, y2)], fill=color, width=1)

    return image

def login_required(f):
    """Decorator to require login for accessing routes."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({'error': '请先登录', 'need_login': True}), 401
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    """
    Main page - redirects to login if not authenticated.
    """
    if 'user_id' not in session:
        return redirect(url_for('login_page'))
    return render_template('index.html')

@app.route('/login')
def login_page():
    """
    Login page.
    """
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register')
def register_page():
    """
    Register page.
    """
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/api/captcha')
def get_captcha():
    """
    Get captcha image.
    """
    text = generate_captcha_text(4)
    session['captcha'] = text

    image = create_captcha_image(text)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)

    response = make_response(buffer.getvalue())
    response.headers['Content-Type'] = 'image/png'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response

@app.route('/api/register', methods=['POST'])
def register():
    """
    Handle user registration.
    """
    data = request.get_json()

    username = data.get('username', '').strip()
    email = data.get('email', '').strip()
    password = data.get('password', '')
    captcha = data.get('captcha', '').strip()

    if not all([username, email, password, captcha]):
        return jsonify({'success': False, 'message': '请填写所有字段'})

    if len(username) < 3 or len(username) > 20:
        return jsonify({'success': False, 'message': '用户名长度为3-20位'})

    if len(password) < 6:
        return jsonify({'success': False, 'message': '密码长度至少6位'})

    if captcha != session.get('captcha', ''):
        return jsonify({'success': False, 'message': '验证码错误'})

    conn = get_db_connection()
    if not conn:
        return jsonify({'success': False, 'message': '数据库连接失败'})

    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM users WHERE username = %s OR email = %s", (username, email))
            if cursor.fetchone():
                return jsonify({'success': False, 'message': '用户名或邮箱已存在'})

            hashed_password = password
            cursor.execute(
                "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
                (username, email, hashed_password)
            )
        conn.commit()
        return jsonify({'success': True, 'message': '注册成功，请登录'})
    except Exception as e:
        return jsonify({'success': False, 'message': f'注册失败: {str(e)}'})
    finally:
        conn.close()

@app.route('/api/login', methods=['POST'])
def login():
    """
    Handle user login.
    """
    data = request.get_json()

    username = data.get('username', '').strip()
    password = data.get('password', '')
    captcha = data.get('captcha', '').strip()

    if not all([username, password, captcha]):
        return jsonify({'success': False, 'message': '请填写所有字段'})

    if captcha != session.get('captcha', ''):
        return jsonify({'success': False, 'message': '验证码错误'})

    conn = get_db_connection()
    if not conn:
        return jsonify({'success': False, 'message': '数据库连接失败'})

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, username, email, password, reg_time FROM users WHERE username = %s AND is_active = 1",
                (username,)
            )
            user = cursor.fetchone()

            if not user or user['password'] != password:
                return jsonify({'success': False, 'message': '用户名或密码错误'})

            cursor.execute("UPDATE users SET last_login = NOW() WHERE id = %s", (user['id'],))
        conn.commit()

        session['user_id'] = user['id']
        session['username'] = user['username']
        session['email'] = user['email']

        return jsonify({
            'success': True,
            'message': '登录成功',
            'user': {
                'username': user['username'],
                'email': user['email'],
                'reg_time': str(user['reg_time'])
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'登录失败: {str(e)}'})
    finally:
        conn.close()

@app.route('/api/logout', methods=['POST'])
def logout():
    """
    Handle user logout.
    """
    session.clear()
    return jsonify({'success': True, 'message': '已退出登录'})

@app.route('/api/delete_account', methods=['POST'])
def delete_account():
    """
    Handle user account deletion.
    """
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})
    
    user_id = session['user_id']
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'success': False, 'message': '数据库连接失败'})
    
    try:
        with conn.cursor() as cursor:
            # Delete user from database
            cursor.execute("DELETE FROM users WHERE id = %s", (user_id,))
            conn.commit()
        
        # Clear session
        session.clear()
        
        return jsonify({'success': True, 'message': '账号已成功删除'})
    except Exception as e:
        print(f"Delete account error: {e}")
        return jsonify({'success': False, 'message': '删除账号失败'})
    finally:
        if conn:
            conn.close()

@app.route('/api/check_login')
def check_login():
    """
    Check if user is logged in.
    """
    if 'user_id' in session:
        return jsonify({
            'logged_in': True,
            'user': {
                'username': session.get('username'),
                'email': session.get('email')
            }
        })
    return jsonify({'logged_in': False})

@app.route('/upload', methods=['POST'])
@login_required
def upload_image():
    """
    Handle image upload for analysis.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        unique_filename = f"{timestamp}_{uuid.uuid4().hex[:8]}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        result = analyze_image(filepath)

        result['image_path'] = unique_filename

        record = {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'filename': unique_filename,
            'result': result
        }
        history_records.insert(0, record)

        if len(history_records) > 100:
            history_records.pop()

        save_history()

        return jsonify(result)

def analyze_image(image_source):
    """
    Perform comprehensive analysis on the image.
    """
    if isinstance(image_source, str):
        image = cv2.imread(image_source)
        if image is None:
            image = np.array(Image.open(image_source))
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[-1] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = image_source

    enhanced_image = preprocessor.apply_clahe(image) if preprocessor else image

    detection_result = disease_detector.detect(enhanced_image)

    if detection_result.get('is_honeysuckle') is False:
        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        annotated_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'is_honeysuckle': False,
            'disease_detection': {
                'is_honeysuckle': False,
                'detections': detection_result['detections'],
                'total_detections': 0,
                'disease_counts': {}
            },
            'annotated_image': annotated_base64
        }

    growth_result = growth_assessment.assess(enhanced_image, is_healthy=detection_result.get('is_healthy', False))

    prevention_plan = prevention_recommender.generate_prevention_plan(
        detection_result['detections']
    )

    annotated_image = draw_detections(image, detection_result['detections'])

    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    annotated_base64 = base64.b64encode(buffer).decode('utf-8')

    result = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'is_honeysuckle': True,
        'growth_assessment': growth_result,
        'disease_detection': {
            'is_honeysuckle': True,
            'detections': detection_result['detections'],
            'total_detections': detection_result['total_detections'],
            'disease_counts': detection_result['disease_counts']
        },
        'prevention_plan': {
            'summary': prevention_plan['summary'],
            'recommendations': prevention_plan['recommendations'][:5],
            'general_tips': prevention_plan['general_tips']
        },
        'annotated_image': annotated_base64
    }

    return result

def draw_detections(image, detections):
    """
    Draw detection boxes and labels on image.
    """
    annotated = image.copy()

    for det in detections:
        box = det['box']
        x1, y1, x2, y2 = map(int, box)

        label = f"{det['class_name']} {det['score']:.2f}"

        color = (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 10, label_h)

        cv2.rectangle(annotated, (x1, label_y - label_h - 5), (x1 + label_w, label_y), color, -1)
        cv2.putText(annotated, label, (x1, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return annotated

@app.route('/history', methods=['GET'])
@login_required
def get_history():
    """
    Get analysis history.
    """
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 10, type=int)
    disease_type = request.args.get('disease_type', None)
    start_date = request.args.get('start_date', None)
    end_date = request.args.get('end_date', None)

    filtered_records = history_records

    if disease_type:
        filtered_records = [
            r for r in filtered_records
            if disease_type in r['result'].get('disease_detection', {}).get('disease_counts', {})
        ]

    if start_date:
        filtered_records = [
            r for r in filtered_records
            if r['timestamp'] >= start_date
        ]

    if end_date:
        filtered_records = [
            r for r in filtered_records
            if r['timestamp'] <= end_date
        ]

    total = len(filtered_records)
    start = (page - 1) * per_page
    end = start + per_page

    paginated = filtered_records[start:end]

    return jsonify({
        'records': paginated,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })

@app.route('/statistics', methods=['GET'])
@login_required
def get_statistics():
    """
    Get detection statistics.
    """
    total_detections = 0
    disease_counts = {}
    health_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    coverage_distribution = {1: 0, 2: 0, 3: 0, 4: 0}

    for record in history_records:
        result = record.get('result', {})

        detection = result.get('disease_detection', {})
        total_detections += detection.get('total_detections', 0)

        for disease, count in detection.get('disease_counts', {}).items():
            disease_counts[disease] = disease_counts.get(disease, 0) + count

        growth = result.get('growth_assessment', {})
        health_level = growth.get('health_level', 3)
        if health_level in health_distribution:
            health_distribution[health_level] += 1

        coverage_level = growth.get('coverage_level', 3)
        if coverage_level in coverage_distribution:
            coverage_distribution[coverage_level] += 1

    return jsonify({
        'total_analyses': len(history_records),
        'total_detections': total_detections,
        'disease_counts': disease_counts,
        'health_distribution': health_distribution,
        'coverage_distribution': coverage_distribution
    })

@app.route('/clear_history', methods=['POST'])
@login_required
def clear_history():
    """
    Clear all history records.
    """
    history_records.clear()
    save_history()
    return jsonify({'success': True, 'message': 'History cleared'})

from PIL import ImageDraw, ImageFont

initialize_models()
load_history()
init_database()

if __name__ == '__main__':
    import os
    cfg = load_config()
    web_config = cfg.get('web', {}) if cfg else {}

    port = int(os.environ.get('PORT', web_config.get('port', 5000)))
    host = os.environ.get('HOST', web_config.get('host', '0.0.0.0'))
    debug = os.environ.get('DEBUG', web_config.get('debug', False))

    print("Starting HTTP server on port", port)
    app.run(host=host, port=port, debug=debug)