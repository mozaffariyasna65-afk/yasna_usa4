import os
import cv2
import time
import threading
import datetime as dt
import numpy as np
from collections import deque

from urllib.parse import quote
from flask import (
    Flask, request, jsonify, send_file, send_from_directory, Response, abort
)
    # ^ keep minimal imports
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user, login_required, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# =========================
# Config (exactly 2 files)
# =========================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Put uploads outside OneDrive/Desktop if you want:
UPLOAD_FOLDER = os.path.abspath(os.environ.get("UPLOAD_ROOT", os.path.join(BASE_DIR, "uploads")))
SNAPSHOT_DIR  = os.path.join(UPLOAD_FOLDER, "snapshots")
UNKNOWN_DIR   = os.path.join(UPLOAD_FOLDER, "unknowns")
USER_DIR      = os.path.join(UPLOAD_FOLDER, "users")

INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
DB_PATH      = os.path.join(INSTANCE_DIR, "app.db")
CAMERA_SOURCE = int(os.environ.get("CAMERA_SOURCE", "0"))  # can be RTSP/URL

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(USER_DIR, exist_ok=True)
os.makedirs(INSTANCE_DIR, exist_ok=True)

# -------- Speed/Quality knobs --------
FAST_MODE   = int(os.environ.get("FAST_MODE", "1"))                   # 1=fast defaults
SCALE       = float(os.environ.get("SCALE", "0.6" if FAST_MODE else "0.75"))
FACE_EVERY  = int(os.environ.get("FACE_EVERY", "5" if FAST_MODE else "1"))  # detect face every N frames
EMO_EVERY   = int(os.environ.get("EMO_EVERY", "3" if FAST_MODE else "1"))   # run emotion every N frames
LOG_EVERY_S = float(os.environ.get("LOG_EVERY_SEC", "1.2" if FAST_MODE else "0.5"))
FRAME_W     = int(os.environ.get("FRAME_W", "640"))
FRAME_H     = int(os.environ.get("FRAME_H", "480"))

# -------- Debounce / Hysteresis knobs --------
HOLD_KNOWN_SEC     = int(os.environ.get("HOLD_KNOWN_SEC", "3"))   # keep identity this many seconds after last recognition
UNKNOWN_GRACE_SEC  = int(os.environ.get("UNKNOWN_GRACE_SEC", "2"))# require continuous unknown this long to mark as unknown
MIN_FACE_AREA      = int(os.environ.get("MIN_FACE_AREA", "35"))   # px; faces smaller than MIN_FACE_AREA^2 ignored

# ==============
# Optional libs
# ==============
try:
    import face_recognition
    FACE_OK = True
except Exception as e:
    print("face_recognition import failed:", e)
    FACE_OK = False

# ----- Emotion model (Keras 3 friendly loader) -----
EMO_MODEL = None
EMO_CLASSES = ["angry","disgust","fear","happy","sad","surprise","neutral"]
try:
    import tensorflow as tf
    from tensorflow import keras
    model_path = os.path.join(BASE_DIR, "emotion_model.h5")

    def load_emo_model(p):
        # Avoid parsing legacy optimizer args (lr/decay) -> compile=False
        try:
            m = keras.models.load_model(p, compile=False, safe_mode=False)
            print("Emotion model loaded (compile=False, safe_mode=False).")
            return m
        except TypeError:
            # older TF/Keras without safe_mode
            m = keras.models.load_model(p, compile=False)
            print("Emotion model loaded with compile=False fallback (no safe_mode).")
            return m
        except Exception as e:
            print("Could not load emotion model:", e)
            return None

    if os.path.exists(model_path):
        EMO_MODEL = load_emo_model(model_path)
        if EMO_MODEL is not None:
            try:
                out_units = EMO_MODEL.output_shape[-1]
                if out_units and out_units != len(EMO_CLASSES):
                    EMO_CLASSES = [f"class_{i}" for i in range(out_units)]
            except Exception:
                pass
    else:
        print("emotion_model.h5 not found next to app.py – emotions will be None.")
except Exception as e:
    print("TensorFlow/Keras not available or load failed:", e)
    EMO_MODEL = None

# ==========
# Flask app
# ==========
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-in-production")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = None  # return JSON 401 instead of redirect

@login_manager.unauthorized_handler
def unauthorized():
    return jsonify({"error": "unauthorized"}), 401

# ===========
# DB Models
# ===========
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=dt.datetime.utcnow)
    profile_image = db.Column(db.String(256), nullable=True)  # absolute path

    def set_password(self, pw: str):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw: str) -> bool:
        return check_password_hash(self.password_hash, pw)

class Photo(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    path = db.Column(db.String(256), nullable=False)  # absolute path
    timestamp = db.Column(db.DateTime, default=dt.datetime.utcnow)
    emotion = db.Column(db.String(64), nullable=True)
    arousal = db.Column(db.Float, nullable=True)
    motion = db.Column(db.Float, nullable=True)
    is_unknown = db.Column(db.Boolean, default=False)

class EmotionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)  # None => unknown
    label = db.Column(db.String(64), nullable=True)
    confidence = db.Column(db.Float, nullable=True)
    arousal = db.Column(db.Float, nullable=True)
    motion = db.Column(db.Float, nullable=True)
    timestamp = db.Column(db.DateTime, default=dt.datetime.utcnow)
    image_path = db.Column(db.String(256), nullable=True)  # absolute path or None
    is_unknown = db.Column(db.Boolean, default=False)

class SessionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)  # None => Unknown visitor session
    start_time = db.Column(db.DateTime, nullable=False)
    end_time = db.Column(db.DateTime, nullable=True)
    total_motion = db.Column(db.Float, default=0.0)
    dominant_emotion = db.Column(db.String(64), nullable=True)

# ======================
# Face Recognition bank
# ======================
class RecognitionEngine:
    def __init__(self):
        self.known = {}  # user_id -> [encodings]
        self.lock = threading.Lock()
        self.refresh()

    def refresh(self):
        if not FACE_OK:
            return
        mapping = {}
        users = User.query.all()
        for u in users:
            encs = []
            # profile
            if u.profile_image and os.path.exists(u.profile_image):
                try:
                    img = face_recognition.load_image_file(u.profile_image)
                    boxes = face_recognition.face_locations(img, model="hog")
                    if boxes:
                        encs.append(face_recognition.face_encodings(img, boxes)[0])
                except Exception as e:
                    print("encoding error (profile):", e)
            # user dir
            udir = os.path.join(USER_DIR, str(u.id))
            if os.path.isdir(udir):
                for name in os.listdir(udir):
                    if name.lower().endswith((".jpg", ".jpeg", ".png")):
                        p = os.path.join(udir, name)
                        try:
                            img = face_recognition.load_image_file(p)
                            boxes = face_recognition.face_locations(img, model="hog")
                            if boxes:
                                encs.append(face_recognition.face_encodings(img, boxes)[0])
                        except Exception:
                            pass
            if encs:
                mapping[u.id] = encs
        with self.lock:
            self.known = mapping

    def recognize(self, encoding):
        if not FACE_OK:
            return None, None
        with self.lock:
            if not self.known:
                return None, None
            best_uid, best_dist = None, 1e9
            for uid, encs in self.known.items():
                dists = face_recognition.face_distance(encs, encoding)
                d = float(np.min(dists)) if len(dists) else 1e9
                if d < best_dist:
                    best_uid, best_dist = uid, d
            # slightly relaxed threshold to reduce flicker
            if best_dist < 0.52:
                return best_uid, best_dist
            return None, None

recognizer = None  # init after DB ready

# ===================
# Video / Analytics
# ===================
class VideoCamera:
    def __init__(self, source=0):
        # Windows camera backend performs better with CAP_DSHOW
        self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

        self.running = True
        self.lock = threading.Lock()
        self.latest_jpeg = None  # preview bytes

        self.prev_gray = None
        self.metrics = {
            "name": "Unknown",
            "emotion": None,
            "confidence": None,
            "arousal": 0.0,
            "motion": 0.0,
            "entry_time": None,
            "last_seen": None,
        }

        # Known session state
        self.curr_uid = None
        self.curr_name = None
        self.entry_time = None
        self.sess_motion = 0.0
        self.sess_emotions = {}

        # Unknown session state
        self.unk_active = False
        self.unk_start = None
        self.unk_motion = 0.0
        self.unk_emotions = {}

        # decimation
        self.frame_i = 0
        self.last_log_ts = time.time()

        # live events (for UI report under the video)
        self.events = deque(maxlen=200)
        self.last_emotion = None
        self.last_emotion_conf = None

        # identity hold / unknown grace
        self.hold_uid = None
        self.hold_name = "Unknown"
        self.hold_until = dt.datetime.min
        self.unknown_since = None  # when a face is seen but not recognized

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        try:
            self.cap.release()
        except Exception:
            pass

    def log_event(self, text: str):
        ts = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S") + "Z"
        self.events.appendleft(f"{ts} — {text}")

    def predict_emotion(self, roi_rgb):
        if EMO_MODEL is None or roi_rgb is None or roi_rgb.size == 0:
            return None, None
        try:
            # Support single/multi-input shapes
            ishape = EMO_MODEL.input_shape
            if isinstance(ishape, (list, tuple)) and isinstance(ishape[0], (list, tuple)):
                ishape = ishape[0]
            H = int(ishape[1] or 48)
            W = int(ishape[2] or 48)
            C = int(ishape[3] if len(ishape) >= 4 and ishape[3] is not None else 1)

            x = cv2.resize(roi_rgb, (W, H))
            if C == 1:
                x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
                x = x.astype("float32") / 255.0
                x = x[..., None]  # (H,W,1)
            else:
                x = x.astype("float32") / 255.0  # (H,W,3)

            x = x[None, ...]  # (1,H,W,C)
            preds = EMO_MODEL.predict(x, verbose=0)[0]

            n = preds.shape[-1]
            classes = EMO_CLASSES if len(EMO_CLASSES) == n else [f"class_{i}" for i in range(n)]
            idx = int(np.argmax(preds))
            return classes[idx], float(preds[idx])
        except Exception:
            return None, None

    def save_snapshot(self, frame_bgr, target_dir, prefix):
        os.makedirs(target_dir, exist_ok=True)
        ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(target_dir, f"{prefix}_{ts}.jpg")
        ok, buf = cv2.imencode(".jpg", frame_bgr)   # robust write (handles unicode paths)
        if not ok:
            return None
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return path

    def update(self):
        """Background loop; all DB ops under app.app_context()."""
        global recognizer, app, db
        with app.app_context():
            while self.running and self.cap.isOpened():
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                self.frame_i += 1
                now = dt.datetime.utcnow()
                now_ts = time.time()

                # resize for speed
                small = cv2.resize(frame, None, fx=SCALE, fy=SCALE) if SCALE != 1.0 else frame
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                # ---- motion ----
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if self.prev_gray is None:
                    self.prev_gray = gray
                delta = cv2.absdiff(self.prev_gray, gray)
                self.prev_gray = gray
                blur = cv2.GaussianBlur(delta, (7, 7), 0)
                _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
                motion = float(np.sum(thresh) / (thresh.size * 255.0)) * 100.0
                arousal = float(min(100.0, motion * 1.2))

                # decimation flags
                do_face = (self.frame_i % max(1, FACE_EVERY) == 0)
                do_emo  = (self.frame_i % max(1, EMO_EVERY) == 0)

                name, uid, emo_label, emo_conf = "Unknown", None, None, None
                boxes = []

                try:
                    if FACE_OK and do_face:
                        boxes = face_recognition.face_locations(rgb, model="hog")
                        # drop tiny faces
                        if boxes:
                            areas = [(b[2]-b[0])*(b[1]-b[3]) for b in boxes]
                            if areas and max(areas) < MIN_FACE_AREA*MIN_FACE_AREA:
                                boxes = []

                        if boxes:
                            encs = face_recognition.face_encodings(rgb, boxes)
                            # pick largest
                            areas = [(b[2]-b[0])*(b[1]-b[3]) for b in boxes]
                            idx = int(np.argmax(areas))
                            enc = encs[idx]
                            uid, dist = recognizer.recognize(enc) if recognizer else (None, None)
                            if uid:
                                u = User.query.get(uid)
                                if u:
                                    name = u.username
                            t, r, b, l = boxes[idx]
                            roi = rgb[t:b, l:r] if do_emo else None
                            if do_emo and roi is not None and roi.size:
                                emo_label, emo_conf = self.predict_emotion(roi)
                except Exception:
                    pass

                # keep last known emotion so logs & UI never go blank
                if emo_label:
                    self.last_emotion = emo_label
                    self.last_emotion_conf = emo_conf

                # ----- HOLD known identity for a few seconds -----
                if uid is not None:
                    self.hold_uid = uid
                    self.hold_name = name
                    self.hold_until = now + dt.timedelta(seconds=HOLD_KNOWN_SEC)
                else:
                    if self.hold_uid is not None and now <= self.hold_until:
                        uid = self.hold_uid
                        name = self.hold_name

                # ----- UNKNOWN grace handling -----
                if uid is None and len(boxes) > 0:  # face present but not recognized
                    if self.unknown_since is None:
                        self.unknown_since = now
                else:
                    self.unknown_since = None

                # ---- sessions & logs (inside app_context) ----
                try:
                    if uid is not None:
                        if self.curr_uid != uid:
                            # close previous known
                            if self.curr_uid is not None and self.entry_time:
                                dom = max(self.sess_emotions.items(), key=lambda x: x[1])[0] if self.sess_emotions else None
                                db.session.add(SessionLog(
                                    user_id=self.curr_uid, start_time=self.entry_time,
                                    end_time=now, total_motion=float(self.sess_motion),
                                    dominant_emotion=dom
                                ))
                                db.session.commit()
                                self.log_event(f"EXIT (id={self.curr_uid}) | dur≈{(now - self.entry_time).seconds}s | dom={dom or 'n/a'}")

                            # start new known
                            self.curr_uid, self.curr_name = uid, name
                            self.entry_time = now
                            self.sess_motion = 0.0
                            self.sess_emotions = {}
                            self.log_event(f"ENTER (id={uid}, name={name})")

                        self.sess_motion += motion
                        if self.last_emotion:
                            self.sess_emotions[self.last_emotion] = self.sess_emotions.get(self.last_emotion, 0) + 1

                        # close unknown if active
                        if self.unk_active:
                            dom = max(self.unk_emotions.items(), key=lambda x: x[1])[0] if self.unk_emotions else None
                            db.session.add(SessionLog(
                                user_id=None, start_time=self.unk_start,
                                end_time=now, total_motion=float(self.unk_motion),
                                dominant_emotion=dom
                            ))
                            db.session.commit()
                            self.log_event(f"UNKNOWN EXIT | dur≈{(now - self.unk_start).seconds}s | dom={dom or 'n/a'}")
                            self.unk_active = False
                            self.unk_start = None
                            self.unk_emotions.clear()
                            self.unk_motion = 0.0

                    else:
                        if len(boxes) > 0:
                            long_enough = (self.unknown_since is not None) and ((now - self.unknown_since).total_seconds() >= UNKNOWN_GRACE_SEC)
                            if long_enough:
                                if not self.unk_active:
                                    self.unk_active = True
                                    self.unk_start = now
                                    self.unk_motion = 0.0
                                    self.unk_emotions = {}
                                    self.log_event("UNKNOWN ENTER")
                                    # first unknown snapshot (full-res)
                                    path = self.save_snapshot(frame, UNKNOWN_DIR, "unknown")
                                    if path:
                                        db.session.add(EmotionLog(
                                            user_id=None, label=self.last_emotion, confidence=self.last_emotion_conf,
                                            arousal=arousal, motion=motion, timestamp=now,
                                            image_path=path, is_unknown=True
                                        ))
                                        db.session.commit()
                            # accumulate unknown session stats only if active
                            if self.unk_active:
                                self.unk_motion += motion
                                if self.last_emotion:
                                    self.unk_emotions[self.last_emotion] = self.unk_emotions.get(self.last_emotion, 0) + 1
                        else:
                            # no faces -> close any open sessions
                            if self.curr_uid is not None and self.entry_time:
                                dom = max(self.sess_emotions.items(), key=lambda x: x[1])[0] if self.sess_emotions else None
                                db.session.add(SessionLog(
                                    user_id=self.curr_uid, start_time=self.entry_time,
                                    end_time=now, total_motion=float(self.sess_motion),
                                    dominant_emotion=dom
                                ))
                                db.session.commit()
                                self.log_event(f"EXIT (id={self.curr_uid}) | dur≈{(now - self.entry_time).seconds}s | dom={dom or 'n/a'}")
                                self.curr_uid = None
                                self.entry_time = None
                                self.sess_emotions.clear()
                                self.sess_motion = 0.0
                            if self.unk_active:
                                dom = max(self.unk_emotions.items(), key=lambda x: x[1])[0] if self.unk_emotions else None
                                db.session.add(SessionLog(
                                    user_id=None, start_time=self.unk_start,
                                    end_time=now, total_motion=float(self.unk_motion),
                                    dominant_emotion=dom
                                ))
                                db.session.commit()
                                self.log_event(f"UNKNOWN EXIT | dur≈{(now - self.unk_start).seconds}s | dom={dom or 'n/a'}")
                                self.unk_active = False
                                self.unk_start = None
                                self.unk_emotions.clear()
                                self.unk_motion = 0.0

                    # periodic log (every LOG_EVERY_S)
                    if (now_ts - self.last_log_ts) >= LOG_EVERY_S:
                        db.session.add(EmotionLog(
                            user_id=self.curr_uid, label=self.last_emotion, confidence=self.last_emotion_conf,
                            arousal=arousal, motion=motion, timestamp=now,
                            image_path=None, is_unknown=(uid is None and len(boxes) > 0 and self.unk_active)
                        ))
                        db.session.commit()
                        self.last_log_ts = now_ts

                except Exception:
                    db.session.rollback()

                # ---- preview for MJPEG ----
                preview = small.copy()
                for (t, r, b, l) in boxes:
                    cv2.rectangle(preview, (l, t), (r, b), (0, 255, 0), 2)
                overlay = f"{name} | {self.last_emotion or 'N/A'} | motion:{motion:.1f}"
                cv2.putText(preview, overlay, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                ok2, jpeg = cv2.imencode(".jpg", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                if ok2:
                    with self.lock:
                        self.latest_jpeg = jpeg.tobytes()
                        self.metrics.update({
                            "name": name,  # stabilized name
                            "emotion": self.last_emotion,
                            "confidence": self.last_emotion_conf,
                            "arousal": float(arousal),
                            "motion": float(motion),
                            "entry_time": self.entry_time.isoformat() if self.entry_time else None,
                            "last_seen": now.isoformat(),
                        })

            self.stop()

    def get_frame(self):
        with self.lock:
            return self.latest_jpeg

camera = None

@login_manager.user_loader
def load_user(user_id):
    # SQLAlchemy 2.x note: Query.get is legacy but still works; simple for sqlite
    return User.query.get(int(user_id))

# =========
# Helpers
# =========
def photo_public_url(abs_path: str) -> str:
    # Windows-safe: normalize to '/', URL-encode
    rel = os.path.relpath(abs_path, UPLOAD_FOLDER)
    rel = rel.replace(os.path.sep, "/")
    rel = quote(rel, safe="/")
    return f"/media/{rel}"

# =========
# Routes
# =========
@app.route("/", methods=["GET"])
def index():
    path = os.path.join(BASE_DIR, "index.html")
    return send_file(path)

# ----- Auth -----
@app.route("/register", methods=["POST"])
def register():
    username = (request.form.get("username") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    password = request.form.get("password") or ""
    profile_image = request.files.get("profile_image")

    if not username or not email or not password:
        return jsonify({"error": "All fields required."}), 400
    if User.query.filter((User.username == username) | (User.email == email)).first():
        return jsonify({"error": "Username or email already exists."}), 400

    u = User(username=username, email=email)
    u.set_password(password)

    if profile_image and profile_image.filename:
        fname = secure_filename(profile_image.filename)
        out = os.path.join(USER_DIR, f"profile_{int(time.time())}_{fname}")
        os.makedirs(USER_DIR, exist_ok=True)
        profile_image.save(out)
        u.profile_image = out

    db.session.add(u)
    db.session.commit()

    global recognizer
    if recognizer is None:
        recognizer = RecognitionEngine()
    else:
        recognizer.refresh()

    login_user(u)  # auto-login after register
    return jsonify({"ok": True})

@app.route("/login", methods=["POST"])
def login():
    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""
    u = User.query.filter_by(username=username).first()
    if not u or not u.check_password(password):
        return jsonify({"error": "Invalid username or password."}), 401
    login_user(u)
    return jsonify({"ok": True})

@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return jsonify({"ok": True})

@app.route("/me", methods=["GET"])
def me():
    if not current_user.is_authenticated:
        return jsonify({"authenticated": False})
    return jsonify({"authenticated": True, "id": current_user.id, "username": current_user.username})

# ----- Gallery / Photos -----
@app.route("/photos", methods=["GET"])
@login_required
def photos():
    rows = Photo.query.order_by(Photo.timestamp.desc()).all()
    items, removed = [], 0
    for p in rows:
        if not p.path or not os.path.isfile(p.path):
            db.session.delete(p)  # cleanup missing files
            removed += 1
            continue
        items.append({
            "id": p.id,
            "url": photo_public_url(p.path),
            "timestamp": p.timestamp.isoformat(),
            "emotion": p.emotion,
            "unknown": p.is_unknown,
        })
    if removed:
        db.session.commit()
        app.logger.warning(f"PHOTOS CLEANUP removed {removed} missing entries")
    return jsonify({"photos": items})

@app.route("/upload", methods=["POST"])
@login_required
def upload():
    files = request.files.getlist("photos")
    saved = 0
    for f in files:
        if f and f.filename:
            fname = secure_filename(f.filename)
            user_dir = os.path.join(USER_DIR, str(current_user.id))
            os.makedirs(user_dir, exist_ok=True)
            path = os.path.join(user_dir, f"{int(time.time())}_{fname}")
            f.save(path)
            if not os.path.isfile(path):
                continue
            db.session.add(Photo(user_id=current_user.id, path=path, is_unknown=False))
            saved += 1
    if saved:
        db.session.commit()
        if recognizer:
            recognizer.refresh()
    return jsonify({"saved": saved})

@app.route("/delete_photo/<int:pid>", methods=["POST"])
@login_required
def delete_photo(pid):
    p = Photo.query.get_or_404(pid)
    try:
        if p.path and os.path.exists(p.path):
            os.remove(p.path)
    except Exception:
        pass
    db.session.delete(p)
    db.session.commit()
    return jsonify({"deleted": True})

@app.route("/snapshot", methods=["POST"])
@login_required
def snapshot():
    global camera
    if camera is None:
        return jsonify({"error": "camera not started"}), 200  # 200 to avoid console noise
    frame_bytes = camera.get_frame()
    if not frame_bytes:
        return jsonify({"error": "no frame"}), 200

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"user_{current_user.id}_{ts}.jpg"
    path = os.path.join(SNAPSHOT_DIR, filename)

    try:
        with open(path, "wb") as f:
            f.write(frame_bytes)  # write preview bytes (already JPEG)
    except Exception as e:
        return jsonify({"error": f"failed to write image: {e}"}), 500

    if not os.path.isfile(path):
        return jsonify({"error": "failed to write image"}), 500

    db.session.add(Photo(user_id=current_user.id, path=path, is_unknown=False))
    db.session.commit()
    return jsonify({"saved": True, "url": photo_public_url(path)})

@app.route("/media/<path:subpath>", methods=["GET"])
@login_required
def media(subpath):
    # Normalize & ensure path is under UPLOAD_FOLDER (Windows-safe)
    safe_root = os.path.realpath(UPLOAD_FOLDER)
    requested = os.path.realpath(os.path.join(UPLOAD_FOLDER, subpath))
    if not requested.startswith(safe_root):
        return abort(403)
    if not os.path.isfile(requested):
        app.logger.warning(f"MEDIA 404 -> {requested}")
        return abort(404)
    directory = os.path.dirname(requested)
    filename  = os.path.basename(requested)
    return send_from_directory(directory, filename)

# ----- Camera & Metrics -----
@app.route("/start_camera", methods=["POST"])
@login_required
def start_camera():
    global camera, recognizer
    if camera is None:
        camera = VideoCamera(source=CAMERA_SOURCE)
    if recognizer is None:
        recognizer = RecognitionEngine()
    return jsonify({"status": "started"})

@app.route("/stop_camera", methods=["POST"])
@login_required
def stop_camera():
    global camera
    if camera:
        camera.stop()
        camera = None
    return jsonify({"status": "stopped"})

@app.route("/video_feed")
@login_required
def video_feed():
    def gen():
        global camera
        while True:
            if camera is None:
                time.sleep(0.05)
                continue
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/latest_metrics", methods=["GET"])
@login_required
def latest_metrics():
    global camera
    if camera is None:
        return jsonify({"status": "not_started"}), 200
    return jsonify(camera.metrics), 200

@app.route("/events", methods=["GET"])
@login_required
def events():
    global camera
    if camera is None:
        return jsonify({"events": []})
    return jsonify({"events": list(camera.events)})

@app.route("/metrics_data", methods=["GET"])
@login_required
def metrics_data():
    now = dt.datetime.utcnow()
    day_ago = now - dt.timedelta(days=1)
    week_ago = now - dt.timedelta(days=7)

    emo_rows = EmotionLog.query.filter(EmotionLog.timestamp >= day_ago).all()
    emo_counts = {}
    for r in emo_rows:
        if r.label:
            emo_counts[r.label] = emo_counts.get(r.label, 0) + 1

    motion_rows = EmotionLog.query.filter(EmotionLog.timestamp >= day_ago).order_by(EmotionLog.timestamp.asc()).all()
    motion_points = [{"t": r.timestamp.isoformat(), "motion": r.motion or 0.0} for r in motion_rows]

    sess = SessionLog.query.filter(SessionLog.start_time >= week_ago).all()
    by_day = {}
    for s in sess:
        end = s.end_time or now
        dur = (end - s.start_time).total_seconds() / 60.0
        dkey = s.start_time.date().isoformat()
        by_day[dkey] = by_day.get(dkey, 0.0) + dur

    return jsonify({
        "emotions": emo_counts,
        "motion_series": motion_points,
        "session_minutes_by_day": by_day,
    })

# ===========
# Bootstrap
# ===========
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(host="0.0.0.0", port=5000, debug=True)
