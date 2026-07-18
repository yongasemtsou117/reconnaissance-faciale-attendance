"""Systeme de reconnaissance faciale et presence.

Architecture : la camera est capturee cote NAVIGATEUR (getUserMedia), pas cote
serveur. Le navigateur envoie des frames JPEG (base64) a /process_frame, le
serveur execute la reconnaissance et renvoie les positions/noms des visages.
Ca permet un vrai deploiement en ligne : n'importe quel visiteur peut utiliser
SA propre camera, peu importe ou tourne le serveur Flask.
"""
import base64
import logging
import os
import secrets
import shutil
from datetime import datetime, timedelta
from functools import wraps

import cv2
import face_recognition
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, session
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))
app.config["UPLOAD_FOLDER"] = "attendance"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mot de passe unique pour proteger l'app une fois en ligne (clear_attendance,
# upload_face, etc. sont des actions destructrices/sensibles a ne pas laisser
# ouvertes a n'importe qui). Definir APP_PASSWORD dans l'environnement avant
# de deployer publiquement.
APP_PASSWORD = os.environ.get("APP_PASSWORD")
if not APP_PASSWORD:
    APP_PASSWORD = secrets.token_urlsafe(12)
    logger.warning(
        "APP_PASSWORD n'est pas defini. Mot de passe genere pour cette session: %s",
        APP_PASSWORD,
    )

known_face_encodings = []
known_face_names = []
recognized_faces = set()
face_recognition_active = False

DOWNSCALE = 0.25  # facteur de reduction avant detection (vitesse)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("authenticated"):
            return jsonify({"error": "authentication required"}), 401
        return view(*args, **kwargs)

    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    data = request.get_json(silent=True) or request.form
    password = data.get("password", "")
    if secrets.compare_digest(password, APP_PASSWORD):
        session["authenticated"] = True
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "Mot de passe incorrect"}), 401


@app.route("/logout", methods=["POST"])
def logout():
    session.pop("authenticated", None)
    return jsonify({"ok": True})


def load_known_faces():
    """Charge et encode tous les visages connus du dossier attendance/."""
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []

    attendance_dir = app.config["UPLOAD_FOLDER"]
    if not os.path.exists(attendance_dir):
        os.makedirs(attendance_dir)

    image_files = [
        f for f in os.listdir(attendance_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for image_file in image_files:
        try:
            image_path = os.path.join(attendance_dir, image_file)
            image = face_recognition.load_image_file(image_path)

            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

            face_encodings = face_recognition.face_encodings(image)

            if face_encodings:
                known_face_encodings.append(face_encodings[0])
                name = os.path.splitext(image_file)[0]
                known_face_names.append(name)
                logger.info("Visage encode: %s", name)
            else:
                logger.warning("Aucun visage trouve dans %s", image_file)

        except Exception as exc:
            logger.error("Erreur en traitant %s: %s", image_file, exc)


def save_recognized_face(frame, name, face_location):
    """Sauvegarde le visage reconnu avec horodatage."""
    try:
        save_dir = "recognized_faces"
        person_dir = os.path.join(save_dir, name)
        os.makedirs(person_dir, exist_ok=True)

        top, right, bottom, left = face_location
        margin = 30
        face_img = frame[
            max(0, top - margin) : min(frame.shape[0], bottom + margin),
            max(0, left - margin) : min(frame.shape[1], right + margin),
        ]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.jpg"
        filepath = os.path.join(person_dir, filename)
        cv2.imwrite(filepath, face_img)
        logger.info("Visage reconnu sauvegarde: %s", filepath)

    except Exception as exc:
        logger.error("Erreur en sauvegardant le visage reconnu: %s", exc)


def mark_attendance(name):
    """Marque la presence d'une personne reconnue (une fois par jour)."""
    now = datetime.now()
    date_string = now.strftime("%Y-%m-%d")
    time_string = now.strftime("%H:%M:%S")

    attendance_file = "Attendance.csv"
    if not os.path.exists(attendance_file):
        with open(attendance_file, "w", encoding="utf-8") as f:
            f.write("Name,Date,Time\n")

    with open(attendance_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        names_today = [line.split(",")[0] for line in lines if date_string in line]

    if name not in names_today and name not in recognized_faces:
        with open(attendance_file, "a", encoding="utf-8") as f:
            f.write(f"{name},{date_string},{time_string}\n")
        recognized_faces.add(name)
        logger.info("Presence marquee pour %s", name)


@app.route("/")
def index():
    if not session.get("authenticated"):
        return render_template("login.html")
    return render_template("index.html")


@app.route("/process_frame", methods=["POST"])
@login_required
def process_frame():
    """Recoit une frame (base64 JPEG) du navigateur, renvoie les visages detectes."""
    global face_recognition_active

    data = request.get_json(silent=True) or {}
    image_data = data.get("image", "")

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        frame_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.error("Frame invalide recue: %s", exc)
        return jsonify({"error": "invalid frame"}), 400

    if frame is None:
        return jsonify({"error": "invalid frame"}), 400

    if not face_recognition_active:
        return jsonify({"faces": [], "active": False})

    small_frame = cv2.resize(frame, (0, 0), fx=DOWNSCALE, fy=DOWNSCALE)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    results = []
    scale = 1 / DOWNSCALE

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]
            mark_attendance(name)

        top, right, bottom, left = [int(v * scale) for v in face_location]

        if name != "Unknown":
            save_recognized_face(frame, name, (top, right, bottom, left))

        results.append({"name": name, "top": top, "right": right, "bottom": bottom, "left": left})

    return jsonify({"faces": results, "active": True})


@app.route("/toggle_recognition", methods=["POST"])
@login_required
def toggle_recognition():
    global face_recognition_active
    face_recognition_active = not face_recognition_active
    return jsonify({"active": face_recognition_active})


@app.route("/upload_face", methods=["POST"])
@login_required
def upload_face():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    allowed_ext = (".jpg", ".jpeg", ".png")
    if not file.filename.lower().endswith(allowed_ext):
        return jsonify({"error": "Seuls les fichiers jpg/jpeg/png sont acceptes"}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    load_known_faces()

    return jsonify({"message": "Fichier televerse avec succes"})


@app.route("/get_attendance")
@login_required
def get_attendance():
    attendance_file = "Attendance.csv"

    if not os.path.exists(attendance_file):
        with open(attendance_file, "w", encoding="utf-8") as f:
            f.write("Name,Date,Time\n")
        return jsonify([])

    try:
        with open(attendance_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        with open(attendance_file, "r", encoding="latin-1") as f:
            lines = f.readlines()

    attendance = []
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) >= 3:
            attendance.append({"name": parts[0], "date": parts[1], "time": parts[2]})

    return jsonify(attendance)


@app.route("/export_attendance", methods=["GET"])
@login_required
def export_attendance():
    try:
        import pandas as pd
        from io import BytesIO

        df = pd.read_csv("Attendance.csv")

        output = BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            df.to_excel(writer, sheet_name="Attendance", index=False)
            workbook = writer.book
            worksheet = writer.sheets["Attendance"]

            header_format = workbook.add_format(
                {"bold": True, "bg_color": "#4a90e2", "font_color": "white"}
            )
            for col_num, value in enumerate(df.columns.values):
                worksheet.write(0, col_num, value, header_format)

            for i, col in enumerate(df.columns):
                max_length = max(df[col].astype(str).apply(len).max(), len(col)) + 2
                worksheet.set_column(i, i, max_length)

        output.seek(0)
        return app.response_class(
            output.getvalue(),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment;filename=attendance_report.xlsx"},
        )
    except Exception as exc:
        logger.error("Erreur export: %s", exc)
        return jsonify({"error": "Failed to export attendance data"}), 500


@app.route("/clear_attendance", methods=["POST"])
@login_required
def clear_attendance():
    try:
        with open("Attendance.csv", "w", encoding="utf-8") as f:
            f.write("Name,Date,Time\n")

        if os.path.exists("recognized_faces"):
            shutil.rmtree("recognized_faces")

        recognized_faces.clear()

        return jsonify({"message": "Presences et photos effacees avec succes"})
    except Exception as exc:
        logger.error("Erreur clear_attendance: %s", exc)
        return jsonify({"error": "Erreur lors de l'effacement des donnees"}), 500


@app.route("/get_stats")
@login_required
def get_stats():
    try:
        import pandas as pd
        from collections import Counter

        df = pd.read_csv("Attendance.csv")

        return jsonify(
            {
                "total_records": len(df),
                "unique_people": len(df["Name"].unique()) if len(df) else 0,
                "dates": len(df["Date"].unique()) if len(df) else 0,
                "attendance_by_date": dict(Counter(df["Date"])) if len(df) else {},
                "recent_records": df.tail(5).to_dict("records"),
            }
        )
    except Exception as exc:
        logger.error("Erreur get_stats: %s", exc)
        return jsonify({"error": "Failed to get statistics"}), 500


@app.route("/recognized_faces/<name>/<filename>")
@login_required
def serve_face_image(name, filename):
    return send_from_directory(os.path.join("recognized_faces", name), filename)


if __name__ == "__main__":
    load_known_faces()
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
