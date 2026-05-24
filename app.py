from urllib.parse import quote_plus

from flask import Flask, render_template, Response, jsonify, redirect
import flask.cli

from emotion_player.camera import VideoCamera, music_rec, show_text
from emotion_player.config import EMOTION_LABELS
from emotion_player.spotify_utils import search_best_result_for_emotion

flask.cli.show_server_banner = lambda *args, **kwargs: None

app = Flask(__name__)

headings = ("Name", "Album", "Artist")
camera_instance = None


def _get_camera_instance():
    global camera_instance
    if camera_instance is None:
        camera_instance = VideoCamera()
    return camera_instance


def _current_emotion_index():
    try:
        if show_text[0] is None:
            return None
        return int(show_text[0])
    except Exception:
        return None


def _read_recommendation_table():
    return music_rec().head(15)


def _build_music_query(frame, emotion_label):
    if frame is not None and not frame.empty:
        row = frame.iloc[0]
        parts = [str(row.get("Name", "")).strip(), str(row.get("Artist", "")).strip()]
        query = " ".join(part for part in parts if part)
        if query:
            return query
    return f"{emotion_label} songs"


def _spotify_destination(emotion_label, frame):
    try:
        result = search_best_result_for_emotion(emotion_label)
        if result and result.get("url"):
            return result.get("url")
    except Exception:
        pass

    query = _build_music_query(frame, emotion_label)
    return f"https://open.spotify.com/search/{quote_plus(query)}"


def _youtube_destination(emotion_label, frame):
    query = _build_music_query(frame, emotion_label)
    return f"https://music.youtube.com/search?q={quote_plus(query)}"


@app.route('/')
def index():
    return render_template('index.html', headings=headings, data=_read_recommendation_table(), emotion_labels=EMOTION_LABELS)


def gen(camera):
    while True:
        global df1
        frame, df1 = camera.get_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(gen(_get_camera_instance()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/t')
def gen_table():
    return _read_recommendation_table().to_json(orient='records')


@app.route('/emotion')
def current_emotion():
    idx = _current_emotion_index()
    if idx is None:
        return {"index": None, "label": "Recognising...", "ready": False}
    return {"index": idx, "label": EMOTION_LABELS.get(idx, "Unknown"), "ready": True}


@app.route('/play/<platform>')
def play_media(platform):
    idx = _current_emotion_index()
    if idx is None:
        return jsonify({"error": "emotion_not_ready"}), 409

    emotion_label = EMOTION_LABELS.get(idx, "Unknown")
    frame = _read_recommendation_table()

    if platform.lower() == 'spotify':
        destination = _spotify_destination(emotion_label, frame)
    elif platform.lower() == 'youtube':
        destination = _youtube_destination(emotion_label, frame)
    else:
        return jsonify({"error": "unsupported_platform"}), 404

    return redirect(destination, code=302)


@app.route('/media/<platform>')
def media_action(platform):
    idx = _current_emotion_index()
    if idx is None:
        return jsonify({"error": "emotion_not_ready", "url": None}), 409

    emotion_label = EMOTION_LABELS.get(idx, "Unknown")
    frame = _read_recommendation_table()

    if platform.lower() == 'spotify':
        destination = _spotify_destination(emotion_label, frame)
    elif platform.lower() == 'youtube':
        destination = _youtube_destination(emotion_label, frame)
    else:
        return jsonify({"error": "unsupported_platform", "url": None}), 404

    return jsonify({"platform": platform.lower(), "emotion": emotion_label, "url": destination})


@app.route('/retry', methods=['POST'])
def retry_recognition():
    camera = camera_instance
    if camera is not None:
        camera.reset_recognition()
    return jsonify({"ok": True})


@app.route('/favicon.ico')
def favicon():
    return ('', 204)


if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)
