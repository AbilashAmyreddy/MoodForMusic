import time
from collections import Counter
from threading import Thread

import cv2
import numpy as np
import pandas as pd

from emotion_player.config import (
    EMOTION_LABELS,
    FACE_CASCADE_PATH,
    MODEL_PATH,
    MUSIC_CSVS,
    ENABLE_CLAHE,
    ENABLE_TTA,
    CONFIDENCE_THRESHOLD,
    TTA_FLIPS,
)
from emotion_player.model_utils import get_model_input_spec, load_emotion_model
from emotion_player.spotify_utils import get_spotify_client


face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

emotion_model = load_emotion_model(MODEL_PATH)
MODEL_HEIGHT, MODEL_WIDTH, MODEL_CHANNELS = get_model_input_spec(emotion_model)

cv2.ocl.setUseOpenCL(False)

last_frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
show_text = [None]


class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        Thread(target=self.update, args=()).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True


class VideoCamera(object):
    def __init__(self):
        self.cap1 = WebcamVideoStream(src=0).start()
        self.session_start = time.time()
        self.recognition_window = 5.0
        self.final_emotion_index = None
        self.prediction_history = []
        self.prediction_scores = []
        self.last_logged_status = None

    def open_media_delayed(self, url):
        import webbrowser

        time.sleep(3)
        webbrowser.open(url)

    def reset_recognition(self):
        self.session_start = time.time()
        self.final_emotion_index = None
        self.prediction_history = []
        self.prediction_scores = []
        self.last_logged_status = None
        show_text[0] = None

    def search_spotify(self, emotion_label):
        try:
            sp = get_spotify_client()
            results = sp.search(q=f"{emotion_label} songs", type="playlist,track", limit=1)

            playlists = results.get("playlists", {}).get("items", [])
            if playlists:
                item = playlists[0]
                return item.get("external_urls", {}).get("spotify"), item.get("name", emotion_label)

            tracks = results.get("tracks", {}).get("items", [])
            if tracks:
                item = tracks[0]
                return item.get("external_urls", {}).get("spotify"), item.get("name", emotion_label)
        except Exception:
            return None, None

        return None, None

    @staticmethod
    def _expand_face_box(x, y, w, h, image_width, image_height, padding=0.18):
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(image_width, x + w + pad_w)
        y2 = min(image_height, y + h + pad_h)
        return x1, y1, x2 - x1, y2 - y1

    @staticmethod
    def _draw_status_overlay(image, text, subtext=None, box_color=(10, 10, 10), text_color=(255, 255, 255)):
        overlay = image.copy()
        height, width = image.shape[:2]
        box_top = int(height * 0.04)
        box_left = int(width * 0.04)
        box_right = int(width * 0.62)
        box_bottom = int(height * 0.17)
        cv2.rectangle(overlay, (box_left, box_top), (box_right, box_bottom), box_color, -1)
        cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)
        cv2.putText(image, text, (box_left + 18, box_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, text_color, 2, cv2.LINE_AA)
        if subtext:
            cv2.putText(image, subtext, (box_left + 18, box_top + 63), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)

    def _finalize_emotion(self):
        if self.final_emotion_index is not None:
            return self.final_emotion_index

        if not self.prediction_history:
            return None

        votes = Counter(self.prediction_history)
        best_index, _ = votes.most_common(1)[0]
        self.final_emotion_index = best_index
        show_text[0] = best_index
        return best_index

    def get_frame(self):
        global last_frame1

        image = self.cap1.read()
        if image is None:
            return b"", pd.DataFrame()

        image = cv2.resize(image, (600, 500))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_rects = face_cascade.detectMultiScale(gray, 1.3, 5)
        current_time = time.time()
        elapsed = current_time - self.session_start
        recognition_active = self.final_emotion_index is None

        try:
            if self.final_emotion_index is not None:
                df1 = pd.read_csv(MUSIC_CSVS[self.final_emotion_index])
                df1 = df1[["Name", "Album", "Artist"]].head(15)
            else:
                df1 = pd.DataFrame(columns=["Name", "Album", "Artist"])
        except FileNotFoundError:
            df1 = pd.DataFrame(columns=["Name", "Album", "Artist"])

        for (x, y, w, h) in face_rects:
            x, y, w, h = self._expand_face_box(x, y, w, h, gray.shape[1], gray.shape[0])
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 140), 2)
            roi_gray = gray[y:y + h, x:x + w]
            if roi_gray.size == 0:
                continue
            # Apply CLAHE / histogram equalization to improve contrast in low-light
            proc = roi_gray
            if ENABLE_CLAHE:
                try:
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    proc = clahe.apply(proc)
                except Exception:
                    proc = roi_gray

            def _prepare(img):
                r = cv2.resize(img, (MODEL_WIDTH, MODEL_HEIGHT)).astype("float32") / 255.0
                return np.expand_dims(r, axis=(0, -1))

            if recognition_active:
                try:
                    # Test-time augmentation: original + horizontal flip
                    batch = [_prepare(proc)]
                    if ENABLE_TTA and TTA_FLIPS:
                        flipped = cv2.flip(proc, 1)
                        batch.append(_prepare(flipped))

                    batch_in = np.vstack(batch)
                    preds = emotion_model.predict(batch_in, verbose=0)
                    avg_pred = np.mean(preds, axis=0)
                    maxindex = int(np.argmax(avg_pred).item())
                    confidence = float(np.max(avg_pred))

                    # Only accept predictions above confidence threshold
                    if confidence >= CONFIDENCE_THRESHOLD:
                        self.prediction_history.append(maxindex)
                        self.prediction_scores.append(confidence)
                        show_text[0] = maxindex
                except Exception:
                    # Fallback to previous safe behavior
                    try:
                        small = cv2.resize(roi_gray, (MODEL_WIDTH, MODEL_HEIGHT)).astype("float32") / 255.0
                        small = np.expand_dims(small, axis=(0, -1))
                        prediction = emotion_model.predict(small, verbose=0)[0]
                        maxindex = int(np.argmax(prediction).item())
                        confidence = float(np.max(prediction))
                        self.prediction_history.append(maxindex)
                        self.prediction_scores.append(confidence)
                        show_text[0] = maxindex
                    except Exception:
                        pass

        if recognition_active:
            if elapsed < self.recognition_window:
                self._draw_status_overlay(
                    image,
                    "Recognising the emotion",
                    f"Analyzing for {max(0, self.recognition_window - elapsed):.1f}s",
                    box_color=(12, 12, 12),
                )
            else:
                final_index = self._finalize_emotion()
                if final_index is None:
                    self.session_start = time.time()
                    self.prediction_history.clear()
                    self.prediction_scores.clear()
                    self._draw_status_overlay(
                        image,
                        "Recognising the emotion",
                        "No clear face detected. Trying again.",
                        box_color=(45, 26, 10),
                    )
                else:
                    current_emotion = EMOTION_LABELS[final_index]
                    self._draw_status_overlay(
                        image,
                        f"Emotion recognised: {current_emotion}",
                        "Analysis locked for this session.",
                        box_color=(9, 36, 24),
                        text_color=(235, 255, 245),
                    )

                    if self.last_logged_status != current_emotion:
                        self.last_logged_status = current_emotion
                        print(f"INFO: Emotion '{current_emotion}' recognised and locked.")

        else:
            current_emotion = EMOTION_LABELS[self.final_emotion_index]
            self._draw_status_overlay(
                image,
                f"Emotion recognised: {current_emotion}",
                "Analysis locked for this session.",
                box_color=(9, 36, 24),
                text_color=(235, 255, 245),
            )

        last_frame1 = image.copy()
        ret, jpeg = cv2.imencode('.jpg', last_frame1)
        return jpeg.tobytes(), df1


def music_rec():
    try:
        if show_text[0] is None:
            return pd.DataFrame(columns=["Name", "Album", "Artist"])

        df = pd.read_csv(MUSIC_CSVS[show_text[0]])
        return df[["Name", "Album", "Artist"]].head(15)
    except FileNotFoundError:
        return pd.DataFrame(columns=["Name", "Album", "Artist"])
