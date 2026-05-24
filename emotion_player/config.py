import os

MODEL_PATH = os.environ.get("EMOTION_MODEL_PATH", "model.h5")
FACE_CASCADE_PATH = "haarcascade_frontalface_default.xml"
INPUT_SHAPE = (48, 48, 1)
NUM_CLASSES = 5
ENABLE_SPOTIFY_PLAYBACK = os.environ.get("ENABLE_SPOTIFY_PLAYBACK", "false").lower() in {"1", "true", "yes", "on"}

# Inference-side enhancements
ENABLE_CLAHE = os.environ.get("ENABLE_CLAHE", "true").lower() in {"1", "true", "yes", "on"}
ENABLE_TTA = os.environ.get("ENABLE_TTA", "true").lower() in {"1", "true", "yes", "on"}
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.35"))
TTA_FLIPS = True

EMOTION_LABELS = {
    0: "Angry",
    1: "Happy",
    2: "Neutral",
    3: "Sad",
    4: "Surprise",
}

MUSIC_CSVS = {
    0: "songs/angry.csv",
    1: "songs/happy.csv",
    2: "songs/neutral.csv",
    3: "songs/sad.csv",
    4: "songs/surprised.csv",
}
