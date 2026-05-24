# MusicForMood

MusicForMood is a webcam-based emotion music recommender. It detects a face from the live camera stream, classifies the visible emotion with a CNN model, locks the result for the session, and then surfaces matching songs with quick playback actions for Spotify and YouTube.

The CNN model in this project was trained on the FER2013 dataset from Kaggle.

<p align="center">
  <img src="Screenshot%20(213).png" alt="MusicForMood home screen showing live webcam emotion detection and playback controls" width="100%">
</p>

## What It Does

- Detects facial emotion from a live webcam feed.
- Uses a CNN emotion classifier trained on FER2013-style labels.
- Applies a short recognition window and frame voting so the result is more stable.
- Shows a matching music table for the locked emotion.
- Provides direct playback actions for Spotify and YouTube.
- Lets you retry recognition without restarting the app.

## Dataset Used

The emotion classifier was trained on the FER2013 facial expression dataset from Kaggle.

Training data characteristics:

- Grayscale facial images.
- Seven emotion classes in the original FER2013 label set.
- 48x48 image input format.

Why this matters:

- It matches the CNN input pipeline used by the app.
- It keeps the emotion labels consistent with the inference code.
- It makes retraining easier if you want to improve the model later.

## How It Works

1. `app.py` starts the Flask app and serves the UI, emotion state, and playback routes.
2. `emotion_player/camera.py` captures webcam frames, detects faces with Haar cascades, and runs the emotion model.
3. The frame is cropped, padded, resized to 48x48, converted to grayscale, and normalized before inference.
4. The CNN model predicts the emotion and the app locks the final label after the recognition window completes.
5. The locked emotion is mapped to a curated recommendation list from the CSV files in `songs/`.
6. The UI lets you open the detected mood in Spotify, open a matching YouTube result, or retry the recognition.

## Features

- Real-time webcam emotion recognition.
- CNN-based classification pipeline.
- Emotion lock for a cleaner user experience.
- Spotify and YouTube playback buttons with a compact home screen layout.
- Simple, dark, responsive UI built around the webcam view and music table.
- Project description block to fill the left panel and keep the page balanced.

## Preview

<p align="center">
  <img src="Screenshot%20(213).png" alt="MusicForMood UI preview" width="100%">
</p>

*Main MusicForMood screen with the webcam feed, detected emotion, playback buttons, and music recommendations.*

## Setup

1. Install dependencies from `requirements.txt`.
2. Make sure the model file `model.h5` is present in the project root.
3. Run the app:

```bash
python app.py
```

4. Open the local address shown in the terminal, usually `http://127.0.0.1:5000`.

## Optional Environment Variables

If you want Spotify search and playlist lookup to use your own credentials, set:

- `SPOTIFY_CLIENT_ID`
- `SPOTIFY_CLIENT_SECRET`

If you later want to switch playback behavior, check the route logic in `app.py` and the helper functions in `emotion_player/spotify_utils.py`.

## Key Files

- `app.py` coordinates the Flask routes and playback actions.
- `emotion_player/camera.py` handles webcam capture, face detection, emotion inference, and recognition locking.
- `emotion_player/model_utils.py` defines and loads the CNN model.
- `emotion_player/config.py` stores shared paths, labels, and inference settings.
- `emotion_player/spotify_utils.py` handles Spotify search and recommendation helpers.
- `templates/index.html` contains the home page layout and button behavior.
- `static/css/style.css` contains the modern dark theme and compact UI styling.
- `songs/` contains the emotion-based recommendation CSV files.

## Model Training

If you retrain the model, use the FER2013 dataset from Kaggle and keep the output class order aligned with `emotion_player/config.py`. Save the final weights as `model.h5` in the project root.

Recommended training practices:

- Use the FER2013 label order.
- Normalize pixel values to the 0-1 range.
- Use augmentation and early stopping.
- Keep the image input shape at 48x48 grayscale unless you update the full inference pipeline.

## Notes

- YouTube playback opens a matching result page rather than playing inline.
- Spotify playback also opens the matching result flow based on the detected emotion.
- The recommendation table still comes from the CSV files under `songs/`.
- The UI is intentionally compact so the playback controls stay visible above the music list.
