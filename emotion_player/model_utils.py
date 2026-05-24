import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from keras import Input
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from keras.models import Sequential

from emotion_player.config import INPUT_SHAPE, NUM_CLASSES

tf.get_logger().setLevel("ERROR")


def build_emotion_model():
    model = Sequential()
    model.add(Input(shape=INPUT_SHAPE))
    model.add(Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(256, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(NUM_CLASSES, activation="softmax"))
    return model


def load_emotion_model(model_path):
    """Load either a full Keras model or a weights-only checkpoint."""
    if os.path.exists(model_path):
        try:
            return tf.keras.models.load_model(model_path, compile=False)
        except (OSError, ValueError, TypeError) as e:
            # If full-model load fails, try to build the expected model and
            # load weights. If loading weights fails due to shape/layer
            # mismatches, attempt a name-based load and otherwise fall back
            # to returning the freshly built model so the app can still run.
            model = build_emotion_model()
            try:
                model.load_weights(model_path)
                return model
            except ValueError:
                try:
                    model.load_weights(model_path, by_name=True)
                    print("Warning: loaded weights by name; some layers may be missing or mismatched.")
                    return model
                except Exception:
                    print("Warning: failed to load weights from", model_path, "— returning uninitialized model.")
                    return model

    return build_emotion_model()


def get_model_input_spec(model):
    """Return (height, width, channels) for the loaded model."""
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) != 4:
        return INPUT_SHAPE

    _, height, width, channels = input_shape
    height = height or INPUT_SHAPE[0]
    width = width or INPUT_SHAPE[1]
    channels = channels or INPUT_SHAPE[2]
    return height, width, channels
