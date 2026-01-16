import cv2
import numpy as np
import os
import random
import pygame
import time
import webbrowser
from collections import deque
from tensorflow.keras.models import load_model
from googleapiclient.discovery import build

# ==================== INITIAL SETUP ====================
pygame.mixer.init()

MODEL_PATH = "emotion_model.h5"

# music folders main
MUSIC_PATH = {
    "Angry": "Music/Angry",
    "Happy": "Music/Happy",
    "Sad": "Music/Sad",
    "Neutral": "Music/Neutral"
}

# YouTube API Key only for recommendation
YOUTUBE_API_KEY = "youtube_API_Key_or_another_music_plateform"

# Emotion --> Youtube Search
YOUTUBE_QUERY = {
    "Happy": "happy mood songs bollywood",
    "Sad": "sad emotional songs",
    "Angry": "angry workout motivation music",
    "Neutral": "Bhojpuri Songs"
}

# Load emotion model
model = load_model(MODEL_PATH, compile=False)

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

emotion_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happy', 'Sad', 'Surprise', 'Neutral'
]

emotion_history = deque(maxlen=7)
current_emotion = None

# Stability & control variables
last_emotion = None
emotion_start_time = time.time()
youtube_opened = False   # 🔒 prevents tab switching

# ==================== MUSIC FUNCTIONS ====================
def play_local_music(emotion):
    global current_emotion

    if emotion == current_emotion:
        return

    current_emotion = emotion
    pygame.mixer.music.stop()

    if emotion not in MUSIC_PATH or not os.path.exists(MUSIC_PATH[emotion]):
        return

    songs = os.listdir(MUSIC_PATH[emotion])
    if not songs:
        return

    song = random.choice(songs)
    pygame.mixer.music.load(os.path.join(MUSIC_PATH[emotion], song))
    pygame.mixer.music.play(-1)

def play_youtube_music_once(emotion):
    global youtube_opened

    if youtube_opened:
        return

    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        request = youtube.search().list(
            q=YOUTUBE_QUERY[emotion],
            part="snippet",
            type="video",
            maxResults=1
        )
        response = request.execute()
        video_id = response["items"][0]["id"]["videoId"]
        url = f"https://www.youtube.com/watch?v={video_id}"

        # with the help of this the tab changes only one time 
        webbrowser.open(url, new=0)
        youtube_opened = True

    except:
        pass

# ==================== UI HELPERS ====================
def draw_confidence_bar(frame, confidence, emotion):
    x, y = 30, 420
    bar_width = int(confidence * 300)

    cv2.rectangle(frame, (x, y), (x + 300, y + 25), (50, 50, 50), 2)
    cv2.rectangle(frame, (x, y), (x + bar_width, y + 25), (0, 255, 0), -1)

    cv2.putText(
        frame,
        f"{emotion} Confidence: {int(confidence * 100)}%",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

# ==================== MAIN LOOP ====================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    detected_emotion = "Neutral"
    confidence = 0.0

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            roi = cv2.resize(face, (64, 64))
        except:
            continue

        roi = roi.astype("float32") / 255.0
        roi = np.expand_dims(roi, axis=-1)
        roi = np.expand_dims(roi, axis=0)

        preds = model.predict(roi, verbose=0)[0]
        confidence = np.max(preds)
        emotion_index = np.argmax(preds)
        detected_emotion = emotion_labels[emotion_index]

        # Confidence threshold
        if confidence < 0.45:
            detected_emotion = "Neutral"

        # Unsupported emotions → Neutral
        if detected_emotion not in MUSIC_PATH:
            detected_emotion = "Neutral"

        # Emotion smoothing
        emotion_history.append(detected_emotion)
        detected_emotion = max(set(emotion_history), key=emotion_history.count)

        # ===== STABILITY CHECK (3 SECONDS) =====
        if detected_emotion == last_emotion:
            if time.time() - emotion_start_time >= 3:
                play_local_music(detected_emotion)
                play_youtube_music_once(detected_emotion)
        else:
            last_emotion = detected_emotion
            emotion_start_time = time.time()

        # UI drawing
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            detected_emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        draw_confidence_bar(frame, confidence, detected_emotion)

    cv2.imshow("Emotion Based Music Recommendation System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================== CLEANUP ====================
cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
