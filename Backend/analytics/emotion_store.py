from collections import defaultdict
from datetime import datetime
import csv

emotion_counts = defaultdict(int)
emotion_timeline = []

def log_emotion(emotion):
    emotion_counts[emotion] += 1
    emotion_timeline.append({
        "emotion": emotion,
        "time": datetime.now().strftime("%H:%M:%S")
    })

def get_analytics():
    return {
        "counts": dict(emotion_counts),
        "timeline": emotion_timeline[-50:]
    }

def export_csv():
    with open("emotion_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Time", "Emotion"])
        for row in emotion_timeline:
            writer.writerow([row["time"], row["emotion"]])
