import argparse
import cv2
import numpy as np
import json
import paho.mqtt.client as mqtt

from yolox_ex import create_detector, detect_frame
from strongsort_ex import create_tracker, update_tracker
from reid_matcher import load_reid_index, match_reid


# ======================
# Parameters
# ======================

YOLO_ENV_ID = 0

TARGET_CLASSES = ["person", "bicycle"]

MQTT_BROKER = "localhost"
MQTT_PORT = 1884
MQTT_TOPIC = "reid/match"


# ======================
# Cyclist Detection
# ======================

def detect_cyclist_bbox(detector, frame):

    objs = detect_frame(
        detector,
        frame,
        target_classes=TARGET_CLASSES
    )

    persons = []
    bicycles = []

    for obj in objs:
        label = int(obj.category)

        if label == 0:
            persons.append(obj)
        elif label == 1:
            bicycles.append(obj)

    for person in persons:

        px1 = int(person.x * frame.shape[1])
        py1 = int(person.y * frame.shape[0])
        px2 = int((person.x + person.w) * frame.shape[1])
        py2 = int((person.y + person.h) * frame.shape[0])

        px1 = max(0, px1)
        py1 = max(0, py1)
        px2 = min(frame.shape[1], px2)
        py2 = min(frame.shape[0], py2)

        if px2 <= px1 or py2 <= py1:
            continue

        person_center_x = (px1 + px2) / 2
        person_center_y = (py1 + py2) / 2

        is_cyclist = False

        for bicycle in bicycles:

            bx1 = int(bicycle.x * frame.shape[1])
            by1 = int(bicycle.y * frame.shape[0])
            bx2 = int((bicycle.x + bicycle.w) * frame.shape[1])
            by2 = int((bicycle.y + bicycle.h) * frame.shape[0])

            bicycle_center_x = (bx1 + bx2) / 2
            bicycle_center_y = (by1 + by2) / 2

            dist = np.sqrt(
                (person_center_x - bicycle_center_x) ** 2 +
                (person_center_y - bicycle_center_y) ** 2
            )

            if dist < 200:
                is_cyclist = True
                break

        if not is_cyclist:
            continue

        current_bbox = [
            px1, py1, px2 - px1, py2 - py1
        ]

        return current_bbox

    return None


# ======================
# Monitor
# ======================

def run_monitor(video_path, camera_id="A", display_queue=None):

    print(f"[{camera_id}] Initializing YOLOX...")
    detector = create_detector(env_id=YOLO_ENV_ID)

    print(f"[{camera_id}] Initializing StrongSORT...")
    tracker, reid_net = create_tracker()

    print(f"[{camera_id}] Loading ReID Index...")
    registered_index = load_reid_index()

    print(f"[{camera_id}] Connecting to MQTT...")

    mqtt_client = mqtt.Client()
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()

    print(f"[{camera_id}] MQTT connected")


    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    print(f"[{camera_id}] Video started: {video_path}")

    frame_count = 0

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print(f"[{camera_id}] Video ended")
                break

            frame_count += 1

            # ----------------------
            # Cyclist detection
            # ----------------------

            suspect_bbox = detect_cyclist_bbox(
                detector,
                frame
            )

            tracks = []

            if suspect_bbox is not None:

                # StrongSORT + ReID feature extraction
                tracks = update_tracker(
                    tracker,
                    reid_net,
                    frame,
                    suspect_bbox,
                    1.0
                )

            # ----------------------
            # ReID Index matching
            # ----------------------

            for track in tracks:

                track_id = track["track_id"]
                feature = track["feature"]

                result = match_reid(
                    feature,
                    registered_index
                )

                person_id = result["person_id"]
                similarity = result["similarity"]
                
                # ----------------------
                # MQTT Publish
                # ----------------------
                mqtt_data = {
                    "camera_id": camera_id,
                    "frame": frame_count,
                    "track_id": track_id,
                    "person_id": person_id,
                    "similarity": similarity,
                    "matched": result["matched"]
                }

                mqtt_client.publish(
                    MQTT_TOPIC,
                    json.dumps(mqtt_data),
                    qos=0
                )
                
                print(
                    f"[{camera_id}] "
                    f"Frame:{frame_count} "
                    f"Track:{track_id} "
                    f"Person:{person_id} "
                    f"Similarity:{similarity:.4f}"
                )

                # Draw tracking bbox
                x, y, w, h = map(int, track["bbox"])

                color = (
                    (0, 255, 0)
                    if result["matched"]
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                label = f"{person_id} {similarity:.3f}"

                cv2.putText(
                    frame,
                    label,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            # ----------------------
            # Send frame to main2.py
            # ----------------------
            if display_queue is not None:
                try:
                    display_queue.put_nowait((camera_id, frame.copy()))
                except:
                    pass

    finally:
        cap.release()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

# ======================
# Main
# ======================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-v", "--video",
        required=True,
        help="Input video file"
    )

    parser.add_argument(
        "--camera-id",
        default="A",
        help="Camera identifier"
    )

    args = parser.parse_args()

    run_monitor(
        args.video,
        args.camera_id
    )
