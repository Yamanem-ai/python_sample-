
import argparse
import cv2
import numpy as np
import json
import os
import time
from datetime import datetime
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

CAMERA_ID = "camera02"

VIDEO_PATH = "rtmp://localhost:1935/stream/camera02"

# Recording settings
RECORD_DIR = "recordings/camera02"
RECORD_FRAME_COUNT = 150

# Match reset interval
MATCH_RESET_INTERVAL = 1.0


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

def run_monitor(video_path, camera_id="camera02", display_queue=None):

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

    # ----------------------
    # Recording initialization
    # ----------------------

    os.makedirs(RECORD_DIR, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0 or fps > 120:
        fps = 30.0

    print(f"[{camera_id}] Recording FPS: {fps}")

    video_writer = None
    recording_start_time = None

    match_latched = False
    last_match_time = None

    frame_count = 0
    recording_frames = 0
    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print(f"[{camera_id}] Video ended")
                break

            frame_count += 1

            # ----------------------
            # Preserve original frame
            # ----------------------

            # Copy before AI processing and drawing.
            # This frame contains NO bounding boxes.

            raw_frame = frame.copy()

            # ----------------------
            # Cyclist detection
            # ----------------------

            suspect_bbox = detect_cyclist_bbox(
                detector,
                frame
            )

            tracks = []

            if suspect_bbox is not None:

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

            matched_this_frame = False

            person_id = None
            similarity = 0.0

            for track in tracks:

                track_id = track["track_id"]
                feature = track["feature"]

                result = match_reid(
                    feature,
                    registered_index
                )

                person_id = result["person_id"]
                similarity = result["similarity"]

                if result["matched"]:
                    matched_this_frame = True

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

                # ----------------------
                # Draw tracking bbox
                # ----------------------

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
            # Recording trigger
            # ----------------------

            current_time = time.monotonic()

            if matched_this_frame:

                last_match_time = current_time

                if not match_latched:

                    match_latched = True

                    if video_writer is None:

                        filename = (
                            f"{camera_id}_"
                            f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
                        )

                        output_path = os.path.join(
                            RECORD_DIR,
                            filename
                        )

                        height, width = raw_frame.shape[:2]

                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                        video_writer = cv2.VideoWriter(
                            output_path,
                            fourcc,
                            fps,
                            (width, height)
                        )

                        if video_writer.isOpened():
                            recorded_frames = 0
                            recording_start_time = current_time

                            print(
                                f"[{camera_id}] "
                                f"RECORDING START: {output_path}"
                            )

                        else:

                            print(
                                f"[{camera_id}] "
                                "ERROR: Cannot open VideoWriter"
                            )

                            video_writer.release()
                            video_writer = None
                            recording_start_time = None

            # Rearm after matching has disappeared
            elif (
                match_latched
                and last_match_time is not None
                and current_time - last_match_time > MATCH_RESET_INTERVAL
            ):

                match_latched = False
                last_match_time = None

            # ----------------------
            # Write original frames
            # ----------------------
            if video_writer is not None:
                video_writer.write(raw_frame)
                recorded_frames += 1

                if recorded_frames >= RECORD_FRAME_COUNT:
                    video_writer.release()
                    video_writer = None
                    recording_start_time = None
                    recorded_frames = 0

                    print(
                        f"[{camera_id}] "
                        "RECORDING COMPLETED"
                    )
                    
            # ----------------------
            # Display result
            # ----------------------

            if tracks:

                display_text = (
                    f"{camera_id} | "
                    f"Person: {person_id} | "
                    f"Similarity: {similarity:.4f} | "
                    f"Matched: {matched_this_frame}"
                )

            else:

                display_text = (
                    f"{camera_id} | No cyclist detected"
                )

            display_color = (
                (0, 255, 0)
                if matched_this_frame
                else (0, 0, 255)
            )

            cv2.putText(
                frame,
                display_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                display_color,
                2
            )

            cv2.namedWindow(
                "Camera02 ReID Monitor",
                cv2.WINDOW_NORMAL
            )

            cv2.resizeWindow(
                "Camera02 ReID Monitor",
                800,
                400
            )

            cv2.moveWindow(
                "Camera02 ReID Monitor",
                0,
                450
            )

            cv2.imshow(
                "Camera02 ReID Monitor",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # ----------------------
            # Send frame to main2.py
            # ----------------------

            if display_queue is not None:

                try:
                    display_queue.put_nowait(
                        (camera_id, frame.copy())
                    )

                except:
                    pass

    finally:

        if video_writer is not None:
            video_writer.release()

        cap.release()

        mqtt_client.loop_stop()
        mqtt_client.disconnect()

        cv2.destroyAllWindows()


# ======================
# Main
# ======================

if __name__ == "__main__":

    run_monitor(
        VIDEO_PATH,
        CAMERA_ID
    )
