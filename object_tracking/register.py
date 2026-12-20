import os
import json
import cv2
import numpy as np

from yolox_ex import create_detector, detect_frame
from strongsort_ex import create_tracker, preprocess


# ======================
# Parameters
# ======================

IMAGE_DIR = "reid_index"
OUTPUT_PATH = "reid_index.json"

TARGET_CLASSES = ["person", "bicycle"]

PERSON_ID = "PERSON_001"

YOLO_ENV_ID = 0

# cyclist判定の距離条件（monitor4.pyと同じ）
CYCLIST_DISTANCE_THRESHOLD = 200


# ======================
# Cyclist BBox detection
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

    # ======================
    # Cyclist detection
    # ======================

    cyclist_bboxes = []

    for person in persons:

        px1 = int(person.x * frame.shape[1])
        py1 = int(person.y * frame.shape[0])

        px2 = int(
            (person.x + person.w) * frame.shape[1]
        )

        py2 = int(
            (person.y + person.h) * frame.shape[0]
        )

        # clamp
        px1 = max(0, px1)
        py1 = max(0, py1)

        px2 = min(frame.shape[1], px2)
        py2 = min(frame.shape[0], py2)

        if px2 <= px1 or py2 <= py1:
            continue

        # ======================
        # nearby bicycle check
        # ======================

        is_cyclist = False

        person_center_x = (px1 + px2) / 2
        person_center_y = (py1 + py2) / 2

        for bicycle in bicycles:

            bx1 = int(
                bicycle.x * frame.shape[1]
            )

            by1 = int(
                bicycle.y * frame.shape[0]
            )

            bx2 = int(
                (bicycle.x + bicycle.w) * frame.shape[1]
            )

            by2 = int(
                (bicycle.y + bicycle.h) * frame.shape[0]
            )

            bicycle_center_x = (bx1 + bx2) / 2
            bicycle_center_y = (by1 + by2) / 2

            dist = np.sqrt(
                (person_center_x - bicycle_center_x) ** 2
                +
                (person_center_y - bicycle_center_y) ** 2
            )

            if dist < CYCLIST_DISTANCE_THRESHOLD:

                is_cyclist = True
                break

        if not is_cyclist:
            continue

        # ======================
        # current_bbox
        # ======================

        current_bbox = [
            px1,
            py1,
            px2 - px1,
            py2 - py1
        ]

        cyclist_bboxes.append(current_bbox)

    return cyclist_bboxes


# ======================
# Main
# ======================

def main():

    print("Initializing YOLOX...")

    detector = create_detector(
        env_id=YOLO_ENV_ID
    )

    print("Initializing StrongSORT ReID model...")

    tracker, reid_net = create_tracker()

    registered_features = []

    image_files = [
        "frame_001.jpg",
        "frame_002.jpg",
        "frame_003.jpg",
        "frame_005.jpg",
    ]
    
    # ======================
    # Process images
    # ======================

    for image_name in image_files:

        image_path = os.path.join(
            IMAGE_DIR,
            image_name
        )

        print("\nProcessing:", image_path)

        frame = cv2.imread(image_path)

        if frame is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        # ======================
        # Cyclist detection
        # ======================

        cyclist_bboxes = detect_cyclist_bbox(
            detector,
            frame
        )

        if len(cyclist_bboxes) == 0:
            raise RuntimeError(
                f"Cyclist not detected: {image_name}"
            )

        if len(cyclist_bboxes) > 1:
            raise RuntimeError(
                f"Multiple cyclists detected: {image_name}"
            )

        # ======================
        # current -> suspect
        # ======================

        current_bbox = cyclist_bboxes[0]

        suspect_bbox = current_bbox

        print("Current BBox:", current_bbox)
        print("Suspect BBox:", suspect_bbox)

        # ======================
        # ReID feature extraction
        # ======================

        x, y, w, h = suspect_bbox

        crop = frame[
            max(0, int(y)):max(0, int(y + h)),
            max(0, int(x)):max(0, int(x + w))
        ]

        if crop.size == 0:
            raise RuntimeError(
                f"Invalid crop: {image_name}"
            )

        feature_input = preprocess(crop)

        output = reid_net.predict([feature_input])

        feature = output[0][0]

        registered_features.append({
            "image": image_name,
            "bbox": suspect_bbox,
            "feature": feature.tolist()
        })

        print(
            "ReID feature shape:",
            feature.shape
        )

    # ======================
    # Save Index
    # ======================

    registered_index = {
        PERSON_ID: {
            "features": registered_features
        }
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            registered_index,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n======================")
    print("Index registration completed")
    print("======================")

    print("Person ID:", PERSON_ID)
    print("Registered images:", len(registered_features))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
