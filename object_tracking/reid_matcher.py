import json
import cv2
import numpy as np


# ======================
# Parameters
# ======================

INDEX_PATH = "reid_index.json"
TEST_IMAGE_PATH = "test_frame/test_001.jpg"

# 仮の初期閾値
COSINE_THRESHOLD = 0.96


# ======================
# Cosine Similarity
# ======================

def cosine_similarity(a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    a = a / (np.linalg.norm(a) + 1e-6)
    b = b / (np.linalg.norm(b) + 1e-6)

    return float(np.dot(a, b))


# ======================
# Load ReID Index
# ======================

def load_reid_index(index_path=INDEX_PATH):

    with open(index_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    registered_index = {}

    for person_id, info in data.items():

        registered_index[person_id] = []

        for item in info["features"]:

            feature = np.asarray(
                item["feature"],
                dtype=np.float32
            )

            registered_index[person_id].append({
                "image": item["image"],
                "feature": feature
            })

    print("ReID Index loaded")

    for person_id, features in registered_index.items():
        print(
            f"{person_id}: {len(features)} features"
        )

    return registered_index


# ======================
# Match ReID Feature
# ======================

def match_reid(detected_feature, registered_index):

    best_person_id = None
    best_score = -1.0
    best_image = None

    for person_id, registered_features in registered_index.items():

        for item in registered_features:

            registered_feature = item["feature"]

            similarity = cosine_similarity(
                detected_feature,
                registered_feature
            )

            print(
                f"{person_id} / {item['image']}: "
                f"{similarity:.4f}"
            )

            if similarity > best_score:

                best_score = similarity
                best_person_id = person_id
                best_image = item["image"]

    # ======================
    # Match decision
    # ======================

    if (
        best_person_id is not None
        and best_score >= COSINE_THRESHOLD
    ):

        return {
            "person_id": best_person_id,
            "similarity": best_score,
            "matched_image": best_image,
            "matched": True
        }

    return {
        "person_id": "Unknown",
        "similarity": best_score,
        "matched_image": best_image,
        "matched": False
    }

# ===========================
# Test
# ===========================

if __name__ == "__main__":

    registered_index = load_reid_index()

    print("\nReID comparison test")

    from yolox_ex import create_detector, detect_frame
    from strongsort_ex import create_tracker, preprocess

    detector = create_detector(env_id=0)
    tracker, reid_net = create_tracker()

    # Load test image
    frame = cv2.imread(TEST_IMAGE_PATH)

    if frame is None:
        raise RuntimeError("Cannot read test_images")

    # YOLOX detection
    objs = detect_frame(
        detector,
        frame,
        target_classes=["person", "bicycle"]
    )

    persons = []
    bicycles = []

    for obj in objs:
        label = int(obj.category)

        if label == 0:
            persons.append(obj)
        elif label == 1:
            bicycles.append(obj)

    # Cyclist detection (register.pyと同じロジック)
    suspect_bbox = None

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

        suspect_bbox = current_bbox
        break

    if suspect_bbox is None:
        raise RuntimeError("Cyclist not detected")

    print("Current BBox:", current_bbox)
    print("Suspect BBox:", suspect_bbox)

    # ReID feature extraction
    x, y, w, h = suspect_bbox

    crop = frame[y:y + h, x:x + w]

    if crop.size == 0:
        raise RuntimeError("Invalid crop")

    feature_input = preprocess(crop)

    output = reid_net.predict([feature_input])
    detected_feature = output[0][0]

    print("ReID feature shape:", detected_feature.shape)

    # Compare with registered Index
    result = match_reid(
        detected_feature,
        registered_index
    )

    print("\nFinal Result:")
    print(result)
