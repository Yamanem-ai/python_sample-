import sys
import time
from logging import getLogger

import ailia
import librosa
import numpy as np
import soundfile as sf
import requests
import sounddevice as sd
import json
import paho.mqtt.client as mqtt

# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, update_parser  # noqa: E402
from model_utils import check_and_download_models  # noqa: E402

logger = getLogger(__name__)

# ======================
# Parameters
# ======================

WEIGHT_LARGE_PATH = "emotion2vec_plus_large.onnx"
MODEL_LARGE_PATH = "emotion2vec_plus_large.onnx.prototxt"
WEIGHT_BASE_PATH = "emotion2vec_plus_base.onnx"
MODEL_BASE_PATH = "emotion2vec_plus_base.onnx.prototxt"
WEIGHT_SEED_PATH = "emotion2vec_plus_seed.onnx"
MODEL_SEED_PATH = "emotion2vec_plus_seed.onnx.prototxt"
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/emotion2vec/"

# tokens.txt of the emotion2vec+ models (English part)
LABELS = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
)

WAVE_PATH = "test.wav"
SAMPLE_RATE = 16000

# ======================
# MQTT Parameters
# ======================

MQTT_BROKER = "localhost"
MQTT_PORT = 1884
MQTT_TOPIC = "emotion/result"

mqtt_client = None

# ======================
# Arguemnt Parser Config
# ======================

parser = get_base_parser("emotion2vec", WAVE_PATH, None, input_ftype="audio")
parser.add_argument(
    "-m",
    "--model_type",
    metavar="MODEL_TYPE",
    default="large",
    choices=("large", "base", "seed"),
    help="model type: large | base | seed (emotion2vec+ large / base / seed)",
)
parser.add_argument("--onnx", action="store_true", help="execute onnxruntime version.")


parser.add_argument(
    "--mic",
    action="store_true",
    help="use microphone input",
)

parser.add_argument(
    "--mic_duration",
    type=float,
    default=3.0,
    help="microphone recording duration in seconds",
)
args = update_parser(parser)
# ======================
# Secondaty Functions
# ======================


def read_wave(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # multi channel -> mono
    if sr != SAMPLE_RATE:
        logger.info(f"resampling {sr}Hz -> {SAMPLE_RATE}Hz")
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    return np.ascontiguousarray(audio)
    
def send_to_mqtt(emotion_data):
    """
    Publish emotion recognition result to MQTT.
    """

    payload = json.dumps(emotion_data)

    result = mqtt_client.publish(
        MQTT_TOPIC,
        payload,
        qos=0
    )

    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        logger.info("MQTT: Published successfully.")
        logger.info("MQTT topic: %s", MQTT_TOPIC)
    else:
        logger.error("MQTT transmission failed: %s", result.rc)

# ======================
# Main functions
# ======================


def predict(net, audio):
    """audio: [T] -> scores [9]

    The waveform normalization, the feature extraction and the classification head
    are all inside the onnx. The first output (frame level embedding) is not used.
    """
    wav = audio[None]  # [1, T]
    if not args.onnx:
        output = net.predict([wav])
    else:
        output = net.run(None, {"wav": wav})

    scores = output[1][0]

    return scores

def process_audio(net, audio):
    # inference
    scores = predict(net, audio)

    order = np.argsort(scores)[::-1]
    emotion = LABELS[order[0]]
    confidence = float(scores[order[0]])

    logger.info("Emotion: %s" % emotion)
    logger.info("Confidence: %.4f" % confidence)

    emotion_data = {
        "emotion": emotion,
        "confidence": confidence,
    }

    for i, label in enumerate(LABELS):
        emotion_data[label] = float(scores[i])

    for i in order:
        logger.info("\t%-10s %.4f" % (LABELS[i], scores[i]))

    # Send results to MQTT
    send_to_mqtt(emotion_data)

def recognize_from_audio(net):
    # WAV file input
    for soundf_path in args.input:
        logger.info(soundf_path)

        audio = read_wave(soundf_path)

        logger.info("Start inference...")

        if args.benchmark:
            logger.info("BENCHMARK mode")
            total_time_estimation = 0

            for i in range(args.benchmark_count):
                start = int(round(time.time() * 1000))
                scores = predict(net, audio)
                end = int(round(time.time() * 1000))

                estimation_time = end - start

                logger.info(
                    "\tailia processing estimation time %d ms",
                    estimation_time,
                )

                if i != 0:
                    total_time_estimation += estimation_time

            if args.benchmark_count > 1:
                logger.info(
                    "\taverage time estimation %.2f ms",
                    total_time_estimation / (args.benchmark_count - 1),
                )

        else:
            process_audio(net, audio)

    logger.info("Script finished successfully.")


def recognize_from_microphone(net):
    logger.info("Start microphone input.")
    logger.info("Recording duration: %.1f seconds", args.mic_duration)
    logger.info("Press Ctrl+C to stop.")

    try:
        while True:
            logger.info("Recording...")

            audio = sd.rec(
                int(args.mic_duration * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
            )

            sd.wait()

            # Convert [T, 1] to [T]
            audio = audio.reshape(-1)
            audio = np.ascontiguousarray(audio)

            logger.info("Start inference...")

            start = time.time()
            process_audio(net, audio)
            elapsed = time.time() - start

            logger.info("Processing time: %.3f seconds", elapsed)

    except KeyboardInterrupt:
        logger.info("Microphone input stopped.")

    except Exception as e:
        logger.exception("Microphone processing failed: %s", e)

    logger.info("Script finished successfully.")

def main():
    global mqtt_client

    dic_model = {
        "large": (WEIGHT_LARGE_PATH, MODEL_LARGE_PATH),
        "base": (WEIGHT_BASE_PATH, MODEL_BASE_PATH),
        "seed": (WEIGHT_SEED_PATH, MODEL_SEED_PATH),
    }

    weight_path, model_path = dic_model[args.model_type]

    # Model files check and download
    check_and_download_models(weight_path, model_path, REMOTE_PATH)

    if not args.onnx:
        net = ailia.Net(model_path, weight_path, env_id=args.env_id)
    else:
        import onnxruntime
        net = onnxruntime.InferenceSession(weight_path)

    # MQTT connection
    mqtt_client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="emotion2vec_client"
    )

    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        mqtt_client.loop_start()

        logger.info(
            "MQTT connected: %s:%d",
            MQTT_BROKER,
            MQTT_PORT
        )

        if args.mic:
            recognize_from_microphone(net)
        else:
            recognize_from_audio(net)

    except Exception as e:
        logger.exception("MQTT or inference error: %s", e)

    finally:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        logger.info("MQTT disconnected.")


if __name__ == "__main__":
    main()
