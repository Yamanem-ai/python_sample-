import subprocess
import signal
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

STREAMS = [
#    {
#        "video": BASE_DIR / "headphone2.mp4",
#        "url": "rtmp://localhost:1935/stream/camera01",
#    },
    {
        "video": BASE_DIR / "headphone3.mp4",
        "url": "rtmp://localhost:1935/stream/camera02",
    },
]

processes = []

def start_stream(video, url):

    command = [
        "ffmpeg",
        "-loglevel", "info",
        "-re",
        "-stream_loop", "-1",
        "-i", str(video),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-an",
        "-f", "flv",
        url,
    ]

    print(f"\nStarting: {video.name} -> {url}", flush=True)

    return subprocess.Popen(
        command,
        stdout=None,
        stderr=None,
    )

def stop_streams():
    print("\nStopping streams...")

    for process in processes:
        if process.poll() is None:
            process.terminate()

    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    print("All streams stopped.")


def main():
    for stream in STREAMS:
        if not stream["video"].exists():
            raise FileNotFoundError(stream["video"])

    try:
        for stream in STREAMS:
            process = start_stream(
                stream["video"],
                stream["url"],
            )
            processes.append(process)

        print("\nRTMP streaming started.")
        print("Press Ctrl+C to stop.")

        while True:
            for process in processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"FFmpeg exited with code {process.returncode}"
                    )

            signal.pause()

    except KeyboardInterrupt:
        pass

    finally:
        stop_streams()


if __name__ == "__main__":
    main()
