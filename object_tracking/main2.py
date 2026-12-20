import multiprocessing as mp
import cv2
import numpy as np
import queue

from st_monitor import run_monitor


def main():
    mp.set_start_method("spawn", force=True)

    display_queue = mp.Queue(maxsize=2)

    cameras = [
        ("A", "headphone2.mov"),
        ("B", "phone2.MP4"),
    ]

    monitor_processes = []

    for camera_id, video_path in cameras:
        process = mp.Process(
            target=run_monitor,
            args=(video_path, camera_id, display_queue),
            name=f"Monitor-{camera_id}",
        )
        process.start()
        monitor_processes.append(process)

    # 最新フレームを保持
    frames = {
        "A": None,
        "B": None,
    }

    try:
        while True:
            try:
                camera_id, frame = display_queue.get(timeout=0.01)
                frames[camera_id] = frame

            except queue.Empty:
                pass

            # A/B の映像が両方揃ったら表示
            if frames["A"] is not None and frames["B"] is not None:
                frame_a = frames["A"]
                frame_b = frames["B"]

                # サイズを統一
                frame_a = cv2.resize(frame_a, (640, 360))
                frame_b = cv2.resize(frame_b, (640, 360))

                # 縦方向に結合
                display = np.vstack((frame_a, frame_b))

                cv2.imshow("Cyclist Monitoring", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # 両方の動画が終了したら終了
            if not any(p.is_alive() for p in monitor_processes):
                break

    except KeyboardInterrupt:
        pass

    finally:
        for process in monitor_processes:
            if process.is_alive():
                process.terminate()
            process.join()

        display_queue.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
