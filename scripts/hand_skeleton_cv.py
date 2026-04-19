import argparse
from pathlib import Path

import cv2
import mediapipe as mp


def parse_source(source_value: str):
    if source_value.isdigit():
        return int(source_value)
    return source_value


def open_video_source(source):
    if isinstance(source, int):
        indices = [source] + [i for i in range(6) if i != source]
        backends = [None, cv2.CAP_V4L2]
        for idx in indices:
            for backend in backends:
                cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    print(f"Opened camera index: {idx}")
                    return cap
                cap.release()
        return None

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def create_parser():
    parser = argparse.ArgumentParser(description="Hand skeleton tracking with OpenCV + MediaPipe")
    parser.add_argument("--source", default="0", help="Webcam index or video file path")
    parser.add_argument("--output", default="", help="Optional output video path")
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--min-detect", type=float, default=0.6)
    parser.add_argument("--min-track", type=float, default=0.6)
    parser.add_argument("--slow-factor", type=float, default=1.0)
    return parser


def main():
    args = create_parser().parse_args()
    source = parse_source(args.source)

    cap = open_video_source(source)
    if cap is None:
        raise RuntimeError(
            "Could not open camera/video source. Try --source /home/user/cup_detection_ws/videos/task1.mp4"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    delay_ms = max(1, int((1000.0 / fps) * max(0.1, args.slow_factor)))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer = None
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer = None
            print(f"Warning: could not open output writer at {output_path}")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        min_detection_confidence=args.min_detect,
        min_tracking_confidence=args.min_track,
    )

    print("Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            hand_count = 0
            if result.multi_hand_landmarks:
                hand_count = len(result.multi_hand_landmarks)
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_style.get_default_hand_landmarks_style(),
                        mp_style.get_default_hand_connections_style(),
                    )

            cv2.putText(
                frame,
                f"Hands: {hand_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Hand Skeleton CV", frame)
            if writer is not None:
                writer.write(frame)

            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord("q"):
                break
    finally:
        hands.close()
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
