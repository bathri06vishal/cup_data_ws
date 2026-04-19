# Cup Detection Workspace

This workspace is separated from `twin_ws` and contains only the single-cup video detection setup.

## Structure
- `scripts/cup_detect_video.py` : robust cup detector for full video
- `videos/task1.mp4` : input video
- `outputs/task1_detected.mp4` : annotated output (mp4v)
- `outputs/task1_detected_h264.mp4` : compatible output (H.264)

## Run
```bash
/usr/bin/python /home/user/cup_detection_ws/scripts/cup_detect_video.py
```

## Open Output
```bash
xdg-open /home/user/cup_detection_ws/outputs/task1_detected_h264.mp4
```

## Hand Motion Tracking (OpenCV)
Run webcam:
```bash
python3 /home/user/cup_detection_ws/scripts/hand_motion_tracking.py --source 0
```
Run video file:
```bash
python3 /home/user/cup_detection_ws/scripts/hand_motion_tracking.py --source /path/to/video.mp4 --output /home/user/cup_detection_ws/outputs/hand_tracked.mp4
```

## Universal Hand + Cup Control (Robust Fusion)
```bash
python3 /home/user/cup_detection_ws/scripts/universal_hand_cup_control.py --source 0
```
Video file mode:
```bash
python3 /home/user/cup_detection_ws/scripts/universal_hand_cup_control.py --source /home/user/cup_detection_ws/videos/task1.mp4 --slow-factor 2.0 --output /home/user/cup_detection_ws/outputs/universal_fusion.mp4
```
ROS2 topics (if available):
- `/universal_hand_control/cup_center`
- `/universal_hand_control/hand_center`
- `/universal_hand_control/command`

## Hand Skeleton (OpenCV + MediaPipe)
Webcam:
```bash
python3 /home/user/cup_detection_ws/scripts/hand_skeleton_cv.py --source 0
```
Video file:
```bash
python3 /home/user/cup_detection_ws/scripts/hand_skeleton_cv.py --source /home/user/cup_detection_ws/videos/task1.mp4 --slow-factor 2.0 --output /home/user/cup_detection_ws/outputs/hand_skeleton.mp4
```
