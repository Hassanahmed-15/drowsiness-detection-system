# Demo videos

| Video | Length | Content |
|---|---|---|
| [`Complete_End_to_End_Demo.mp4`](Complete_End_to_End_Demo.mp4) | 5:31 | **Full project walkthrough**: system diagram, each sub-group's module (SG-1 to SG-6), the integrated system running live on the Jetson, and the LED + buzzer alarm circuit |
| [`Integrated_System_Jetson_Live_Run.mp4`](Integrated_System_Jetson_Live_Run.mp4) | 0:36 | Unedited screen recording of `deploy_jetson/run.py` on the Jetson Orin Nano with the USB camera: NORMAL, then eyes closed and yawns, then DROWSINESS ALERT |
| [`SG1_Face_Landmarks_Demo.mp4`](SG1_Face_Landmarks_Demo.mp4) | 2:18 | SG-1: face, eye and mouth landmarks, head pose, failure cases, latency |
| [`SG2_Eye_State_Demo.mp4`](SG2_Eye_State_Demo.mp4) | 1:48 | SG-2: eye state and blinks on a held-out Eyeblink8 test video and on mock streams |
| [`SG3_Yawn_Head_Pose_Demo.mp4`](SG3_Yawn_Head_Pose_Demo.mp4) | 0:24 | SG-3: Mouth Aspect Ratio, yawn probability and head-pose cues, computed by `module_sg3` on footage from the Jetson run |
| [`SG4_Temporal_Analysis_Demo.mp4`](SG4_Temporal_Analysis_Demo.mp4) | 2:25 | SG-4: 30 s window, PERCLOS, closures and yawn count on a replayed stream |
| [`SG5_Decision_Fusion_Demo.mp4`](SG5_Decision_Fusion_Demo.mp4) | 0:45 | SG-5: rule-based, weighted and hybrid fusion on the test cases, latency |
| [`SG6_Embedded_Jetson_Demo.mp4`](SG6_Embedded_Jetson_Demo.mp4) | 2:09 | SG-6: Jetson Orin Nano inventory, camera preview, platform readiness |

All videos are also attached to the [`v1.0-final` release](https://github.com/Hassanahmed-15/drowsiness-detection-system/releases/tag/v1.0-final).
