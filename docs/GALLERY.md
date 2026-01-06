# Results

All screenshots were captured on an NVIDIA Jetson running YOLOv8n at 320px input resolution. We used a USB thermal (FLIR) camera and a CSI visible light camera.

## Thermal Object Detection

We found that a standard YOLOv8n model, trained exclusively on visible light images, is able to detect objects in thermal imagery without any fine tuning or retraining. The false color heat map looks nothing like the RGB data the model was trained on, but it still produces confident bounding boxes on people, cups, and other everyday objects.

Person detected in their IR reflection on a window, as glass reflects infrared.

![Person detected through thermal camera](images/thermal_person_indoor_window_reflection.png)

Outdoor scene with no detections.

![Outdoor scene in thermal](images/thermal_outdoor.png)

Detection of a cup.

![Cup detected in thermal](images/thermal_cup_detection.png)

Speaker misidentified as a traffic light, likely due to the similar shape and heat pattern.

![Speaker detected in thermal](images/thermal_speaker_detection.png)

The Jetson board viewed through its own thermal camera. The SoC is clearly visible as a hot spot while running inference.

![Jetson thermal self portrait](images/thermal_jetson_self_portrait.png)

## Detection Stability

To illustrate how detection behaves across frames, we recorded a sequence of the operator's hand in front of the thermal camera. The bounding box position and the confidence percentage vary noticeably between frames. Despite this variation, the model still manages to detect the hand in every frame. This shows that while the detection is not perfectly stable, it remains functional even on thermal input.

![Hand detection frame 1](images/thermal_hand_detection_1.png)

![Hand detection frame 2](images/thermal_hand_detection_2.png)

![Hand detection frame 3](images/thermal_hand_detection_3.png)

## Visible Light vs. Thermal Comparison

In this shot both cameras are running simultaneously on the same subject. On the left, the CSI visible light camera produces tight, high confidence bounding boxes and picks up multiple objects in the scene (person, chair). On the right, the thermal camera detects the same person but with a looser bounding box and fewer secondary detections, as the heat signature tends to merge nearby objects into a single blob. This suggests that while thermal detection works out of the box, visible light input still provides the model with more distinguishable features to work with.

![Side by side visible light and thermal](images/dual_view_person.png)
