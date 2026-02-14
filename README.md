# Fabric Defect Detection - Android App

A standalone Android application for real-time fabric defect detection using YOLO object detection model with ONNX Runtime.

## Features

- **Offline Detection**: No server required - the model runs entirely on device
- **Real-time Camera**: Uses CameraX for live camera preview and analysis
- **ONNX Runtime**: Efficient on-device inference using Microsoft's ONNX Runtime
- **Visual Alerts**: Shows bounding boxes around detected defects with confidence scores

## Requirements

- Android 7.0 (API 24) or higher
- Device with camera

## Project Structure

```
FabricDefectApp/
├── app/
│   ├── src/main/
│   │   ├── assets/
│   │   │   └── model.onnx          # YOLOv5 model in ONNX format
│   │   ├── java/com/fabricdefect/app/
│   │   │   ├── MainActivity.kt     # Camera preview and UI
│   │   │   └── ObjectDetector.kt   # ONNX inference logic
│   │   ├── res/
│   │   │   ├── layout/
│   │   │   │   └── activity_main.xml
│   │   │   └── values/
│   │   └── AndroidManifest.xml
│   └── build.gradle.kts
├── build.gradle.kts
├── settings.gradle.kts
└── gradle.properties
```

## Building the App

1. Open the project in Android Studio
2. Sync Gradle files
3. Connect an Android device or start an emulator
4. Click "Run" to build and install

## Model Details

- **Model**: YOLOv5 trained on fabric defect dataset
- **Input Size**: 640x640 pixels
- **Format**: ONNX (converted from PyTorch)
- **Classes**: Fabric defects

## Dependencies

- CameraX for camera functionality
- ONNX Runtime Android for on-device inference
- Material Design components for UI
- Kotlin Coroutines for async operations

## License

MIT License
