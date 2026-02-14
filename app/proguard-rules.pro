# ONNX Runtime
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep model inference classes
-keep class com.fabricdefect.app.ObjectDetector { *; }
-keep class com.fabricdefect.app.Detection { *; }
