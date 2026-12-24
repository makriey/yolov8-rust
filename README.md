# Object Detector Viewer

A small desktop app written in **Rust** that finds objects in photos and in a live webcam stream and draws labeled boxes around them. Everything runs **locally on your CPU**: no cloud, no Python, no ONNX Runtime DLLs.

It uses the **YOLOv8n** neural network (80 COCO classes: person, car, dog, laptop, cell phone, ...), run through the pure-Rust inference engine [`tract`](https://github.com/sonos/tract), with a GUI built on [`egui`](https://github.com/emilk/egui).

<!-- Add a screenshot here: ![Screenshot](docs/screenshot.png) -->

## Features

- Open an image with a file dialog, drag and drop it into the window, or pass it on the command line
- **Live webcam mode** with real-time boxes, inference time and FPS in the status bar
- **Min confidence** slider (in camera mode it applies instantly)
- Side panel with the list of detected objects
- Colored boxes with `label + confidence` for each object
- 100% offline, the model is embedded into the executable

## How it works

1. The image is resized to fit 640x640 while keeping its proportions (grey padding fills the rest, so-called *letterboxing*).
2. `tract` runs `yolov8n.onnx`. The raw output has the shape `[1, 84, 8400]`: for each of 8400 candidate boxes there are 4 coordinates and 80 class scores.
3. Candidates below the confidence threshold are dropped, the rest are mapped back to the original image coordinates.
4. **Non-Maximum Suppression (NMS)** removes duplicate boxes of the same object.

In camera mode two threads work in parallel: one reads frames from the camera and keeps only the newest one, the other runs the neural network on it. Frames that could not be processed in time are skipped, so the video does not lag behind reality.

## Requirements

- A recent stable [Rust toolchain](https://rustup.rs) (tested with Rust 1.97)
- The `yolov8n.onnx` model file (see below)
- Developed on **Windows 10/11**. The camera backend is Media Foundation on Windows (V4L on Linux, AVFoundation on macOS through [`nokhwa`](https://github.com/l1npengtul/nokhwa), but those two are not tested)

## Getting the model

The model file is **not** stored in this repository. Export it yourself with Ultralytics:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=640
```

Put the resulting `yolov8n.onnx` into the project root (next to `Cargo.toml`). Use the default export settings: a fixed 640x640 input, **no** `dynamic=True` and **no** `nms=True`, because the code expects the raw `[1, 84, 8400]` output.

## Build and run

```bash
git clone https://github.com/<your-name>/object_detector_viewer.git
cd object_detector_viewer
# put yolov8n.onnx here, then:
cargo run --release
```

The first build takes a few minutes because all dependencies are compiled. To open a picture right away:

```bash
cargo run --release -- path/to/photo.jpg
```

## Usage

| Action | How |
| --- | --- |
| Open a photo | **Open image...** button, or drag and drop a file into the window |
| Start / stop the camera | **Start camera** / **Stop camera** button |
| Choose another camera | Change **camera #** (0 is the default camera), then start it |
| Filter weak detections | Move the **min confidence** slider (default 0.25) |

Supported image formats: JPG, PNG, BMP, WebP, GIF.

## Performance

Inference runs on the CPU, so speed depends on your processor. The status bar shows the time per frame and the FPS. The `Cargo.toml` already builds dependencies with optimizations even in a debug build, but `--release` is still recommended.

## Troubleshooting

- **"Camera error ..."**: another program (Zoom, Discord, a browser tab) is probably using the camera. Close it and try again.
- **Windows blocks the camera**: open *Settings -> Privacy & security -> Camera* and allow desktop apps to access the camera.
- **Several cameras**: change the **camera #** field before pressing **Start camera**.
- **`requires rustc 1.xx` during build**: update the toolchain with `rustup update`.
- **Build fails with "No such file ... yolov8n.onnx"**: the model must be in the project root before building, because it is embedded with `include_bytes!`.

## Project structure

```
object_detector_viewer/
├── Cargo.toml
├── yolov8n.onnx        # you export it yourself (not in git)
└── src/
    ├── main.rs         # window, controls, drawing of the boxes
    ├── detector.rs     # preprocessing, tract inference, NMS
    └── camera.rs       # webcam capture thread + detection thread
```

## Limitations and ideas

- CPU only, no GPU acceleration
- Fixed 640x640 model input
- No object tracking between camera frames (each frame is detected independently)
- Ideas: video files as input, saving annotated images, GPU inference (for example with `ort`), other YOLO sizes (`yolov8s`, ...)

## Credits

- [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics, trained on the [COCO](https://cocodataset.org) dataset
- [tract](https://github.com/sonos/tract), [egui / eframe](https://github.com/emilk/egui), [image](https://github.com/image-rs/image), [nokhwa](https://github.com/l1npengtul/nokhwa), [rfd](https://github.com/PolyMeilex/rfd)

## License

The code in this repository: choose a license (for example MIT) and add a `LICENSE` file.

Note that **YOLOv8 and its weights are licensed under AGPL-3.0** by Ultralytics. If you publish a build that contains the model, or the model file itself, check the [Ultralytics license terms](https://www.ultralytics.com/license).
