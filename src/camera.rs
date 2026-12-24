//! Живое видео с веб-камеры.
//! Два потока: один без остановки читает кадры с камеры (и хранит только самый свежий),
//! второй берёт самый свежий кадр и гоняет по нему нейросеть. Кадры, которые
//! нейросеть не успела обработать, просто пропускаются, поэтому задержки не копятся.

use crate::detector::{Detection, Detector};
use eframe::egui;
use image::{DynamicImage, RgbImage};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};
use nokhwa::{Buffer, Camera};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub struct FrameResult {
    pub image: DynamicImage,
    pub detections: Vec<Detection>,
    pub infer_ms: u128,
}

pub enum Message {
    Frame(FrameResult),
    Error(String),
}

pub struct CameraSession {
    pub rx: Receiver<Message>,
    stop: Arc<AtomicBool>,
    conf: Arc<AtomicU32>,
    capture: Option<JoinHandle<()>>,
}

impl CameraSession {
    pub fn start(
        detector: Arc<Detector>,
        camera_index: u32,
        conf_threshold: f32,
        iou_threshold: f32,
        ctx: egui::Context,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let conf = Arc::new(AtomicU32::new(conf_threshold.to_bits()));
        let latest: Arc<Mutex<Option<RgbImage>>> = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::channel();

        // Поток 1: читаем камеру.
        let capture = {
            let stop = stop.clone();
            let latest = latest.clone();
            let tx = tx.clone();
            let ctx = ctx.clone();
            thread::spawn(move || {
                if let Err(e) = capture_loop(camera_index, &stop, &latest) {
                    let _ = tx.send(Message::Error(e));
                    ctx.request_repaint();
                }
                stop.store(true, Ordering::SeqCst);
            })
        };

        // Поток 2: нейросеть.
        {
            let stop = stop.clone();
            let conf = conf.clone();
            thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    let frame = latest.lock().unwrap().take();
                    let Some(rgb) = frame else {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    };

                    let image = DynamicImage::ImageRgb8(rgb);
                    let conf_now = f32::from_bits(conf.load(Ordering::Relaxed));
                    let started = Instant::now();
                    let msg = match detector.detect(&image, conf_now, iou_threshold) {
                        Ok(detections) => Message::Frame(FrameResult {
                            image,
                            detections,
                            infer_ms: started.elapsed().as_millis(),
                        }),
                        Err(e) => {
                            stop.store(true, Ordering::SeqCst);
                            Message::Error(format!("Detection error: {e}"))
                        }
                    };
                    if tx.send(msg).is_err() {
                        break; // окно уже не слушает
                    }
                    ctx.request_repaint();
                }
            });
        }

        Self {
            rx,
            stop,
            conf,
            capture: Some(capture),
        }
    }

    /// Порог уверенности можно менять на лету, не перезапуская камеру.
    pub fn set_confidence(&self, value: f32) {
        self.conf.store(value.to_bits(), Ordering::Relaxed);
    }
}

impl Drop for CameraSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Ждём только поток камеры (он останавливается за один кадр),
        // чтобы при быстром перезапуске камера уже была свободна.
        if let Some(handle) = self.capture.take() {
            let _ = handle.join();
        }
    }
}

fn capture_loop(
    camera_index: u32,
    stop: &AtomicBool,
    latest: &Mutex<Option<RgbImage>>,
) -> Result<(), String> {
    let index = CameraIndex::Index(camera_index);

    // Сначала просим 640x480 MJPEG 30 fps: быстро и достаточно для нейросети.
    // Если камера так не умеет, берём формат с максимальной частотой кадров.
    let preferred = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(
        CameraFormat::new(Resolution::new(640, 480), FrameFormat::MJPEG, 30),
    ));
    let mut camera = match Camera::new(index.clone(), preferred) {
        Ok(camera) => camera,
        Err(_) => {
            let fallback =
                RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
            Camera::new(index, fallback).map_err(|e| format!("cannot open camera: {e}"))?
        }
    };
    camera
        .open_stream()
        .map_err(|e| format!("cannot start camera stream: {e}"))?;

    while !stop.load(Ordering::SeqCst) {
        let frame = camera
            .frame()
            .map_err(|e| format!("camera read error: {e}"))?;
        let rgb = frame_to_rgb(&frame)?;
        *latest.lock().unwrap() = Some(rgb);
    }

    let _ = camera.stop_stream();
    Ok(())
}

fn frame_to_rgb(frame: &Buffer) -> Result<RgbImage, String> {
    if frame.source_frame_format() == FrameFormat::MJPEG {
        // JPEG распаковываем сами через крейт image (так не нужен mozjpeg).
        let img = image::load_from_memory_with_format(frame.buffer(), image::ImageFormat::Jpeg)
            .map_err(|e| format!("bad camera frame: {e}"))?;
        Ok(img.to_rgb8())
    } else {
        let decoded = frame
            .decode_image::<RgbFormat>()
            .map_err(|e| format!("cannot decode camera frame: {e}"))?;
        let (w, h) = (decoded.width(), decoded.height());
        RgbImage::from_raw(w, h, decoded.into_raw())
            .ok_or_else(|| "camera frame has unexpected size".to_string())
    }
}
