//! Запуск YOLOv8n (ONNX) через tract:
//! подготовка картинки (letterbox 640x640) -> инференс -> разбор выхода -> NMS.

use image::{imageops, DynamicImage, GenericImageView, Rgb, RgbImage};
use std::io::Cursor;
use tract_onnx::prelude::*;

pub const INPUT_SIZE: usize = 640;
const NUM_CLASSES: usize = 80;
const NUM_ANCHORS: usize = 8400; // 80*80 + 40*40 + 20*20 клеток сетки
const PAD_COLOR: u8 = 114; // серый фон вокруг картинки, как в ultralytics
const MAX_DETECTIONS: usize = 300;

pub const CLASS_NAMES: [&str; NUM_CLASSES] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
];

#[derive(Debug, Clone)]
pub struct Detection {
    pub class_id: usize,
    pub label: &'static str,
    pub confidence: f32,
    /// (x_min, y_min, x_max, y_max) в долях от размера исходной картинки, 0.0..1.0
    pub box_coords: (f32, f32, f32, f32),
}

pub struct Detector {
    plan: TypedRunnableModel<TypedModel>,
}

/// Как картинку вписали в квадрат 640x640 (нужно, чтобы вернуть рамки назад).
struct Letterbox {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
}

impl Detector {
    /// Загружает модель из байтов .onnx (с ней можно сделать include_bytes!).
    pub fn from_bytes(bytes: &[u8]) -> TractResult<Self> {
        let plan = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(bytes))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1usize, 3, INPUT_SIZE, INPUT_SIZE)),
            )?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { plan })
    }

    /// conf_threshold: порог уверенности (0.25 по умолчанию в ultralytics),
    /// iou_threshold: порог для удаления дублей рамок (0.45).
    pub fn detect(
        &self,
        img: &DynamicImage,
        conf_threshold: f32,
        iou_threshold: f32,
    ) -> TractResult<Vec<Detection>> {
        let (orig_w, orig_h) = img.dimensions();
        let (input, lb) = preprocess(img)?;

        let outputs = self.plan.run(tvec!(input.into()))?;
        let data = outputs[0].as_slice::<f32>()?; // форма [1, 84, 8400]
        if data.len() != (4 + NUM_CLASSES) * NUM_ANCHORS {
            return Err(TractError::msg(format!(
                "Неожиданный размер выхода модели: {} (ждали {})",
                data.len(),
                (4 + NUM_CLASSES) * NUM_ANCHORS
            )));
        }

        // Каждый из 8400 "якорей": строки 0..4 = cx, cy, w, h, строки 4..84 = очки 80 классов.
        let mut candidates: Vec<Detection> = Vec::new();
        for i in 0..NUM_ANCHORS {
            let mut best_class = 0;
            let mut best_score = 0.0f32;
            for c in 0..NUM_CLASSES {
                let s = data[(4 + c) * NUM_ANCHORS + i];
                if s > best_score {
                    best_score = s;
                    best_class = c;
                }
            }
            if best_score < conf_threshold {
                continue;
            }

            let cx = data[i];
            let cy = data[NUM_ANCHORS + i];
            let w = data[2 * NUM_ANCHORS + i];
            let h = data[3 * NUM_ANCHORS + i];

            // из координат 640x640 обратно в координаты исходной картинки
            let x1 = ((cx - w / 2.0 - lb.pad_x) / lb.scale).clamp(0.0, orig_w as f32);
            let y1 = ((cy - h / 2.0 - lb.pad_y) / lb.scale).clamp(0.0, orig_h as f32);
            let x2 = ((cx + w / 2.0 - lb.pad_x) / lb.scale).clamp(0.0, orig_w as f32);
            let y2 = ((cy + h / 2.0 - lb.pad_y) / lb.scale).clamp(0.0, orig_h as f32);
            if x2 <= x1 || y2 <= y1 {
                continue;
            }

            candidates.push(Detection {
                class_id: best_class,
                label: CLASS_NAMES[best_class],
                confidence: best_score,
                box_coords: (
                    x1 / orig_w as f32,
                    y1 / orig_h as f32,
                    x2 / orig_w as f32,
                    y2 / orig_h as f32,
                ),
            });
        }

        Ok(nms(candidates, iou_threshold))
    }
}

/// Картинка -> тензор [1,3,640,640] (RGB, 0..1) с сохранением пропорций.
fn preprocess(img: &DynamicImage) -> TractResult<(Tensor, Letterbox)> {
    let (w, h) = img.dimensions();
    let size = INPUT_SIZE as f32;
    let scale = (size / w as f32).min(size / h as f32);
    let new_w = ((w as f32 * scale).round() as u32).clamp(1, INPUT_SIZE as u32);
    let new_h = ((h as f32 * scale).round() as u32).clamp(1, INPUT_SIZE as u32);

    let resized = img
        .resize_exact(new_w, new_h, imageops::FilterType::Triangle)
        .to_rgb8();

    let pad_x = (INPUT_SIZE as u32 - new_w) / 2;
    let pad_y = (INPUT_SIZE as u32 - new_h) / 2;
    let mut canvas = RgbImage::from_pixel(
        INPUT_SIZE as u32,
        INPUT_SIZE as u32,
        Rgb([PAD_COLOR, PAD_COLOR, PAD_COLOR]),
    );
    imageops::replace(&mut canvas, &resized, pad_x as i64, pad_y as i64);

    // HWC (пиксель за пикселем) -> CHW (сначала весь красный канал, потом зелёный, потом синий)
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut data = vec![0.0f32; 3 * plane];
    for (i, px) in canvas.pixels().enumerate() {
        data[i] = px[0] as f32 / 255.0;
        data[plane + i] = px[1] as f32 / 255.0;
        data[2 * plane + i] = px[2] as f32 / 255.0;
    }

    let tensor = Tensor::from_shape(&[1, 3, INPUT_SIZE, INPUT_SIZE], &data)?;
    Ok((
        tensor,
        Letterbox {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
        },
    ))
}

/// Non-Maximum Suppression: из пачки перекрывающихся рамок одного класса оставляем самую уверенную.
fn nms(mut dets: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    for d in dets {
        let overlaps = kept
            .iter()
            .any(|k| k.class_id == d.class_id && iou(k.box_coords, d.box_coords) > iou_threshold);
        if !overlaps {
            kept.push(d);
            if kept.len() >= MAX_DETECTIONS {
                break;
            }
        }
    }
    kept
}

/// Intersection over Union: доля пересечения двух рамок от их объединения.
fn iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
    let iy = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
    let inter = ix * iy;
    let area_a = (a.2 - a.0) * (a.3 - a.1);
    let area_b = (b.2 - b.0) * (b.3 - b.1);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}
