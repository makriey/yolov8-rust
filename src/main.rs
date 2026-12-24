mod camera;
mod detector;

use camera::{CameraSession, Message};
use detector::{Detection, Detector};
use eframe::egui;
use image::{DynamicImage, GenericImageView};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

// Модель зашита прямо в .exe, поэтому путь к ней искать не надо.
// Файл yolov8n.onnx должен лежать в корне проекта (рядом с Cargo.toml).
static MODEL_BYTES: &[u8] = include_bytes!("../yolov8n.onnx");

const IOU_THRESHOLD: f32 = 0.45;

const PALETTE: [egui::Color32; 8] = [
    egui::Color32::from_rgb(255, 56, 56),
    egui::Color32::from_rgb(255, 157, 151),
    egui::Color32::from_rgb(255, 178, 29),
    egui::Color32::from_rgb(72, 249, 10),
    egui::Color32::from_rgb(26, 147, 52),
    egui::Color32::from_rgb(0, 194, 255),
    egui::Color32::from_rgb(132, 56, 255),
    egui::Color32::from_rgb(255, 55, 198),
];

fn color_for(class_id: usize) -> egui::Color32 {
    PALETTE[class_id % PALETTE.len()]
}

struct ViewerApp {
    detector: Arc<Detector>,
    image: Option<DynamicImage>,
    texture: Option<egui::TextureHandle>, // один на всё время, при новом кадре обновляем содержимое
    texture_dirty: bool,                  // true = картинка поменялась, надо обновить текстуру
    detections: Vec<Detection>,
    conf_threshold: f32,
    status: String,
    camera: Option<CameraSession>,
    camera_index: u32,
    last_frame_at: Option<Instant>,
    fps: f32,
}

impl ViewerApp {
    fn new(detector: Arc<Detector>) -> Self {
        Self {
            detector,
            image: None,
            texture: None,
            texture_dirty: false,
            detections: Vec::new(),
            conf_threshold: 0.25,
            status: "Drop an image into the window, click \"Open image\" or start the camera"
                .to_string(),
            camera: None,
            camera_index: 0,
            last_frame_at: None,
            fps: 0.0,
        }
    }

    fn start_camera(&mut self, ctx: &egui::Context) {
        self.camera = Some(CameraSession::start(
            self.detector.clone(),
            self.camera_index,
            self.conf_threshold,
            IOU_THRESHOLD,
            ctx.clone(),
        ));
        self.status = "Starting camera...".to_string();
        self.last_frame_at = None;
        self.fps = 0.0;
    }

    fn stop_camera(&mut self) {
        self.camera = None; // Drop останавливает потоки
    }

    /// Забираем самый свежий результат от камеры (если есть).
    fn poll_camera(&mut self) {
        let mut newest = None;
        let mut error = None;
        if let Some(cam) = &self.camera {
            cam.set_confidence(self.conf_threshold);
            while let Ok(msg) = cam.rx.try_recv() {
                match msg {
                    Message::Frame(frame) => newest = Some(frame),
                    Message::Error(e) => error = Some(e),
                }
            }
        }

        if let Some(e) = error {
            self.camera = None;
            self.status = format!(
                "Camera error: {e}. Is the camera free and allowed in Windows privacy settings?"
            );
        } else if let Some(frame) = newest {
            let now = Instant::now();
            if let Some(prev) = self.last_frame_at {
                let dt = now.duration_since(prev).as_secs_f32().max(0.001);
                self.fps = if self.fps == 0.0 {
                    1.0 / dt
                } else {
                    0.9 * self.fps + 0.1 * (1.0 / dt)
                };
            }
            self.last_frame_at = Some(now);
            self.status = format!(
                "Camera: {} objects, {} ms per frame, {:.1} FPS",
                frame.detections.len(),
                frame.infer_ms,
                self.fps
            );
            self.image = Some(frame.image);
            self.detections = frame.detections;
            self.texture_dirty = true;
        }
    }

    /// Обновляет текстуру из self.image, если картинка поменялась.
    fn refresh_texture(&mut self, ctx: &egui::Context) {
        if !self.texture_dirty {
            return;
        }
        self.texture_dirty = false;
        let Some(img) = &self.image else { return };
        let (w, h) = img.dimensions();
        let rgba = img.to_rgba8();
        let color_image =
            egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
        match &mut self.texture {
            Some(texture) => texture.set(color_image, egui::TextureOptions::default()),
            None => {
                self.texture =
                    Some(ctx.load_texture("input", color_image, egui::TextureOptions::default()))
            }
        }
    }

    fn open_path(&mut self, path: &Path) {
        self.stop_camera();
        match image::open(path) {
            Ok(img) => {
                self.image = Some(img);
                self.texture_dirty = true;
                self.run_detection();
            }
            Err(e) => {
                self.status = format!("Cannot open {}: {}", path.display(), e);
            }
        }
    }

    fn run_detection(&mut self) {
        let Some(img) = &self.image else { return };
        let started = Instant::now();
        match self.detector.detect(img, self.conf_threshold, IOU_THRESHOLD) {
            Ok(found) => {
                self.status = format!(
                    "{} objects found in {} ms",
                    found.len(),
                    started.elapsed().as_millis()
                );
                self.detections = found;
            }
            Err(e) => {
                self.status = format!("Detection error: {e}");
                self.detections.clear();
            }
        }
    }
}

impl eframe::App for ViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Файл, перетащенный мышкой в окно
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(path) = dropped.into_iter().find_map(|f| f.path) {
            self.open_path(&path);
        }

        self.poll_camera();
        self.refresh_texture(ctx);

        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Open image...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Images", &["jpg", "jpeg", "png", "bmp", "webp", "gif"])
                        .pick_file()
                    {
                        self.open_path(&path);
                    }
                }

                let camera_label = if self.camera.is_some() {
                    "Stop camera"
                } else {
                    "Start camera"
                };
                if ui.button(camera_label).clicked() {
                    if self.camera.is_some() {
                        self.stop_camera();
                        self.status = "Camera stopped".to_string();
                    } else {
                        self.start_camera(ctx);
                    }
                }
                ui.add_enabled(
                    self.camera.is_none(),
                    egui::DragValue::new(&mut self.camera_index).prefix("camera #"),
                );
                self.camera_index = self.camera_index.min(9);

                ui.separator();

                let slider = ui.add(
                    egui::Slider::new(&mut self.conf_threshold, 0.05..=0.95)
                        .text("min confidence"),
                );
                // Пересчитываем, когда отпустили ползунок (а не на каждом пикселе движения)
                // (при включённой камере порог подхватывается сам)
                if self.camera.is_none()
                    && (slider.drag_stopped() || (slider.changed() && !slider.dragged()))
                {
                    self.run_detection();
                }

                ui.separator();
                ui.label(&self.status);
            });
        });

        egui::SidePanel::right("detections")
            .min_width(190.0)
            .show(ctx, |ui| {
                ui.heading("Detections");
                ui.separator();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for det in &self.detections {
                        ui.colored_label(
                            color_for(det.class_id),
                            format!("{}  {:.0}%", det.label, det.confidence * 100.0),
                        );
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(texture) = &self.texture else {
                ui.centered_and_justified(|ui| {
                    ui.label("Drop an image here");
                });
                return;
            };

            // Вписываем картинку в окно, не увеличивая сверх оригинала
            let tex_size = texture.size_vec2();
            let avail = ui.available_size();
            let scale = (avail.x / tex_size.x).min(avail.y / tex_size.y).min(1.0);
            let size = tex_size * scale;

            let response = ui
                .vertical_centered(|ui| ui.image(egui::load::SizedTexture::new(texture.id(), size)))
                .inner;
            let img_rect = response.rect; // где картинка реально нарисована в окне
            let painter = ui.painter().with_clip_rect(img_rect);

            for det in &self.detections {
                let (x_min, y_min, x_max, y_max) = det.box_coords;
                let color = color_for(det.class_id);

                // доли от размера картинки -> координаты на экране
                let rect = egui::Rect::from_min_max(
                    egui::pos2(
                        img_rect.min.x + x_min * img_rect.width(),
                        img_rect.min.y + y_min * img_rect.height(),
                    ),
                    egui::pos2(
                        img_rect.min.x + x_max * img_rect.width(),
                        img_rect.min.y + y_max * img_rect.height(),
                    ),
                );

                painter.rect_stroke(rect, 0.0, egui::Stroke::new(2.0_f32, color));

                // Подпись с цветной плашкой, над рамкой (или внутри, если рамка у самого края)
                let text = format!("{} {:.0}%", det.label, det.confidence * 100.0);
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::proportional(14.0),
                    egui::Color32::BLACK,
                );
                let label_h = galley.size().y + 2.0;
                let top = if rect.min.y - label_h < img_rect.min.y {
                    rect.min.y
                } else {
                    rect.min.y - label_h
                };
                let label_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.min.x, top),
                    egui::vec2(galley.size().x + 6.0, label_h),
                );
                painter.rect_filled(label_rect, 0.0, color);
                painter.galley(
                    label_rect.min + egui::vec2(3.0, 1.0),
                    galley,
                    egui::Color32::BLACK,
                );
            }
        });
    }
}

// Кириллица в именах файлов и сообщениях: подключаем системный шрифт Windows как запасной.
fn setup_fonts(ctx: &egui::Context) {
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("segoe".to_owned(), egui::FontData::from_owned(bytes));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            if let Some(list) = fonts.families.get_mut(&family) {
                list.push("segoe".to_owned());
            }
        }
        ctx.set_fonts(fonts);
    }
}

fn main() -> Result<(), eframe::Error> {
    println!("Loading model...");
    let detector =
        Arc::new(Detector::from_bytes(MODEL_BYTES).expect("Failed to load yolov8n.onnx"));
    println!("Model loaded.");

    let mut app = ViewerApp::new(detector);

    // Можно запустить с картинкой:  cargo run --release -- photo.jpg
    if let Some(arg) = std::env::args().nth(1) {
        app.open_path(&PathBuf::from(arg));
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 720.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Object Detector Viewer",
        options,
        Box::new(move |cc| {
            setup_fonts(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
}
