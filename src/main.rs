use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Embed model_weights.bin directly into the compiled Rust binary at build time
const MODEL_WEIGHTS: &[u8] = include_bytes!("../model_weights.bin");

// ============================================================================
// 1. IMAGE BUFFER, ADAPTIVE THRESHOLDING, MORPHOLOGY & NORMALIZATION
// ============================================================================

#[derive(Debug, Clone)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundingBox {
    pub min_x: usize,
    pub min_y: usize,
    pub max_x: usize,
    pub max_y: usize,
}

impl BoundingBox {
    #[inline]
    pub fn width(&self) -> usize {
        self.max_x - self.min_x + 1
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.max_y - self.min_y + 1
    }
}

impl GrayImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![255; width * height],
        }
    }

    #[inline]
    pub fn get_pixel(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, val: u8) {
        self.data[y * self.width + x] = val;
    }

    pub fn binarize_adaptive(&mut self, radius: usize, c_offset: i32) {
        let w = self.width;
        let h = self.height;
        let mut integral = vec![0u64; (w + 1) * (h + 1)];

        for y in 0..h {
            let mut row_sum = 0u64;
            for x in 0..w {
                row_sum += self.get_pixel(x, y) as u64;
                integral[(y + 1) * (w + 1) + (x + 1)] =
                    integral[y * (w + 1) + (x + 1)] + row_sum;
            }
        }

        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(h - 1);
            for x in 0..w {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(w - 1);

                let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as u64;
                let sum = integral[(y1 + 1) * (w + 1) + (x1 + 1)]
                    + integral[y0 * (w + 1) + x0]
                    - integral[y0 * (w + 1) + (x1 + 1)]
                    - integral[(y1 + 1) * (w + 1) + x0];

                let local_mean = (sum / count) as i32;
                let pixel = self.get_pixel(x, y) as i32;

                self.set_pixel(x, y, if pixel < local_mean - c_offset { 0 } else { 255 });
            }
        }
    }

    pub fn dilate_strokes(&mut self) {
        let orig = self.data.clone();
        for y in 1..self.height.saturating_sub(1) {
            for x in 1..self.width.saturating_sub(1) {
                if orig[y * self.width + x] == 0 {
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let nx = (x as isize + dx) as usize;
                            let ny = (y as isize + dy) as usize;
                            self.data[ny * self.width + nx] = 0;
                        }
                    }
                }
            }
        }
    }

    pub fn crop(&self, bbox: &BoundingBox) -> GrayImage {
        let w = bbox.width();
        let h = bbox.height();
        let mut cropped = GrayImage::new(w, h);
        for y in 0..h {
            let src_start = (bbox.min_y + y) * self.width + bbox.min_x;
            let dst_start = y * w;
            cropped.data[dst_start..dst_start + w]
                .copy_from_slice(&self.data[src_start..src_start + w]);
        }
        cropped
    }

    pub fn find_connected_components(&self, min_pixels: usize) -> Vec<BoundingBox> {
        let mut visited = vec![false; self.width * self.height];
        let mut boxes = Vec::new();
        let mut queue = VecDeque::new();

        const DIRS: [(isize, isize); 8] = [
            (-1, -1), (0, -1), (1, -1),
            (-1,  0),          (1,  0),
            (-1,  1), (0,  1), (1,  1),
        ];

        for y in 0..self.height {
            for x in 0..self.width {
                let idx = y * self.width + x;
                if self.data[idx] == 0 && !visited[idx] {
                    visited[idx] = true;
                    queue.push_back((x, y));

                    let (mut min_x, mut max_x, mut min_y, mut max_y) = (x, x, y, y);
                    let mut pixel_count = 0;

                    while let Some((cx, cy)) = queue.pop_front() {
                        pixel_count += 1;
                        min_x = min_x.min(cx);
                        max_x = max_x.max(cx);
                        min_y = min_y.min(cy);
                        max_y = max_y.max(cy);

                        for (dx, dy) in DIRS {
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx >= 0
                                && ny >= 0
                                && (nx as usize) < self.width
                                && (ny as usize) < self.height
                            {
                                let (ux, uy) = (nx as usize, ny as usize);
                                let n_idx = uy * self.width + ux;
                                if self.data[n_idx] == 0 && !visited[n_idx] {
                                    visited[n_idx] = true;
                                    queue.push_back((ux, uy));
                                }
                            }
                        }
                    }

                    let bbox = BoundingBox {
                        min_x,
                        min_y,
                        max_x,
                        max_y,
                    };

                    let valid_size = pixel_count >= min_pixels
                        && bbox.width() < (self.width * 3) / 4
                        && bbox.height() < (self.height * 3) / 4
                        && bbox.height() >= 10;

                    if valid_size {
                        boxes.push(bbox);
                    }
                }
            }
        }

        if boxes.is_empty() {
            return boxes;
        }

        let mut heights: Vec<usize> = boxes.iter().map(|b| b.height()).collect();
        heights.sort_unstable();
        let line_height = heights[heights.len() / 2].max(1);

        boxes.sort_by_key(|b| {
            let mid_y = (b.min_y + b.max_y) / 2;
            let row_bucket = mid_y / line_height;
            (row_bucket, b.min_x)
        });

        boxes
    }

    pub fn normalize_for_mnist(&self) -> Tensor3D {
        let mut tensor = Tensor3D::zeros(1, 28, 28);
        let max_dim = self.width.max(self.height) as f32;
        if max_dim == 0.0 {
            return tensor;
        }

        let scale = 20.0 / max_dim;
        let new_w = ((self.width as f32 * scale).round() as usize).clamp(1, 20);
        let new_h = ((self.height as f32 * scale).round() as usize).clamp(1, 20);

        let mut resized = vec![0.0f32; new_w * new_h];
        let mut mass = 0.0f32;
        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;

        for y in 0..new_h {
            let src_y = (y as f32 + 0.5) * (self.height as f32 / new_h as f32) - 0.5;
            let y0 = (src_y.floor() as isize).clamp(0, self.height as isize - 1) as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = (src_y - y0 as f32).clamp(0.0, 1.0);

            for x in 0..new_w {
                let src_x = (x as f32 + 0.5) * (self.width as f32 / new_w as f32) - 0.5;
                let x0 = (src_x.floor() as isize).clamp(0, self.width as isize - 1) as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = (src_x - x0 as f32).clamp(0.0, 1.0);

                let p00 = self.get_pixel(x0, y0) as f32;
                let p10 = self.get_pixel(x1, y0) as f32;
                let p01 = self.get_pixel(x0, y1) as f32;
                let p11 = self.get_pixel(x1, y1) as f32;

                let interp = (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy)
                    + (p01 * (1.0 - wx) + p11 * wx) * wy;

                let val = (255.0 - interp) / 255.0;
                resized[y * new_w + x] = val;
                mass += val;
                sum_x += val * (x as f32);
                sum_y += val * (y as f32);
            }
        }

        let (com_x, com_y) = if mass > 0.0 {
            (sum_x / mass, sum_y / mass)
        } else {
            (new_w as f32 / 2.0, new_h as f32 / 2.0)
        };

        let shift_x = (14.0 - com_x).round() as isize;
        let shift_y = (14.0 - com_y).round() as isize;

        for y in 0..new_h {
            let dst_y = y as isize + shift_y;
            if dst_y < 0 || dst_y >= 28 {
                continue;
            }
            for x in 0..new_w {
                let dst_x = x as isize + shift_x;
                if dst_x < 0 || dst_x >= 28 {
                    continue;
                }
                tensor.set(0, dst_y as usize, dst_x as usize, resized[y * new_w + x]);
            }
        }

        tensor
    }
}

// ============================================================================
// 2. ZERO-DEPENDENCY CNN INFERENCE ENGINE
// ============================================================================

#[derive(Debug, Clone)]
pub struct Tensor3D {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

impl Tensor3D {
    pub fn zeros(channels: usize, height: usize, width: usize) -> Self {
        Self {
            channels,
            height,
            width,
            data: vec![0.0; channels * height * width],
        }
    }

    #[inline]
    pub fn get(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[(c * self.height + y) * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, c: usize, y: usize, x: usize, val: f32) {
        self.data[(c * self.height + y) * self.width + x] = val;
    }

    pub fn relu(&mut self) {
        for v in &mut self.data {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

pub struct WeightReader {
    bytes: &'static [u8],
    offset: usize,
}

impl WeightReader {
    pub fn from_embedded() -> Self {
        Self {
            bytes: MODEL_WEIGHTS,
            offset: 0,
        }
    }

    pub fn next_f32_vec(&mut self, count: usize) -> Vec<f32> {
        let byte_len = count * 4;
        assert!(
            self.offset + byte_len <= self.bytes.len(),
            "Unexpected EOF while reading embedded model_weights.bin"
        );
        let mut out = Vec::with_capacity(count);
        for chunk in self.bytes[self.offset..self.offset + byte_len].chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        self.offset += byte_len;
        out
    }
}

pub struct Conv2D {
    pub out_channels: usize,
    pub in_channels: usize,
    pub kernel_size: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

impl Conv2D {
    pub fn load(
        reader: &mut WeightReader,
        out_channels: usize,
        in_channels: usize,
        kernel_size: usize,
    ) -> Self {
        let weights = reader.next_f32_vec(out_channels * in_channels * kernel_size * kernel_size);
        let biases = reader.next_f32_vec(out_channels);
        Self {
            out_channels,
            in_channels,
            kernel_size,
            weights,
            biases,
        }
    }

    pub fn forward(&self, input: &Tensor3D) -> Tensor3D {
        let out_h = input.height - self.kernel_size + 1;
        let out_w = input.width - self.kernel_size + 1;
        let mut output = Tensor3D::zeros(self.out_channels, out_h, out_w);

        for oc in 0..self.out_channels {
            let bias = self.biases[oc];
            for y in 0..out_h {
                for x in 0..out_w {
                    let mut sum = bias;
                    for ic in 0..self.in_channels {
                        for ky in 0..self.kernel_size {
                            for kx in 0..self.kernel_size {
                                let w_idx = ((oc * self.in_channels + ic) * self.kernel_size + ky)
                                    * self.kernel_size
                                    + kx;
                                sum += input.get(ic, y + ky, x + kx) * self.weights[w_idx];
                            }
                        }
                    }
                    output.set(oc, y, x, sum);
                }
            }
        }
        output
    }
}

pub fn max_pool_2x2(input: &Tensor3D) -> Tensor3D {
    let out_h = input.height / 2;
    let out_w = input.width / 2;
    let mut output = Tensor3D::zeros(input.channels, out_h, out_w);

    for c in 0..input.channels {
        for y in 0..out_h {
            for x in 0..out_w {
                let v00 = input.get(c, y * 2, x * 2);
                let v01 = input.get(c, y * 2, x * 2 + 1);
                let v10 = input.get(c, y * 2 + 1, x * 2);
                let v11 = input.get(c, y * 2 + 1, x * 2 + 1);
                output.set(c, y, x, v00.max(v01).max(v10).max(v11));
            }
        }
    }
    output
}

pub struct Dense {
    pub out_features: usize,
    pub in_features: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

impl Dense {
    pub fn load(reader: &mut WeightReader, out_features: usize, in_features: usize) -> Self {
        let weights = reader.next_f32_vec(out_features * in_features);
        let biases = reader.next_f32_vec(out_features);
        Self {
            out_features,
            in_features,
            weights,
            biases,
        }
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.in_features);
        let mut output = Vec::with_capacity(self.out_features);
        for o in 0..self.out_features {
            let row_start = o * self.in_features;
            let mut sum = self.biases[o];
            for i in 0..self.in_features {
                sum += input[i] * self.weights[row_start + i];
            }
            output.push(sum);
        }
        output
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

pub struct MnistCnn {
    conv1: Conv2D,
    conv2: Conv2D,
    fc1: Dense,
    fc2: Dense,
}

impl MnistCnn {
    pub fn load() -> Self {
        let mut reader = WeightReader::from_embedded();
        Self {
            conv1: Conv2D::load(&mut reader, 32, 1, 3),
            conv2: Conv2D::load(&mut reader, 64, 32, 3),
            fc1: Dense::load(&mut reader, 128, 64 * 5 * 5),
            fc2: Dense::load(&mut reader, 10, 128),
        }
    }

    pub fn predict(&self, input_28x28: &Tensor3D) -> (usize, f32) {
        let mut x = self.conv1.forward(input_28x28);
        x.relu();
        x = max_pool_2x2(&x);

        x = self.conv2.forward(&x);
        x.relu();
        x = max_pool_2x2(&x);

        let mut hidden = self.fc1.forward(&x.data);
        for v in &mut hidden {
            if *v < 0.0 {
                *v = 0.0;
            }
        }

        let logits = self.fc2.forward(&hidden);
        let probs = softmax(&logits);

        probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(digit, &conf)| (digit, conf))
            .unwrap()
    }
}

// ============================================================================
// 3. ZERO-DEPENDENCY HTTP SERVER & EMBEDDED MOBILE WEB UI
// ============================================================================

const INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pure Rust Digit OCR</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --accent: #38bdf8; --text: #f8fafc; --muted: #94a3b8; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 1.5rem; display: flex; justify-content: center; }
  .container { max-width: 640px; width: 100%; background: var(--card); border-radius: 14px; padding: 1.5rem; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
  h1 { margin: 0 0 0.25rem; font-size: 1.4rem; color: var(--accent); }
  p.sub { margin: 0 0 1.25rem; color: var(--muted); font-size: 0.9rem; }
  .controls { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-bottom: 1rem; }
  button, label.btn { background: var(--accent); color: #0f172a; border: none; padding: 0.65rem 1.1rem; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.95rem; display: inline-block; }
  button.secondary { background: #334155; color: var(--text); }
  input[type="file"] { display: none; }
  canvas { width: 100%; background: #ffffff; border-radius: 8px; touch-action: none; display: block; margin-bottom: 1rem; border: 2px solid #334155; }
  .result-box { background: #0f172a; padding: 1rem; border-radius: 10px; border: 1px solid #334155; }
  .big-num { font-size: 2.2rem; font-weight: 800; letter-spacing: 0.15rem; color: #4ade80; margin: 0.25rem 0; word-break: break-all; }
  .meta { color: var(--muted); font-size: 0.85rem; margin-bottom: 0.75rem; }
  .chips { display: flex; flex-wrap: wrap; gap: 0.4rem; }
  .chip { background: #1e293b; border: 1px solid #334155; padding: 0.3rem 0.6rem; border-radius: 6px; font-size: 0.85rem; }
</style>
</head>
<body>
<div class="container">
  <h1>Pure Rust Digit OCR</h1>
  <p class="sub">Zero-dependency CNN engine • Camera scan or freehand draw</p>

  <div class="controls">
    <label class="btn">
      Scan / Upload Photo
      <input type="file" id="fileInput" accept="image/*" capture="environment">
    </label>
    <button id="predictBtn">Recognize Canvas</button>
    <button class="secondary" id="clearBtn">Clear</button>
  </div>

  <canvas id="canvas" width="700" height="240"></canvas>

  <div class="result-box">
    <div class="meta" id="status">Draw digits on the white pad above or capture a photo.</div>
    <div class="big-num" id="output">—</div>
    <div class="chips" id="details"></div>
  </div>
</div>

<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let drawing = false;

function resetCanvas() {
  canvas.width = 700;
  canvas.height = 240;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#000000';
  ctx.lineWidth = 10;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
}
resetCanvas();

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return {
    x: (clientX - rect.left) * (canvas.width / rect.width),
    y: (clientY - rect.top) * (canvas.height / rect.height)
  };
}

canvas.addEventListener('pointerdown', e => { drawing = true; const p = getPos(e); ctx.beginPath(); ctx.moveTo(p.x, p.y); });
canvas.addEventListener('pointermove', e => { if (!drawing) return; const p = getPos(e); ctx.lineTo(p.x, p.y); ctx.stroke(); });
canvas.addEventListener('pointerup', () => drawing = false);
canvas.addEventListener('pointerleave', () => drawing = false);

document.getElementById('clearBtn').onclick = () => {
  resetCanvas();
  document.getElementById('output').textContent = '—';
  document.getElementById('details').innerHTML = '';
  document.getElementById('status').textContent = 'Canvas cleared.';
};

document.getElementById('fileInput').onchange = e => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    const maxDim = 800;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    canvas.width = Math.round(img.width * scale);
    canvas.height = Math.round(img.height * scale);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    runInference();
  };
  img.src = URL.createObjectURL(file);
};

document.getElementById('predictBtn').onclick = runInference;

async function runInference() {
  const statusEl = document.getElementById('status');
  statusEl.textContent = 'Running pure Rust inference...';

  const w = canvas.width;
  const h = canvas.height;
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);

  for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
    gray[j] = Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]);
  }

  try {
    const res = await fetch(`/predict?w=${w}&h=${h}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: gray
    });
    const data = await res.json();
    document.getElementById('output').textContent = data.number || '(none)';
    statusEl.textContent = `Detected ${data.digits.length} digit(s) in ${data.ms.toFixed(2)} ms`;
    document.getElementById('details').innerHTML = data.digits.map((d, idx) =>
      `<span class="chip">#${idx + 1}: <b>${d.digit}</b> (${d.confidence.toFixed(1)}%)</span>`
    ).join('');
  } catch (err) {
    statusEl.textContent = 'Error: ' + err;
  }
}
</script>
</body>
</html>
"#;

fn parse_query_dim(path: &str) -> Option<(usize, usize)> {
    let (_, query) = path.split_once('?')?;
    let mut w = None;
    let mut h = None;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "w" => w = v.parse().ok(),
                "h" => h = v.parse().ok(),
                _ => {}
            }
        }
    }
    Some((w?, h?))
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn handle_client(stream: TcpStream, cnn: Arc<MnistCnn>) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut out_stream = stream;

    if method == "GET" && (path == "/" || path == "/health") {
        send_response(&mut out_stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes())
    } else if method == "POST" && path.starts_with("/predict") {
        let Some((w, h)) = parse_query_dim(path) else {
            return send_response(&mut out_stream, "400 Bad Request", "text/plain", b"Missing w/h");
        };
        if w == 0 || h == 0 || content_length != w * h || content_length > 8_000_000 {
            return send_response(&mut out_stream, "400 Bad Request", "text/plain", b"Invalid payload size");
        }

        let mut pixels = vec![0u8; content_length];
        reader.read_exact(&mut pixels)?;

        let start = Instant::now();
        let mut img = GrayImage {
            width: w,
            height: h,
            data: pixels,
        };

        // 91x91 window handles both thick canvas brush strokes and smartphone photos
        img.binarize_adaptive(45, 15);
        img.dilate_strokes();
        let boxes = img.find_connected_components(40);

        let mut number = String::new();
        let mut digit_entries = Vec::with_capacity(boxes.len());

        for bbox in &boxes {
            let glyph = img.crop(bbox);
            let tensor = glyph.normalize_for_mnist();
            let (digit, conf) = cnn.predict(&tensor);
            number.push_str(&digit.to_string());
            digit_entries.push(format!(
                r#"{{"digit":{},"confidence":{:.2}}}"#,
                digit,
                conf * 100.0
            ));
        }

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let json = format!(
            r#"{{"number":"{}","ms":{:.3},"digits":[{}]}}"#,
            number,
            elapsed_ms,
            digit_entries.join(",")
        );

        send_response(&mut out_stream, "200 OK", "application/json", json.as_bytes())
    } else {
        send_response(&mut out_stream, "404 Not Found", "text/plain", b"Not Found")
    }
}

fn main() -> io::Result<()> {
    let cnn = Arc::new(MnistCnn::load());
    let port = std::env::var("PORT").unwrap_or_else(|_| "8000".to_string());
    let addr = format!("0.0.0.0:{}", port);
    let listener = TcpListener::bind(&addr)?;

    println!("Pure Rust OCR Server listening on http://{}", addr);

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let model = Arc::clone(&cnn);
                thread::spawn(move || {
                    if let Err(e) = handle_client(s, model) {
                        eprintln!("Request error: {}", e);
                    }
                });
            }
            Err(e) => eprintln!("Connection error: {}", e),
        }
    }
    Ok(())
}