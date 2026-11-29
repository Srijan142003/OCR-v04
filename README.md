# OCR-v04 — Zero-Dependency Multi-Digit Handwritten OCR Engine & Mobile Web Scanner in Pure Rust

**OCR-v04** (`pure_rust_ocr`) is a self-contained computer vision pipeline, Convolutional Neural Network (CNN) inference engine, and multi-threaded HTTP web scanner built **100% in Rust using only the standard library (`std`)**.

With an empty `[dependencies]` table in `Cargo.toml`, every stage of execution—from integral-image adaptive thresholding and morphological dilation to 2D convolutions, max pooling, softmax classification, and raw TCP socket HTTP parsing—is implemented from scratch without OpenCV, BLAS, or third-party web frameworks.

---

## Table of Contents

1. [Core Capabilities](#core-capabilities)
2. [End-to-End Architecture](#end-to-end-architecture)
3. [Computer Vision Preprocessing Pipeline](#computer-vision-preprocessing-pipeline)
4. [CNN Architecture & Binary Weight Format](#cnn-architecture--binary-weight-format)
5. [Project Structure](#project-structure)
6. [Local Setup & Usage](#local-setup--usage)
7. [Mobile LAN Testing (WSL2 Port Forwarding)](#mobile-lan-testing-wsl2-port-forwarding)
8. [Cloud Deployment on Render](#cloud-deployment-on-render)
9. [HTTP API Reference](#http-api-reference)
10. [Design Trade-Offs & Performance](#design-trade-offs--performance)

---

## Core Capabilities

- **Strict Zero-Dependency Rust (`std` Only):** Compiles with zero external Cargo crates, guaranteeing fast builds, zero supply-chain bloat, and a single self-contained executable.
- **Compile-Time Weight Embedding:** Bakes pre-trained, BatchNorm-folded float32 parameters (`model_weights.bin`) directly into the binary via `include_bytes!`, removing external file-path dependencies during container or cloud deployment.
- **Real-World Camera Robustness:** Designed specifically to handle uneven ambient lighting, paper shadows, and thin ballpoint pen strokes captured from smartphone cameras alongside thick mouse/touch canvas strokes.
- **Zero-Allocation Client Image Decoding:** Offloads JPEG/PNG/WebP decoding and downscaling to the browser's native HTML5 `<canvas>`, transmitting compact 8-bit grayscale byte buffers (`width * height` bytes) over HTTP to Rust.
- **Multi-Threaded HTTP Server & Responsive UI:** Uses `std::net::TcpListener` with `Arc<MnistCnn>` and per-request worker threads to serve both the embedded dark-mode mobile UI (`GET /`) and inference endpoint (`POST /predict`) with sub-10 ms server-side latency.

---

## End-to-End Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                        Browser / Mobile Client                          │
│  • Rear Camera Capture (<input accept="image/*" capture="environment">) │
│  • Interactive HTML5 Freehand Drawing Pad (700×240)                     │
│  • Downscales image <= 800px & converts RGBA -> 8-bit Grayscale buffer  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │  POST /predict?w=<W>&h=<H>
                                     │  Content-Type: application/octet-stream
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                 Pure Rust HTTP Server (std::net::TcpListener)           │
│                                                                         │
│  1. Integral-Image Adaptive Mean Thresholding (91×91 window, C = 15)    │
│  2. 3×3 Morphological Stroke Dilation (8-neighborhood thickening)       │
│  3. 8-Connected Component Labeling + Median-Height Row Quantization     │
│  4. Aspect-Ratio-Preserving 20×20 Resize + Center-of-Mass (14,14) Shift │
│  5. Custom CNN Forward Pass (Conv2D -> ReLU -> MaxPool -> Dense)        │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │  HTTP/1.1 200 OK (application/json)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  {                                                                      │
│    "number": "7961254938",                                              │
│    "ms": 5.142,                                                         │
│    "digits": [                                                          │
│      { "digit": 7, "confidence": 99.98 },                               │
│      { "digit": 9, "confidence": 99.14 }, ...                           │
│    ]                                                                    │
│  }                                                                      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Computer Vision Preprocessing Pipeline

Standard MNIST models fail on raw smartphone photos due to global brightness gradients, hairline pen strokes, and uncentered bounding boxes. `GrayImage` resolves these with four deterministic stages:

1. **$O(1)$ Integral-Image Adaptive Mean Thresholding (`binarize_adaptive`)**
   - Computes a 64-bit summed-area table (`integral`) in a single pass over the image.
   - Evaluates the local mean intensity across a $91 \times 91$ window (`radius = 45`) around every pixel in constant time.
   - Classifies a pixel as foreground ink (`0`) if `pixel < local_mean - 15`, eliminating page shadows and lighting falloff while preserving both thick brush strokes and faint ink.
2. **$3 \times 3$ Morphological Dilation (`dilate_strokes`)**
   - Expands every foreground ink pixel across its 8 immediate neighbors.
   - Connects microscopic gaps in ballpoint pen strokes and matches stroke thickness to the MNIST training distribution.
3. **8-Connected Component Segmentation & Reading-Order Sort (`find_connected_components`)**
   - Uses breadth-first search (`VecDeque`) across 8 directions to extract bounding boxes for every connected ink region.
   - Filters out background noise (`pixel_count < 40`, `height < 10`) and page borders (`width >= 0.75 * img_width` or `height >= 0.75 * img_height`).
   - Computes the median glyph height (`line_height`) to quantize vertical centers (`mid_y / line_height`), guaranteeing a strict total order `(row_bucket, min_x)` for multi-line or slightly slanted handwritten numbers.
4. **Bilinear Scaling & Center-of-Mass Normalization (`normalize_for_mnist`)**
   - Proportionally scales each cropped glyph so its longest side fits within $20 \times 20$ pixels using bilinear interpolation, inverting intensities into `[0.0, 1.0]` (`1.0` = ink, `0.0` = background).
   - Computes the first-order ink centroid $(\bar{x}, \bar{y})$ and translates the glyph inside a $28 \times 28$ tensor so its center of mass aligns at `(14.0, 14.0)`.

---

## CNN Architecture & Binary Weight Format

`MnistCnn` executes a feedforward Convolutional Neural Network trained on MNIST with Batch Normalization layers mathematically folded into the preceding `Conv2D` weights and biases prior to export:

| Layer | Operation | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :--- |
| **Conv1** | `Conv2D(3×3, stride=1, valid)` + `ReLU` | $1 \times 28 \times 28$ | $32 \times 26 \times 26$ | $320$ |
| **Pool1** | `MaxPool2D(2×2, stride=2)` | $32 \times 26 \times 26$ | $32 \times 13 \times 13$ | $0$ |
| **Conv2** | `Conv2D(3×3, stride=1, valid)` + `ReLU` | $32 \times 13 \times 13$ | $64 \times 11 \times 11$ | $18,496$ |
| **Pool2** | `MaxPool2D(2×2, stride=2)` | $64 \times 11 \times 11$ | $64 \times 5 \times 5$ | $0$ |
| **Flatten** | Contiguous CHW row-major view | $64 \times 5 \times 5$ | $1,600$ | $0$ |
| **FC1** | `Dense(1600 → 128)` + `ReLU` | $1,600$ | $128$ | $204,928$ |
| **FC2** | `Dense(128 → 10)` + `Softmax` | $128$ | $10$ | $1,290$ |

- **Total Parameters:** `225,034` (`900,136` bytes in `model_weights.bin`).
- **Serialization Layout:** Contiguous little-endian IEEE-754 `f32` values stored sequentially as `[conv1.w, conv1.b, conv2.w, conv2.b, fc1.w, fc1.b, fc2.w, fc2.b]`.

---

## Project Structure

```text
OCR-v04/
├── Cargo.toml           # Package manifest with zero external dependencies
├── Cargo.lock           # Deterministic build lockfile
├── .gitignore           # Excludes /target and temporary *.pgm debug images
├── model_weights.bin    # Pre-trained little-endian f32 CNN parameters (~879 KB)
├── src/
│   └── main.rs          # Vision pipeline, CNN runtime, HTTP server & embedded UI
└── README.md            # Project documentation
```

---

## Local Setup & Usage

### Prerequisites
- **Rust Toolchain:** `rustc` and `cargo` (version `1.75` or newer).

### Build and Run
```bash
git clone https://github.com/Srijan142003/OCR-v04.git
cd OCR-v04
cargo run --release
```

Once running, the server prints:
```text
Pure Rust OCR Server listening on http://0.0.0.0:8000
```

Open **`http://localhost:8000`** in any browser:
- **Scan / Upload Photo:** Select or capture a photo of handwritten digits on paper.
- **Draw & Recognize:** Write digits on the canvas pad and click **Recognize Canvas**.

---

## Mobile LAN Testing (WSL2 Port Forwarding)

If running inside **WSL2** on Windows and testing from a smartphone on the same Wi-Fi network, forward port `8000` from the Windows host to WSL2 in an **Administrator PowerShell**:

```powershell
$wslIp = (wsl hostname -I).Trim().Split()[0]
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=$wslIp
New-NetFirewallRule -DisplayName "Rust OCR 8000" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
```

Find your Windows Wi-Fi IPv4 address:
```powershell
(Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias "Wi-Fi").IPAddress
```

Open `http://<YOUR_WIFI_IP>:8000` in your mobile browser. *(Note: Modern mobile browsers require HTTPS to launch the live hardware camera viewfinder directly; over plain HTTP on a local network, tapping **Scan / Upload Photo** opens your phone's photo picker and camera gallery).*

To close the forwarded port and firewall rule afterward:
```powershell
netsh interface portproxy delete v4tov4 listenport=8000 listenaddress=0.0.0.0
Remove-NetFirewallRule -DisplayName "Rust OCR 8000"
```

---

## Cloud Deployment on Render

`OCR-v04` is pre-configured for native Rust deployment on **Render** with zero Dockerfile overhead:

1. Create a new **Web Service** on Render connected to `Srijan142003/OCR-v04`.
2. Configure the service settings:
   - **Language / Runtime:** `Rust`
   - **Branch:** `main`
   - **Build Command:** `cargo build --release`
   - **Start Command:** `./target/release/pure_rust_ocr`
3. Deploy the service. Render automatically injects the `PORT` environment variable and serves the app over **HTTPS**, enabling direct rear-camera capture on mobile devices.

---

## HTTP API Reference

### `GET /` and `GET /health`
Returns `200 OK` (`text/html; charset=utf-8`) serving the single-page mobile scanner web application.

### `POST /predict?w={width}&h={height}`
Runs segmentation and CNN inference on a raw 8-bit grayscale image.

- **Query Parameters:**
  - `w` (`usize`): Image width in pixels (`1..`).
  - `h` (`usize`): Image height in pixels (`1..`).
- **Headers:**
  - `Content-Type: application/octet-stream`
  - `Content-Length`: Must equal `w * h` (maximum `8,000,000` bytes).
- **Request Body:** Raw contiguous `u8` grayscale pixels (`0` = black, `255` = white) in row-major order.
- **Success Response (`200 OK`):**
  ```json
  {
    "number": "7961254938",
    "ms": 5.412,
    "digits": [
      { "digit": 7, "confidence": 99.98 },
      { "digit": 9, "confidence": 99.14 },
      { "digit": 6, "confidence": 99.60 },
      { "digit": 1, "confidence": 88.70 },
      { "digit": 2, "confidence": 100.00 },
      { "digit": 5, "confidence": 85.82 },
      { "digit": 4, "confidence": 99.98 },
      { "digit": 9, "confidence": 99.75 },
      { "digit": 3, "confidence": 100.00 },
      { "digit": 8, "confidence": 99.90 }
    ]
  }
  ```

---

## Design Trade-Offs & Performance

- **Why Client-Side Canvas Decoding?** Implementing full baseline/progressive JPEG and PNG DEFLATE decoders from scratch in `std` Rust adds thousands of lines of codec boilerplate. Leveraging the browser's hardware-accelerated `<canvas>` reduces the wire payload to raw luminance bytes and keeps the entire Rust codebase under 800 lines.
- **Latency & Footprint:** Compiled with `--release` (`opt-level = 3`), the binary size is ~1.2 MB (including the 879 KB embedded weights), idle RAM usage is under 5 MB, and end-to-end multi-digit inference executes in ~4–8 ms per frame.
