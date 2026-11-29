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
