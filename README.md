<p align="center">
  <img src="assets/logo.png" alt="STS-01 Logo" width="128" />
</p>

# STS-01

STS-01 (Separate The Stems - 01) là ứng dụng tách nhạc thành từng track riêng chạy trực tiếp trên máy Windows, không cần gửi file lên máy chủ bên ngoài.

## Ứng dụng này làm gì?

- Tách một bản nhạc thành tối đa 7 track: Vocals (giọng hát), Instrumental (nhạc nền), Drums (trống), Bass, Guitar, Piano và Other. Bạn có thể tick chọn đúng những track cần tách thay vì tách hết.
- Chạy hai model ONNX cục bộ là Mel-Band RoFormer (tách giọng hát và nhạc nền) kết hợp HTDemucs (tách nhạc cụ), có chế độ tách tầng để đưa phần nhạc nền từ Mel-Band sang HTDemucs tách tiếp cho sạch hơn.
- Mở file âm thanh sẵn có trên máy (WAV, FLAC, MP3, OGG, M4A, AAC) hoặc dán link YouTube / link âm thanh web để tải thẳng về máy qua `yt-dlp`.
- Kéo chọn một đoạn ngay trên waveform nếu chỉ muốn tách thử đoạn đó thay vì chờ xử lý cả bài. Khi kéo rộng vùng chọn và tách tiếp, đoạn mới sẽ được ghép nối vào đúng vị trí trên track hiện có.
- Nghe thử và trộn lại các track ngay trong giao diện chính: phát/tạm dừng, lặp lại vùng đang chọn, phóng to thu nhỏ bằng cuộn chuột, giữ chuột phải để trượt timeline, chỉnh âm lượng (-24 dB đến +6 dB), pan trái/phải, bật Solo/Mute và sắp xếp lại thứ tự track.
- Xuất các stem đã chọn sang MP3 320 kbps, WAV (16-bit / 24-bit), FLAC hoặc OGG, kèm tùy chọn giữ lại hay cắt gọn khoảng lặng.
- Chạy được ở hai chế độ: ứng dụng desktop (`--native`) hoặc web server (`--server`) để mở qua trình duyệt. Giao diện hỗ trợ chuyển đổi nhanh giữa tiếng Việt và tiếng Anh, chạy tăng tốc trên GPU NVIDIA (CUDA), GPU AMD/Intel (DirectML) hoặc CPU, có chế độ tiết kiệm VRAM cho máy GPU 6 GB.

## Yêu cầu

- Windows 10/11 (64-bit)
- **Python 3.10 trở lên** — tải tại [python.org](https://www.python.org/downloads/) (nhớ tick **Add Python to PATH**) hoặc cài bằng `winget install Python.Python.3.11`
- **Git** — dùng để clone mã nguồn
- **FFmpeg** (cần khi xuất MP3/OGG hoặc tải nhạc từ link YouTube):
  ```bat
  winget install Gyan.FFmpeg
  ```

## 1. Clone repo

```bat
git clone https://github.com/EnderZip/STS01-clean.git
cd STS01-clean
```

Các file trọng số model ONNX không nằm sẵn trong repo để giữ dung lượng nhẹ; bước `setup.bat` bên dưới sẽ tự tải đủ model từ HuggingFace vào thư mục `weights/`.

## 2. Cài đặt môi trường & GPU

Chọn 1 trong 3 file `.bat` ở thư mục gốc (nhấp đúp hoặc chạy trong terminal):

- **`setup.bat`** — Cài trọn gói: tạo `.venv`, cài thư viện Python, tải model ONNX còn thiếu và cài cả 2 backend GPU (**CUDA** + **DirectML**).
- **`setup_cuda.bat`** — Dành cho GPU **NVIDIA**: chỉ cài backend **CUDA** (tự cài thêm gói runtime CUDA 12 / cuDNN 9 nếu máy chưa có sẵn).
- **`setup_directml.bat`** — Dành cho GPU **AMD / Intel** (hoặc chạy DirectX 12 trên NVIDIA): chỉ cài backend **DirectML**, bỏ qua các gói CUDA nặng.

### Một số tùy chọn dòng lệnh (khi chạy qua CMD / PowerShell)

```bat
setup.bat --backend cpu          :: Chỉ chạy CPU, bỏ qua cài GPU backend
setup.bat --skip-models          :: Bỏ qua tải model (có thể tải sau trong ứng dụng)
setup.bat --skip-cuda-libs       :: Bỏ qua tải gói CUDA 12 / cuDNN 9 nếu máy đã cài sẵn
setup.bat --reinstall-backends   :: Cài lại backend CUDA / DirectML
setup.bat --recreate-venv        :: Xóa và tạo mới môi trường ảo .venv
```

## 3. Chạy ứng dụng

### Chế độ Desktop (Native)

Nhấp đúp **`start_native.bat`** hoặc chạy:

```bat
start_native.bat
```

Phát âm thanh trực tiếp ra thiết bị đầu ra trên máy, cho phép chọn API tăng tốc phần cứng (CUDA / DirectML / CPU), độ chính xác (FP16 / FP32) và chọn thư mục xuất file.

### Chế độ Web Server

Nhấp đúp **`start_web.bat`** hoặc chạy:

```bat
start_web.bat
```

Mở trình duyệt tại `http://127.0.0.1:8080`. Khi xuất trên bản web, ứng dụng sẽ tự đóng gói các stem thành file `.zip` và tải về qua trình duyệt.

Có thể đổi địa chỉ hoặc cổng (ví dụ mở cho các máy khác trong mạng LAN):

```bat
start_web.bat --host 0.0.0.0 --port 8080
```

### Chạy thủ công (không dùng file `.bat`)

```bat
.venv\Scripts\activate.bat
python main.py --native
python main.py --server --port 8080
```

## Chạy kiểm thử

```bat
.venv\Scripts\python -m unittest discover -s . -p "test_*.py"
```

## Một số lỗi thường gặp

- **Không xuất được MP3/OGG hoặc lỗi khi dán link YouTube**: Máy chưa có `ffmpeg` trên `PATH`. Cài bằng `winget install Gyan.FFmpeg` rồi đóng và mở lại terminal/ứng dụng.
- **`setup.bat` báo không tìm thấy Python 3.10+**: Cài Python 3.10+ từ python.org và tick chọn **Add Python to PATH**, sau đó mở lại terminal và chạy lại `setup.bat`.
- **Thiếu model khi bấm tách stem**: Chạy lại `setup.bat` (không kèm `--skip-models`) để tải đủ file ONNX vào thư mục `weights/`.

## Nguồn model & giấy phép

- Mel-Band RoFormer: trọng số gốc từ Kimberley Jensen / ZFTurbo và bản chuyển ONNX từ `audiojs/mel-roformer` (giấy phép MIT).
- HTDemucs (FT & 6s): mã nguồn từ Meta Research (`facebookresearch/demucs`) và bản chuyển ONNX từ `StemSplitio` (mã nguồn theo giấy phép MIT; trọng số huấn luyện sẵn dùng cho mục đích cá nhân và nghiên cứu).
