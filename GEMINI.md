# Project Rules

## Quy tắc quản lý và xóa tập tin (File Management & Deletion Safety)
- **Không được xóa trực tiếp file**: Khi cần xóa tập tin hoặc thư mục, không sử dụng lệnh xóa vĩnh viễn (như `Remove-Item -Force`, `rm`, `unlink` trực tiếp trên mã nguồn/dữ liệu người dùng). Thay vào đó, hãy chuyển vào thùng rác (Recycle Bin / Trash).
- **Trường hợp ngoại lệ**: Được phép xóa trực tiếp đối với:
  - Các tập tin tạm thời do chính tiến trình/test tự sinh ra trong runtime (ví dụ: `tmp_*.json`, `tmp_*.npz`, cache tạm trong thư mục `tempfile`).
  - Các file hoàn toàn không quan trọng hoặc có thể tự động tạo lại / phục hồi ngay lập tức mà không gây mất mát dữ liệu của người dùng.

