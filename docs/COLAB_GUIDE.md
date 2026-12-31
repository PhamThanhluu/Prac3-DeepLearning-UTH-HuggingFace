# Hướng dẫn chạy trên Google Colab GPU T4 (`COLAB_GUIDE.md`)

## 1. Bật GPU T4 trên Colab

1. Vào **Google Colab** → mở notebook phần việc của bạn (Upload hoặc mở trực tiếp từ GitHub).
2. Vào menu **Runtime → Change runtime type**.
3. Mục **Hardware accelerator**: chọn **T4 GPU** → nhấn **Save**.
4. Chạy ô kiểm tra GPU:
   ```python
   import torch
   print("CUDA available:", torch.cuda.is_available())
   if torch.cuda.is_available():
       print("GPU:", torch.cuda.get_device_name(0))
   ```

---

## 2. Cài đặt thư viện & lấy repo

```python
!pip install -q "transformers>=4.46" "datasets>=3.0" evaluate "accelerate>=0.26" scikit-learn tensorboard matplotlib pandas
```

Nếu chạy bằng cách clone repo trực tiếp trên Colab:
```python
!git clone https://github.com/PhamThanhluu/Prac3-DeepLearning-UTH-HuggingFace.git
%cd Prac3-DeepLearning-UTH-HuggingFace
!git checkout -b feat/<ten-phan-viec>   # hoặc checkout nhánh đã tạo
```

> **Mẹo:** Mỗi notebook nên tự chạy độc lập được (chỉ cần đúng cấu trúc đường dẫn tương đối `report/...` và `runs/...`). Nếu bạn upload riêng 1 file `.ipynb` lên Colab, kết quả sẽ nằm ở `/content/report/` và `/content/runs/`.

---

## 3. Lưu ý dung lượng đĩa & thời gian chạy

- Colab miễn phí có ổ đĩa hạn chế. Sau mỗi run trong `01`–`03`, sau khi đã evaluate trên `val`/`test` và lưu JSON + ảnh + TensorBoard log, nên **xóa thư mục checkpoint tạm** `results/<model_key>/<run_name>` (`shutil.rmtree(...)`).
- Luôn bật `fp16=torch.cuda.is_available()` và `save_total_limit=1` để chạy nhanh và tiết kiệm đĩa.
- Tránh để tab Colab ngủ quên lâu (bị ngắt kết nối). Nên chạy lần lượt từng run và lưu JSON ngay sau mỗi run xong.

---

## 4. Tải kết quả (`report/` và `runs/`) về máy để đẩy Git

Nếu bạn chạy trực tiếp trên Colab (không mount Google Drive):
```python
# Nén chỉ report/ và runs/ của phần mình (KHÔNG nén results/ hay checkpoint)
!zip -r my_lab3_outputs.zip report/<model_key> runs/<model_key>

from google.colab import files
files.download("my_lab3_outputs.zip")
```

Sau đó ở máy cá nhân:
1. Giải nén `report/<model_key>` và `runs/<model_key>` vào đúng vị trí gốc repo `Prac3-DeepLearning-UTH-HuggingFace/`.
2. Tải file notebook `.ipynb` đã chạy (File → Download → Download `.ipynb`) và ghi đè đúng file của mình trong `notebooks/`.
3. Kiểm tra `git status` (chắc chắn không có `results/`, `*.safetensors`, `*.bin`, `*.zip`).
4. `git add`, `git commit`, `git push` lên nhánh `feat/<ten-phan-viec>` và mở PR vào `main`.
