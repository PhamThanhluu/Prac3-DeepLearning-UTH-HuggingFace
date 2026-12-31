# Quy trình làm việc với Git (`GIT_WORKFLOW.md`)

## 1. Quy tắc nhánh (Branching)

- Nhánh **`main`** luôn ở trạng thái sạch và ổn định. **KHÔNG commit hoặc push trực tiếp lên `main`.**
- Mỗi thành viên tạo **1 nhánh tính năng riêng** từ `main` mới nhất:
  - Hoài Nam (`#1`): `feat/base-pipeline`
  - Tiến Lợi (`#2`): `feat/distilbert`
  - Minh Huy (`#3`): `feat/bert`
  - Dương Bảo (`#4`): `feat/roberta`
  - Thành Danh (`#5`): `feat/tensorboard`
  - Thành Lưu (`#6`): `feat/evaluation-conclusion`

```bash
git checkout main
git pull origin main
git checkout -b feat/<ten-phan-viec>
```

---

## 2. Quy tắc Commit Message

Dùng tiền tố ngắn gọn để dễ theo dõi lịch sử:
- `feat(<phan>): ...` — thêm/hoàn thành code, notebook hoặc kết quả thực nghiệm.
- `fix(<phan>): ...` — sửa lỗi code, sai đường dẫn, sai JSON schema.
- `docs(<phan>): ...` — cập nhật báo cáo `.md`, `AI_USAGE`, `README.md`.
- `chore(<phan>): ...` — dọn dẹp file thừa, cập nhật `.gitignore`.

Ví dụ:
```bash
git commit -m "feat(distilbert): hoan thanh 4 run FE/FT, JSON va TensorBoard logs"
git commit -m "docs(bert): bo sung bao cao ca nhan va AI usage"
```

---

## 3. Những thứ TUYỆT ĐỐI KHÔNG commit

- Thư mục checkpoint tạm của Hugging Face: `results/`, `checkpoints/`, `outputs/`, `finetuned_*/`.
- File trọng số nặng: `*.safetensors`, `*.bin`, `*.pt`, `*.pth`.
- Cache tải dữ liệu/model: `.cache/`, `hf_cache/`, `wandb/`.
- Môi trường ảo: `.venv/`, `venv/`.

Trước khi `git commit`, luôn kiểm tra bằng:
```bash
git status
```

---

## 4. Mẫu mô tả Pull Request (PR)

Khi mở PR (`base: main ← compare: feat/<ten-phan-viec>`), điền ngắn gọn:

```markdown
## Tóm tắt
- Đã hoàn thành phần việc: <tên phần>
- Closes #<số-issue>

## Checklist trước khi merge
- [ ] Notebook chạy hết từ đầu đến cuối không lỗi trên Colab T4
- [ ] Đã dùng đúng `SEED = 42`, `MAX_LENGTH = 128`, chuẩn `PIPELINE_STANDARD.md`
- [ ] Đã xuất đủ JSON đúng schema và log TensorBoard (với #2, #3, #4)
- [ ] Đã kèm báo cáo cá nhân `.md` và khai báo `AI_USAGE`
- [ ] Không commit checkpoint/file nặng
```

---

## 5. Xử lý conflict file `.ipynb`

- Mỗi thành viên chỉ sửa **đúng file notebook và thư mục `report/<phần>/`, `runs/<phần>/` của mình** để tránh conflict.
- Nếu gặp conflict trên notebook khi rebase/merge:
  1. Giữ lại phần của bạn (file notebook riêng) hoặc nhờ Leader (`@hoainam19042006`) kiểm tra.
  2. Không sửa trực tiếp JSON của `.ipynb` nếu chưa rành; mở bằng Jupyter/VS Code hoặc dùng `nbstripout`/`git checkout --ours|--theirs <file>`.
  3. Sau khi giải quyết conflict, mở lại notebook kiểm tra JSON hợp lệ trước khi commit.
