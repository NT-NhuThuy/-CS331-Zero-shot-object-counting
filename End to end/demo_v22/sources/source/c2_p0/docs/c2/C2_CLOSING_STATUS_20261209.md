# CS331 C2 — BÁO CÁO CHỐT EVIDENCE V4/V5 (09/12/2026)

## Kết luận nhanh

- **Đã chứng minh được:** restore CountGD++/BERT; CUDA extension compatibility build và numeric test; CountGD++ model GPU smoke; V7/Qwen live inference; V7.5 tiling thật với 448 detector forwards; Qwen V5 reprompt trả panel đúng format.
- **Chưa chứng minh được:** CountGD++ full-live tương đương B0 canonical; V7.5 gốc chấp nhận recovery; MAE/FSC1301 chính thức; V5 count 179 chính xác.
- **Khuyến nghị:** DỪNG chạy GPU mới để kịp bàn giao. Giữ V4 làm bằng chứng live, V5 làm chẩn đoán prompt, và đóng PR Gradio dưới nhãn experimental/diagnostic, không claim parity.

## Kết quả có thể đối chiếu

| Kiểm thử | Nguồn | Kết quả | Cách hiểu đúng |
|---|---|---|---|
| CUDA + CountGD++ smoke | V4 summary | PASS (compatibility runtime) | Chứng minh chạy GPU, không chứng minh parity |
| `POS__1458__keyboard_keys` | V4 `full_live_1458/prediction.json` | CountGD++ full-live B0=13, V7=13; 4 Qwen calls | B0 canonical=12, sai khác 1 count |
| Box parity spot-check | V4 summary `b0_comparison` | 12 box pairs; mean IoU=0.995566; max score diff=0.026334 | Không đạt điều kiện parity nghiêm ngặt |
| `POS__1456__keyboard_keys` | V4 `v75_1456/prediction.json` | Frozen B0=3, V7=1, final=1 | V7.5 gốc không được chấp nhận |
| Tile inference | V4 `stage4_v75_gate.json` | Grid4=158, grid8=183, grid12=175; 448 detector forwards | Count ứng viên sau tiling, chưa phải GT/instance count được xác minh |
| Qwen panel gốc | V4 `stage4_v75_gate.json` | `0\n0\n0\n0\n0\n0` | Parse FAIL, recovery rejected |
| Qwen reprompt | V5 `V5_DIAGNOSTIC_RESULT.json` | 2 Qwen calls, 0 detector forwards; 5 YES / 1 NO | Panel hợp lệ, diagnostic gate PASS |
| V5 diagnostic composed count | V5 result | **179** | Trung bình làm tròn của 183 và 175, **không phải số đếm chính thức** |

## Vì sao không dùng 179 làm kết quả chính thức?

1. V5 **đổi prompt** (có nêu riêng `keyboard key`), do đó là một operating point khác V7.5 gốc.
2. Qwen chỉ xác nhận **5 trong 6 vùng được lấy mẫu**; không xác minh toàn bộ 175–183 detection. Không thể suy từ 5/6 sang 179 đối tượng đúng.
3. Tiling có thể tạo trùng hoặc phát hiện sai. Chưa có kiểm chứng held-out và ground-truth evaluation độc lập.
4. Full-live 1458 cho 13 trong khi frozen B0 là 12; runtime compatibility khác canonical.

## Trạng thái phần mềm

- Code Gradio/CLI: file `C2_GRADIO_E2E_HANDOFF_20261209.zip`; **CPU tests 5/5 PASS** tại môi trường kiểm tra hiện tại.
- Code chưa được push/merge trong bước này; PR cần người có quyền ghi lên repo nhóm.
- V4 và V5 là **GPU evidence** độc lập; không tự động chứng minh rằng mọi cấu hình triển khai Gradio đã chạy end-to-end.
- Historical FSC1301 MAE 14.3051 thuộc baseline lịch sử **parity FAIL** (102/1301 B0 count mismatches), không dùng làm kết quả FINAL.

## Bàn giao ngay (không cần thêm Kaggle)

1. Giữ nguyên 3 ZIP gốc (source handoff, V4 output, V5 output), cùng manifest SHA256 trong gói này.
2. Người có quyền push cài gói Gradio bằng `scripts/install_to_repo.sh` theo README trong source handoff; chạy `PYTHONPATH=src:. python -m pytest -q tests/test_c2_demo.py` và mở **non-draft PR** vào `main` sau review. Không merge trực tiếp.
3. Đính kèm PR phần `C2_PR_EVIDENCE_UPDATE.md` trong gói này; nếu demo ngay, dùng CPU historical replay và dán nhãn **REPLAY / PARITY FAIL**; nếu trình bày live, dùng bằng chứng V4 ghi rõ **recorded live evidence**, không mô tả như inference đang chạy.
4. Để benchmark chính thức: cần thống nhất runtime/protocol, tái tạo B0 parity, chạy trên canonical cohort và đánh giá bằng shared evaluator. Đây là việc **chưa hoàn tất**.

## Giới hạn chia sẻ

Không commit weights, ảnh dataset, token, GT, hoặc dữ liệu `eval_only/`. Các ZIP evidence được bàn giao ngoài repo nếu có chứa ảnh/metadata từ Kaggle. Gói này không chứa weights hoặc GT.
