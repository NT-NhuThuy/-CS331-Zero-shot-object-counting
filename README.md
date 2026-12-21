# UNICOUNT · CS331 Zero-shot Object Counting

UNICOUNT nhận một ảnh và tên đối tượng cần đếm. Nhóm dùng CountGD++ để đề xuất các vùng ứng viên, sau đó kiểm tra các vùng bỏ sót, sai lớp hoặc trùng đối tượng. Repository có bản demo ghép cặp UNICOUNT V2.2 cho máy GPU152 và gói CountLab để kiểm tra từng quyết định đếm trên CPU.

| Muốn xem | Bắt đầu từ |
|---|---|
| Giao diện đếm trên ảnh và so sánh với CountGD++ | [Demo V2.2 và các chế độ chạy](End%20to%20end/demo_v22/README_SELECTED_DEMO.md) · [Mã giao diện và worker](End%20to%20end/demo_v22/website_v22/) |
| Chạy thử ngay trên máy cá nhân | Ví dụ CPU bên dưới · [Dữ liệu đầu vào của ví dụ](fixtures/unified_toy.json) |
| Đọc cách tái lập bản GPU | [Điều kiện triển khai GPU152](End%20to%20end/demo_v22/README_SOURCE_SNAPSHOT.md) · [Mã nguồn end-to-end và phiên bản model](End%20to%20end/README_EXPORT.md) |
| Đối chiếu số liệu báo cáo | [Kết quả theo tập dữ liệu và giới hạn so sánh](paper/claim_ledger.csv) · [Kiểm toán nghiên cứu](docs/verification/UNIFIED_RESEARCH_AUDIT_20261114.md) |

## Chạy một ví dụ CPU

Từ thư mục gốc, tạo môi trường Python 3.10 trở lên. Trên Linux hoặc macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Trên Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Cài gói và chạy truy vấn mẫu `chair`. Ví dụ dùng bằng chứng ứng viên có sẵn trong Git, chạy được khi máy chỉ có CPU.

```sh
python -m pip install -e ".[test]"
countlab-method --input fixtures/unified_toy.json --config configs/method/unicount_v1.json --out toy_result.json
```

Kết quả mong đợi trên terminal là **`count=2`, `status=partial`**. Mở `toy_result.json` để xem lý do: một ghế trong ảnh toàn cảnh được giữ, ứng viên `b-false` bị loại, hai vùng từ các tile được gộp thành một ghế. Trường `evidence_trace` ghi lại từng bước. `partial` cho biết số đếm chỉ bao phủ các ứng viên đã quan sát. Khi chạy lại, chọn tên `--out` mới vì lệnh chỉ tạo file mới.

## Kiểm thử

Chạy các test của gói chính và hai bộ kiểm tra artifact từ thư mục gốc:

```sh
python -m pytest -q tests
python -m pytest -q legacy/thuy/branch
python -m pytest -q legacy/loc/tools/praco_test1/test_verify_praco_artifacts.py
```

Trên Linux hoặc WSL, chạy thêm test của demo V2.2 từ cùng môi trường Python. Các test dùng model giả lập để kiểm tra việc chọn phương pháp, trả baseline và xử lý lỗi của worker.

```sh
cd "End to end/demo_v22"
python -B -m unittest discover -s tests -v
```

## Demo và kết quả nghiên cứu

Demo V2.2 mặc định chạy cặp CountGD++ và UNICOUNT V2 stable trên cùng ảnh và truy vấn. Giao diện cũng cho chọn riêng C1, C2, C3 hoặc chạy so sánh tất cả. Chạy live cần cấu hình của máy triển khai, checkpoint, CUDA extension và các môi trường model tương ứng. [Hướng dẫn triển khai](End%20to%20end/demo_v22/README_SOURCE_SNAPSHOT.md)

| Thành phần | Đóng góp | Mã và bằng chứng |
|---|---|---|
| C1 · Thư | Đặc trưng rủi ro và phân bổ lượt kiểm tra ứng viên | [Adapter đặc trưng](src/countlab/integrations/thu_features.py) · [Router](src/countlab/method/router.py) |
| C2 · Lộc | Phản hồi V7, tìm lại đối tượng trên các tile ở V7.5 và kiểm tra bằng Qwen | [Demo C2](README_C2_DEMO.md) · [Báo cáo V4/V5](docs/c2/C2_CLOSING_STATUS_20261209.md) |
| C3 · Thúy | Đối chiếu danh tính và hợp nhất bằng chứng giữa các vùng | [Xử lý danh tính](src/countlab/method/identity.py) · [Mã nghiên cứu FQIE](legacy/thuy/) |

C2 V4 có lần chạy GPU thật. Trên `1458.jpg`, baseline trả 13 so với 12 của B0 chuẩn, nên parity vẫn chưa đạt. Giá trị 179 của V5 chỉ thuộc thử nghiệm chẩn đoán. Các số liệu FSC, PrACo và LVIS dùng tập dữ liệu và giao thức riêng, cần đọc cùng điều kiện của từng phép đo. [Báo cáo C2](docs/c2/C2_CLOSING_STATUS_20261209.md) · [Bảng kết quả và giới hạn](paper/claim_ledger.csv)

## Công cụ CountLab

- `countlab-method` và `countlab-batch` chạy lại quyết định từ manifest bằng chứng cho một hoặc nhiều truy vấn. `countlab-import-fqie` chuyển artifact FQIE sang định dạng này. [Đặc tả phương pháp](docs/method/METHOD_V1.md)
- `countlab-preflight` kiểm tra đường dẫn, dependency và các giá trị khóa trước khi dùng `countlab-online` cho suy luận thật. Chọn cấu hình đúng với backend: [native single-pass](configs/integrations/native_single_pass_example.json) hoặc [official pseudo3](configs/integrations/official_pseudo3_example.json).
- [Hướng dẫn cho thành viên](docs/TEAM_START_HERE.md) ghi phân công và các tiêu chí G0–G4. [Mã nghiên cứu gốc](legacy/) lưu các phiên bản dùng để đối chiếu.
