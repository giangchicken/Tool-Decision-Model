# Tool-Decision-Model

Mô hình quyết định gọi tool cho voicebot: đọc prompt hệ thống, danh sách tool và hội thoại (lời khách là chữ do ASR ra), rồi quyết định gọi tool nào với tham số gì, hoặc không gọi. Repo gồm nhà máy sinh dữ liệu, các kiến trúc mô hình, vòng train, eval và đo độ trễ. Tiếng Việt trước, sau đó tiếng Anh và các tiếng Đông Nam Á.

Thiết kế và kế hoạch: `docs/decision-model-codebase/spec.md` và `plan.md` (thư mục `docs/` không lên git).

## Thư mục

Code chia theo pha của một vòng thí nghiệm. Các pha chỉ trao đổi qua file JSONL có `schema_version`.

Cây dưới đây là bố cục đích. Hiện mới có `configs/endpoints/`, `dataset/`, `legacy/`, `models/` và `Agent.md`; các thư mục còn lại được tạo ở task tương ứng trong plan.

```
Agent.md                  # luật đặt tên hàm và biến
configs/
  endpoints/              # endpoint LLM; khóa và địa chỉ đọc từ biến môi trường, xem .env.example
  ingest/  generate/  experiments/  bench/
generation_input/         # đầu vào viết tay của nhà máy dữ liệu
src/tdm/                  # package chính
  schema/  llm/           # dùng chung
  ingest/                 # pha 1: đọc thoại mẫu, thống kê
  generate/               # pha 2: pool tool, sinh bản ghi, toán tử làm giàu
  validate/               # pha 3: kiểm luật, judge, chia split
  render/                 # pha 4: bản ghi -> đầu vào cho một kiến trúc
  models/  train/         # pha 5: backbone, kiến trúc, phương pháp train
  eval/                   # pha 6: chỉ số theo lát
  bench/                  # pha 7: độ trễ
scripts/  tests/
dataset/                  # dữ liệu, không lên git
  raw/  pools/  records/  eval/  legacy_fc/
  example_transcript/agent-example/   # file export agent mẫu
models/                   # checkpoint, không lên git
runs/                     # mỗi lần train một thư mục, không lên git
legacy/                   # pipeline cũ, xem bên dưới
```

## Lệnh hay dùng

Package `tdm` đang được dựng (P1 trong plan); các lệnh dưới đây chạy được khi pha tương ứng xong.

```bash
uv run tdm inputs validate --path generation_input/                     # kiểm file đầu vào
uv run tdm generate records --config configs/generate/v1-vi.yaml        # sinh bản ghi
uv run tdm validate --config configs/generate/v1-vi.yaml                # kiểm và chia split
uv run tdm train --config configs/experiments/<thí-nghiệm>.yaml         # train
uv run tdm eval run --config configs/experiments/<thí-nghiệm>.yaml      # eval theo lát
```

Khóa API: chép `.env.example` thành `.env` rồi điền. Không commit `.env` hay `configs/*.json`.

## `legacy/`

Pipeline cũ fine-tune Gemma-4 E2B gọi tool trên dữ liệu `fc_*`, chuyển vào đây ngày 2026-12-05, giữ nguyên nội dung. Code mới không import từ `legacy/`.

- `legacy/fc_pipeline/src/`: code và notebook cũ (`data`, `model`, `generate`, `analyze`, `core`, `notebooks`).
- `legacy/fc_pipeline/generator/`, `legacy/fc_pipeline/valid/`: script sinh và kiểm dữ liệu cũ cùng kết quả (không lên git).
- `legacy/scratch/`: file nháp cũ (không lên git).
- Dữ liệu cũ nằm ở `dataset/legacy_fc/`.

Phần CPU của pipeline cũ vẫn chạy được:

```bash
python3 legacy/fc_pipeline/src/data/base_dataset.py
python3 legacy/fc_pipeline/src/data/custom_check.py --full
```

Chỉ ba file trong `legacy/fc_pipeline/src/data/` (`base_dataset.py`, `custom_check.py`, `dataset_gemma4.py`) được sửa đường dẫn: gốc repo cho `models/`, `dataset/legacy_fc/` cho dữ liệu. Script nào chỉ đọc dữ liệu qua `sample_records()` của `base_dataset.py` cũng chạy được. Các script cũ khác vẫn tính gốc repo từ vị trí file của chúng (nay thành `legacy/fc_pipeline/` hoặc `legacy/`), nên đường dẫn tới `dataset/` và `models/` của chúng hỏng.
