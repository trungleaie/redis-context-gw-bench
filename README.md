# redis-context-gw-bench

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![100% local](https://img.shields.io/badge/chi%20ph%C3%AD-0%20%C4%91%E1%BB%93ng%20%C2%B7%20100%25%20local-success)

> **EN:** A small, fully-local benchmark that rebuilds the *on-demand tool discovery* idea ("search mode" of a context
> gateway): the agent has 90 tools but its prompt only carries 2 (`search_tools` + `run_tool`). It measures real input
> tokens of "load everything" vs "search when needed" with Ollama + Redis, same model, same questions, same data.

> [!NOTE]
> Đây là project học tập **tự dựng lại** cơ chế Context Gateway (search mode) để đo kiểm. Đây **không** phải sản phẩm
> chính thức và **không** liên kết với Redis Ltd. "Redis" là thương hiệu của Redis Ltd.

Agent có **90 tool** nhưng prompt chỉ mang **2**. Benchmark đo token thật giữa hai cách, chạy 100% trên máy bạn
(Ollama + Redis), không gọi API trả phí nào.

<p align="center">
  <a href="docs/infographic-2-cach.png">
    <img src="docs/infographic-2-cach.gif" width="520"
         alt="Hai cách đưa tool cho AI. Cách 1 nạp hết: mô tả của cả 90 tool được gửi ở mỗi lượt gọi, khoảng 27.000 token mỗi lượt. Cách 2 search khi cần: chỉ gửi 2 tool cố định và 5 mô tả vừa tìm được, khoảng 600 đến 4.600 token mỗi lượt. Kết quả trên cùng một câu hỏi: input token 54.916 so với 15.201 (giảm 72%), thời gian 105 giây so với 25 giây, cả hai đều trả lời đúng, số lượt gọi tăng từ 2 lên 5. Trên 8 câu hỏi: cùng đúng 8/8, token giảm 80%.">
  </a>
</p>
<p align="center"><sub>Kết quả mẫu trên một máy, một model (<code>qwen3.5:9b</code>). Số của bạn sẽ khác; xem
<a href="#vì-sao-số-của-bạn-có-thể-khác-bài-gốc">lý do</a>. Ảnh động lặp lại sau 19 giây; bấm vào để xem ảnh tĩnh cỡ đầy đủ.</sub></p>

**Mục lục:** [Bắt đầu nhanh](#bắt-đầu-nhanh-không-cần-gõ-lệnh) · [Vấn đề và giải pháp](#vấn-đề-và-giải-pháp) ·
[Kết quả mẫu](#kết-quả-mẫu) · [Cài đặt thủ công](#cài-đặt-thủ-công) · [Chạy benchmark (CLI)](#chạy-benchmark-cli) · [Đọc bảng kết quả](#đọc-bảng-kết-quả) ·
[Dashboard](#dashboard) · [Cấu trúc](#cấu-trúc-project) · [Cấu hình](#cấu-hình) · [Kiểm thử](#kiểm-thử) ·
[Vì sao số của bạn có thể khác](#vì-sao-số-của-bạn-có-thể-khác-bài-gốc) · [Thử nghiệm thêm](#thử-nghiệm-thêm) ·
[Xử lý lỗi](#xử-lý-lỗi-thường-gặp) · [Hạn chế](#hạn-chế-của-bài-benchmark)

---

## Bắt đầu nhanh (không cần gõ lệnh)

Cần cài sẵn: **Python 3.12** (`brew install python@3.12`), [Ollama](https://ollama.com/download) và (tùy chọn, cho Redis)
[Docker Desktop](https://www.docker.com/products/docker-desktop/). Sau đó chỉ một lệnh:

```bash
git clone https://github.com/trungleaie/redis-context-gw-bench.git && cd redis-context-gw-bench
./start.sh        # tự tạo .venv, cài thư viện, tải encoding tiktoken, mở http://127.0.0.1:8501
```

Mọi việc còn lại làm trên dashboard:

1. **⚙ Thiết lập:** bật Ollama, tải `qwen3.5:9b` + `bge-m3` (có thanh tiến trình), bật Docker Desktop và Redis, chạy
   toàn bộ test. Mỗi bước có trạng thái ✅/❌ và nút bấm.
2. **▶ Chạy thử:** chọn một câu, cả 8 câu hoặc câu tự nhập, số lần lặp, chế độ A/B và tham số (`model`, `num_ctx`,
   `top_k`, store, `scale`, thinking), rồi bấm chạy và xem từng bước.
3. **🔎 Trace A/B**, **🧪 Phòng thí nghiệm search**, **📈 Quét tham số**, **🗂 Lịch sử:** xem và so sánh kết quả.
4. Xong việc: **⚙ Thiết lập → Dọn dẹp khi xong việc** (tắt Redis, giải phóng model khỏi RAM).

Lần sau chỉ cần `./start.sh` (bước cài thư viện được bỏ qua nếu `requirements*.txt` không đổi). Dòng lệnh
`run_benchmark.py` vẫn dùng được và cho cùng số liệu.

---

## Vấn đề và giải pháp

**Vấn đề.** Agent thông thường gửi **toàn bộ định nghĩa tool** (tên, mô tả, JSON schema) trong **mọi** lần gọi model.
Có 90 tool mà câu hỏi chỉ cần 2 thì model vẫn phải đọc cả 90, và việc đó lặp lại ở từng bước của vòng lặp agent.

**Giải pháp (on-demand tool discovery).** Agent chỉ khởi đầu với 2 tool:

- `search_tools(query)`: tìm trong catalog bằng vector search và trả về **định nghĩa đầy đủ** của vài tool khớp nhất, để
  model tự chọn tool và tự dựng tham số.
- `run_tool(name, arguments)`: kiểm tra tên và tham số theo JSON schema rồi chuyển lời gọi tới tool thật ở backend.

Bước sau cần loại dữ liệu khác (ví dụ từ support sang billing) thì agent tự gọi `search_tools` lần nữa.

### Chế độ A: Direct (nạp tất cả)

```mermaid
sequenceDiagram
    autonumber
    participant R as Runner
    participant M as Model chat
    participant T as Tool thật
    R->>M: lượt 1: system + câu hỏi + ĐỦ 90 tool (~27K token)
    M-->>R: gọi list_tickets_by_customer, get_latest_invoice
    R->>T: chạy 2 handler
    T-->>R: TCK-1042, TCK-1077 · INV-2291 overdue
    R->>M: lượt 2: lịch sử + kết quả tool + LẠI ĐỦ 90 tool (~27K token)
    M-->>R: câu trả lời cuối
```

### Chế độ B: Search (2 tool gateway)

```mermaid
sequenceDiagram
    autonumber
    participant R as Runner
    participant M as Model chat
    participant E as bge-m3 + vector store
    participant T as Tool thật
    R->>M: lượt 1: system + câu hỏi + CHỈ 2 tool gateway (~0.6K token)
    M-->>R: search_tools("list tickets of a customer by status and priority")
    R->>E: embed query, lấy top 5
    E-->>R: 5 định nghĩa tool (phần lớn thuộc support)
    R->>M: lượt 2: lịch sử có thêm 5 định nghĩa, vẫn 2 tool gateway
    M-->>R: run_tool("list_tickets_by_customer", {...})
    R->>T: kiểm tra schema rồi chạy handler
    T-->>R: TCK-1042, TCK-1077
    R->>M: lượt 3
    M-->>R: search_tools("get latest invoice of a customer")
    R->>E: embed query, lấy top 5
    E-->>R: 5 định nghĩa tool (phần lớn thuộc billing)
    R->>M: lượt 4
    M-->>R: run_tool("get_latest_invoice", {...})
    R->>T: chạy handler
    T-->>R: INV-2291 overdue
    R->>M: lượt 5
    M-->>R: câu trả lời cuối
```

Chế độ B gọi model nhiều lượt hơn, nhưng mỗi lượt chỉ mang 2 tool gateway cộng các định nghĩa đã tìm được. Nếu
`run_tool` sai tên hoặc sai tham số, runner trả lỗi kèm gợi ý để model tự sửa ở lượt kế tiếp.

---

## Kết quả mẫu

Đo trên Apple M2 Pro, 32 GB RAM, Ollama 0.40, `qwen3.5:9b`, `bge-m3`, `num_ctx=49152`, `top_k=5`,
`temperature=0`, `seed=42`. Catalog 90 tool = **109 KB JSON ≈ 27.0K token** (tiktoken `cl100k_base`).

Câu mặc định: *"Khách hàng ACME Corp (mã CUS-007) đang có ticket nào mở với mức ưu tiên urgent không? Và hóa đơn gần
nhất của họ đã được thanh toán chưa?"*

| Chỉ số                           | Direct (A) | Search (B) | Chênh |
|----------------------------------|-----------:|-----------:|------:|
| Tool defs mỗi lượt gọi           |   109.0 KB |     1.5 KB | -99%  |
| Số lượt gọi model                |          2 |          5 |   +3  |
| Input tokens (ước tính)          |     54,916 |     15,201 | -72%  |
| Input tokens (Ollama báo)        |     50,775 |     15,271 | -70%  |
| Token mới nếu có prefix cache    |     27,649 |      4,623 | -83%  |
| Output tokens                    |        329 |        320 |       |
| Thời gian (không tính nạp model) |     104.2s |      24.5s |       |
| Số lần search / sửa tham số      |          - |      2 / 0 |       |
| Đáp án đúng                      |         ✅ |         ✅ |       |

Cả 8 câu hỏi (`--all`, store `redis`):

| Chỉ số                             | Direct (A) | Search (B) | Chênh |
|------------------------------------|-----------:|-----------:|------:|
| Tỷ lệ đúng                         |        8/8 |        8/8 |       |
| Tổng lượt gọi model                |         17 |         35 |       |
| Tổng input tokens (ước tính)       |    466,048 |     94,965 | -80%  |
| Tổng input tokens (Ollama báo)     |    430,694 |     95,605 | -78%  |
| Tổng token mới nếu có prefix cache |    220,362 |     28,268 | -87%  |
| Tổng output tokens                 |      1,389 |      1,820 |       |
| Tổng thời gian                     |     287.7s |     135.6s |       |
| Tổng số lần search / sửa tham số   |          - |     12 / 0 |       |

Ba điều rút ra:

1. **Chế độ B rẻ hơn khoảng 70–80% input token** dù gọi model gấp đôi số lượt, vì mỗi lượt của A đều mang lại
   ~27K token định nghĩa tool, còn B chỉ mang 1.5 KB gateway cộng vài định nghĩa vừa tìm được.
2. **Lợi thế vẫn còn khi có prompt caching** (-83% đến -87% token mới): phần đắt nhất của A là lượt gọi đầu, và nó
   phải trả lại mỗi khi câu hỏi mới bắt đầu.
3. **Chi phí của B nằm ở số lượt gọi và chất lượng search**: câu cần ba domain (`q3`) tốn 7 lượt gọi, và B chỉ đúng
   được khi tool cần dùng nằm trong top-k (recall@5 = 1.00 trên bộ nhãn ở đây).

Mức giảm khoảng 70% input token khớp với con số tham chiếu trong đề bài: một bài test công khai với 90 tool
cho thấy nạp trực tiếp tốn khoảng 90.9K input token, cách search tốn khoảng 28.6K. Số tuyệt đối của bạn sẽ khác
(xem [mục bên dưới](#vì-sao-số-của-bạn-có-thể-khác-bài-gốc)).

---

## Cài đặt thủ công

Phần này chỉ cần nếu bạn không dùng `./start.sh` và trang Thiết lập.

Yêu cầu: macOS hoặc Linux, **Python 3.12**, [Ollama](https://ollama.com) cài **native** (không chạy trong Docker: Docker
trên macOS không dùng được GPU Metal), và Docker (chỉ cần nếu muốn dùng Redis làm vector store). RAM khoảng 16 GB trở lên.

```bash
git clone https://github.com/trungleaie/redis-context-gw-bench.git
cd redis-context-gw-bench

# 1. Môi trường Python (không đụng Python hệ thống)
python3.12 -m venv .venv
source .venv/bin/activate              # mỗi terminal mới đều phải chạy lại dòng này
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Chạy mồi tiktoken: tải file encoding một lần, sau đó không cần internet
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# 3. Model (Ollama phải đang chạy: open -a Ollama, hoặc `ollama serve` ở terminal riêng)
ollama pull qwen3.5:9b                 # model chat có tool calling, khoảng 7 GB
ollama pull bge-m3                     # model embedding đa ngôn ngữ, khoảng 1.2 GB
ollama show qwen3.5:9b                 # capabilities phải có "tools"

# 4. (Không bắt buộc) Redis 8 làm vector store
docker compose up -d --wait
docker compose exec redis redis-cli ping   # PONG
```

Không có Redis thì benchmark vẫn chạy bằng vector store trong RAM (numpy).

---

## Chạy benchmark (CLI)

Mọi lệnh dưới đây đều có nút tương ứng trên dashboard.

```bash
python run_benchmark.py --dry-run          # chỉ đếm token + recall@k, không gọi model chat, vài giây
python run_benchmark.py --verbose          # câu mặc định, cả 2 chế độ, in từng bước agent
python run_benchmark.py --store redis      # dùng Redis làm vector store
python run_benchmark.py --all              # cả 8 câu hỏi, in thêm bảng tổng kết
python run_benchmark.py --mode direct      # chỉ chế độ A  (hoặc --mode search)
python run_benchmark.py --question q4_name_only
python run_benchmark.py --ask "Khách CUS-012 còn nợ bao nhiêu?"   # câu tự nhập: "chưa chấm"
python run_benchmark.py --repeat 3         # lặp 3 lần, lấy trung vị thời gian, kiểm tra tính tất định
python run_benchmark.py --scale 300 --dry-run   # catalog 300 tool
```

Lượt gọi đầu của chế độ A phải đọc khoảng 27K token nên có thể mất 1–2 phút; các lượt sau nhanh hơn nhiều nhờ KV cache
của Ollama (ví dụ 94.5s rồi 9.7s). Vì vậy benchmark chạy **hết chế độ A rồi mới sang B**.

Mỗi lần chạy ghi `results/<timestamp>.json` (cấu hình, kết quả hiệu chỉnh và **toàn bộ trace**: mọi event của mọi lượt,
đủ để dựng lại từng bước mà không chạy lại model; 90 định nghĩa tool chỉ lưu một lần ở đầu file) và
`results/<timestamp>.md` (bảng dạng Markdown).

---

## Đọc bảng kết quả

| Dòng | Ý nghĩa |
|---|---|
| **Tool defs mỗi lượt gọi** | Số KB JSON định nghĩa tool gửi trong tham số `tools` của **mỗi** lượt gọi. A: cả catalog. B: chỉ 2 tool gateway. |
| **Số lượt gọi model** | Số lần gọi model chat cho câu hỏi đó. B thường nhiều hơn vì phải search rồi mới run. |
| **Input tokens (ước tính)** | **Chỉ số chính.** Tổng token của toàn bộ payload gửi đi qua mọi lượt (messages + tools), đếm bằng tiktoken. Gồm cả kết quả search và kết quả tool nằm trong lịch sử. Tất định, không phụ thuộc cache. |
| **Input tokens (Ollama báo)** | Tổng `prompt_eval_count` mà Ollama trả về, đếm bằng tokenizer thật của model. |
| **Token mới nếu có prefix cache** | Lượt đầu tính đủ, các lượt sau chỉ tính phần prompt dài ra. Ước lượng chi phí khi nhà cung cấp có prompt caching: lợi thế của B nhỏ lại nhưng vẫn còn. |
| **Output tokens** | Tổng `eval_count`. |
| **Thời gian** | Tổng thời gian các lượt gọi model, đã trừ thời gian nạp model vào RAM. |
| **Số lần search / sửa tham số** | Số lần model gọi `search_tools`, và số lần runner phải parse lại `arguments` đến dưới dạng chuỗi JSON. Đây là số liệu quan sát, không ép model phải search bao nhiêu lần. |
| **Đáp án đúng** | Chấm bằng luật regex (`must_all`, `must_not`) của từng câu, cộng kiểm tra dữ liệu backend với câu có thao tác ghi. Sai thì benchmark in nguyên câu trả lời và log từng bước. |

---

## Dashboard

Dashboard Streamlit chạy local để **quan sát và điều khiển** benchmark. Nó là lớp mỏng: gọi đúng `run_question(...)`
mà dòng lệnh dùng và đọc `results/*.json`, nên cùng cấu hình thì số liệu hai nơi trùng nhau.

```bash
./start.sh                             # hoặc: pip install -r requirements-dashboard.txt && streamlit run dashboard/app.py
```

Dashboard chỉ lắng nghe trên `127.0.0.1`. Trang Thiết lập chạy các lệnh hệ thống cố định (`open -a Ollama`,
`docker compose up/down`, `pytest`) và gọi API của Ollama để tải/giải phóng model; tên model được kiểm tra trước khi gửi.

| Trang | Trả lời câu hỏi | Cần Ollama? |
|---|---|---|
| **⚙ Thiết lập** | Máy đã đủ điều kiện chưa? Bấm để bật Ollama, tải model, bật/tắt Docker và Redis, chạy test, giải phóng RAM, xóa cache/kết quả. | Không (chính nó bật Ollama) |
| **Trace A/B** | Từng bước mỗi chế độ đã làm gì? Prompt mỗi lượt gồm những thành phần nào (system, định nghĩa tool, câu hỏi, assistant, kết quả search, kết quả tool)? Token cộng dồn ra sao, và còn bao nhiêu nếu có prefix cache? | Không |
| **Lịch sử** | Các lần chạy trước dùng cấu hình nào, tốn bao nhiêu token, đúng mấy câu? Hai lần chạy khác nhau ở tham số nào, chỉ số nào đổi bao nhiêu? | Không |
| **Phòng thí nghiệm search** | Một query (Anh hoặc Việt) tìm ra tool nào, điểm cosine bao nhiêu? Catalog trông thế nào khi chiếu xuống 2 chiều (PCA)? Recall@1/3/5/10 và query nào bị trượt? | Chỉ model embedding |
| **Chạy thử** | Thay cho mọi lệnh CLI: một câu, cả 8 câu (`--all`), câu tự nhập (`--ask`), lặp N lần (`--repeat`), chế độ A/B (`--mode`). Với model, `num_ctx`, `top_k`, store, `scale`, thinking tùy chọn: kiểm tra trước (Ollama, khả năng tools, Redis, token lượt đầu so với `num_ctx`), chạy A/B, xem từng bước ngay khi xảy ra, rồi xem bảng so sánh và bảng tổng kết giống dòng lệnh. | Có |
| **Quét tham số** | Catalog 90/150/300/600 tool thì token lượt đầu của A và B ra sao so với `num_ctx` (không gọi model)? `top_k` = 3/5/10 ảnh hưởng tổng token và tỷ lệ đúng của B thế nào (có gọi model, phải xác nhận trước)? | Phần top_k |

Thứ tự nên dùng: **Thiết lập** → **Chạy thử** → **Trace A/B** → **Phòng thí nghiệm search** → **Quét tham số** → **Lịch sử**.

---

## Cấu trúc project

```
redis-context-gw-bench/
├── config.py               # Dataclass Config + Config.from_env() (đọc biến LAB_*)
├── data/seed.py            # Sinh dữ liệu giả, random.Random(42), TODAY = 2026-01-15, ghim dữ liệu ACME
├── backend/
│   ├── db.py               # Dữ liệu in-memory + reset()
│   ├── tools.py            # 90 tool: định nghĩa (format Ollama) + handler thật + registry + execute()
│   └── noise_tools.py      # Tool gây nhiễu cho --scale (hr, inventory, marketing, analytics, logistics, legal, it_ops)
├── catalog/
│   ├── indexer.py          # Embed "{domain} | {name} | {description}", cache ở catalog/.cache/<hash>.npz
│   └── store.py            # VectorStore: MemoryStore (numpy) + RedisStore (redisvl), tự rơi về memory
├── agent/
│   ├── llm.py              # Wrapper ollama.chat: num_ctx, think, thống kê token, hiệu chỉnh
│   ├── loop.py             # Vòng lặp agent chung, phát event từng bước
│   ├── direct_agent.py     # Chế độ A
│   ├── search_agent.py     # Chế độ B: search_tools + run_tool (assert đúng 2 tool)
│   └── runner.py           # run_question(): điểm vào duy nhất cho CLI và dashboard; lưu/đọc kết quả
├── metrics/tokens.py       # Đếm byte, ước tính token, breakdown, gom số liệu
├── questions.py            # 8 câu hỏi + luật chấm + 25 nhãn retrieval (Anh + Việt)
├── run_benchmark.py        # CLI, bảng rich, file kết quả
├── dashboard/              # Streamlit: app.py, state.py, charts.py, setup_ops.py (thao tác môi trường), pages/
├── start.sh                # Một lệnh: venv + cài đặt + mở dashboard
├── docs/                   # Infographic động trong README (GIF, MP4, PNG), file nguồn HTML và script dựng lại
├── tests/                  # pytest
├── docker-compose.yml      # Redis 8, chỉ mở 127.0.0.1:6379
└── results/                # (bị git bỏ qua) JSON + Markdown mỗi lần chạy
```

### Dữ liệu và 90 tool

- 50 khách hàng, 200 ticket, 80 deal, 120 contact, 200 activity, 150 hóa đơn, 120 payment, 50 subscription, 30 refund,
  cùng các bảng phụ. Sinh bằng `random.Random(42)`, mọi phép tính ngày dựa trên `TODAY = 2026-01-15`.
- Dữ liệu ghim cho **ACME Corp (CUS-007)**: đúng 2 ticket open + urgent (`TCK-1042` SSO, `TCK-1077` webhook 500);
  `TCK-1042` giao cho `AGT-03` và vi phạm SLA; hóa đơn gần nhất `INV-2291` 4,800 USD quá hạn 12 ngày (tổng nợ 4,800 USD);
  deal mở duy nhất `DEAL-0312` ở stage `negotiation` 36,000 USD; subscription `SUB-0007` gói `enterprise` đang `active`.
- 90 tool, đúng 30 mỗi domain (support, crm, billing), cố ý có các cặp dễ nhầm (`list_open_tickets` vs
  `list_tickets_by_customer`, `get_invoice` vs `get_latest_invoice`...). Mỗi mô tả viết như tool production: khi nào dùng,
  khi nào không (chỉ sang tool dễ nhầm), ví dụ đầu vào, ý nghĩa dữ liệu trả về, quyền truy cập và hợp đồng lỗi.
  Trung bình khoảng 300 token mỗi tool.
- Handler đọc/ghi thật vào dữ liệu in-memory. Lỗi trả về `{"error", "hint"}`, không ném exception ra vòng lặp agent.

---

## Cấu hình

Mọi tham số đọc từ biến môi trường (xem [.env.example](.env.example)); cờ CLI ghi đè biến môi trường.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `LAB_MODEL` | `qwen3.5:9b` | Model chat (phải có khả năng `tools`) |
| `LAB_EMBED_MODEL` | `bge-m3` | Model embedding |
| `LAB_NUM_CTX` | `49152` | Context window truyền cho Ollama. **Luôn được truyền**, vì context mặc định của Ollama nhỏ hơn nhiều và tùy phiên bản có thể cắt prompt mà không báo |
| `LAB_TOP_K` | `5` | Số tool trả về mỗi lần search (1–10) |
| `LAB_MAX_STEPS` | `12` | Số lượt gọi model tối đa cho một câu; chạm ngưỡng thì tính là sai |
| `LAB_THINK` | `0` | `1` = bật thinking nếu model hỗ trợ (nội dung thinking không bao giờ vào lịch sử hội thoại) |
| `LAB_STORE` | `memory` | `memory` hoặc `redis` |
| `LAB_REDIS_URL` | `redis://localhost:6379` | Địa chỉ Redis |

Các option cố định cho cả hai chế độ: `temperature=0`, `seed=42`.

Chọn model Qwen:

| Model | Tải về | Context | Nhận xét |
|---|---|---|---|
| **`qwen3.5:9b`** (mặc định) | khoảng 7 GB | 256K | Vừa máy 16–32 GB RAM, đủ context cho chế độ nạp 90 tool. |
| `qwen3.8:27b` | khoảng 18 GB | 256K | Chất lượng cao hơn nhưng chậm hơn nhiều; nên có 32 GB RAM. |
| `qwen3:8b` | khoảng 5 GB | 40K | Dự phòng; context sát giới hạn của chế độ A. |
| `qwen2.5:7b` | khoảng 5 GB | 32K | **Không dùng**: 32K không chứa nổi 90 tool cộng lịch sử hội thoại. |

---

## Kiểm thử

```bash
pytest -q
```

- **Không cần Ollama:** đúng 90 tool, đúng tên và 30 tool mỗi domain, kích thước catalog nằm trong 26K–36K token;
  bất biến dữ liệu ACME; `db.reset()` khôi phục sau khi ghi; `run_tool` báo lỗi khi sai tên/tham số và tự parse
  `arguments` dạng chuỗi; luật chấm; chạy trọn hai chế độ với client giả rồi dựng lại số lượt gọi, tổng token và
  `breakdown` từng lượt chỉ từ file kết quả; nạp từng trang dashboard bằng `streamlit.testing.v1.AppTest` (cả khi giả
  lập Ollama tắt và khi file có `schema_version` lạ).
- **Cần Ollama** (`@pytest.mark.ollama`, tự skip): query "unpaid invoice" và "hóa đơn chưa thanh toán" đều ra tool billing.
- **Cần thêm Redis** (`@pytest.mark.redis`, tự skip): `MemoryStore` và `RedisStore` cho cùng thứ tự kết quả.

---

## Vì sao số của bạn có thể khác bài gốc

- **Khác model.** Model khác chọn đường khác: số lần search, số lượt gọi, độ dài câu trả lời đều thay đổi. Benchmark ghi
  lại đường đi thật, không ép model.
- **Khác cách đếm token.** Chỉ số chính dùng tiktoken `cl100k_base` (tokenizer của OpenAI), không phải tokenizer của Qwen.
  Kết quả đo được: tỷ lệ *Ollama báo / tiktoken ước tính* là **0.966** ở prompt hiệu chỉnh (JSON tool ngắn) và khoảng
  **0.92** ở lượt đầu của chế độ A (25,186 / 27,267). Nói cách khác, với dữ liệu ở đây, tiktoken ước tính **cao hơn**
  tokenizer thật khoảng 3–8%.
- **KV cache của Ollama.** Bước hiệu chỉnh gửi cùng một prompt hai lần liên tiếp: Ollama báo **1628 rồi 1628** token, tức là
  `prompt_eval_count` **có tính cả phần đã nằm trong cache** (`reported_includes_cached = True`) với phiên bản đã thử.
  Vì vậy cột "Ollama báo" so được với cột ước tính, và benchmark dùng nó để cảnh báo khi số báo thấp hơn 70% số ước tính
  (dấu hiệu prompt bị cắt). KV cache vẫn làm **thời gian** giảm mạnh (lượt 2 của chế độ A chỉ mất khoảng 10% thời gian
  lượt 1) nhưng không làm giảm số token được báo. Phiên bản Ollama khác có thể cư xử khác: hãy đọc dòng `[calibrate]`.
- **Kích thước catalog.** 90 tool ở đây khoảng 27K token; catalog của bài gốc có thể lớn hơn. Chế độ A tăng tuyến tính
  theo catalog, chế độ B gần như không đổi.
- **`top_k`.** Mỗi lần search đưa `top_k` định nghĩa đầy đủ vào lịch sử; `top_k` càng lớn thì B càng tốn, nhưng recall
  cao hơn.

---

## Thử nghiệm thêm

```bash
LAB_TOP_K=3 python run_benchmark.py                 # rồi thử 5, 10: token và recall thay đổi ra sao?
python run_benchmark.py --scale 300 --dry-run       # catalog 300 tool: chế độ A phình ra bao nhiêu?
LAB_NUM_CTX=8192 python run_benchmark.py --verbose  # chế độ A vượt num_ctx (có cảnh báo), B vẫn thoải mái
LAB_MODEL=qwen3.8:27b python run_benchmark.py       # model lớn hơn có gọi tool chính xác hơn không? (cần pull trước)
```

- `LAB_NUM_CTX=8192`, kết quả đo với Ollama 0.40: benchmark cảnh báo `PROMPT CÓ THỂ VƯỢT num_ctx` ở mọi lượt của A,
  nhưng Ollama **không cắt prompt** (vẫn báo 25,466 token đã đọc) và A vẫn trả lời đúng. Cách Ollama xử lý prompt dài
  hơn `num_ctx` phụ thuộc phiên bản; nếu phiên bản của bạn cắt prompt, số "Ollama báo" sẽ thấp hơn 70% số ước tính và
  benchmark in cảnh báo `Prompt có thể đã bị cắt`. Chế độ B chỉ cần khoảng 2–5K token nên không bị ảnh hưởng.
- `--scale` đo được: lượt đầu của chế độ A là khoảng 27K token với 90 tool, khoảng 100K với 300 tool, khoảng 205K với
  600 tool; chế độ B giữ nguyên khoảng 0.6K. Muốn chạy thật (không chỉ `--dry-run`) thì phải tăng `LAB_NUM_CTX`
  (khoảng 131072 cho 300 tool, 262144 cho 600 tool) và cần nhiều RAM hơn hẳn.
- Ý tưởng bước tiếp theo: cache kết quả `search_tools` bằng **semantic cache** (query gần giống nhau thì trả luôn bộ tool
  cũ, khỏi embed và tìm lại); hoặc lọc theo `domain` (tag) trước khi tìm vector.

---

## Xử lý lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `Không kết nối được Ollama` / `Connection refused` | Mở Ollama: `open -a Ollama` (macOS) hoặc `ollama serve` ở terminal riêng. |
| `Model ... không có khả năng 'tools'` | Chọn model có tool calling (`ollama show <model>` phải thấy `tools`), ví dụ `qwen3.5:9b`. |
| Không tìm thấy model | `ollama pull qwen3.5:9b` và `ollama pull bge-m3`; kiểm tra bằng `ollama list`. |
| Máy chậm hẳn, swap, Ollama bị kill | `num_ctx` lớn tốn nhiều RAM cho KV cache. Giảm `LAB_NUM_CTX`, đóng ứng dụng khác, hoặc dùng model nhỏ hơn. Giải phóng RAM: `ollama stop qwen3.5:9b`. |
| `⚠ Không kết nối được Redis ... -> dùng store 'memory'` | Không phải lỗi: benchmark tự chạy bằng RAM. Muốn dùng Redis: `docker compose up -d --wait`. |
| Cổng 6379 bị chiếm | Sửa cổng bên trái trong `docker-compose.yml` (ví dụ `127.0.0.1:6380:6379`) rồi `export LAB_REDIS_URL=redis://localhost:6380`. |
| `ModuleNotFoundError` (ollama, tiktoken, ...) | Quên kích hoạt venv: `source .venv/bin/activate`, hoặc chạy bằng `./start.sh`. |
| `./start.sh: Permission denied` | `chmod +x start.sh` (hoặc `bash start.sh`). |
| Đang tải model thì chuyển trang, việc tải dừng | Quay lại **Thiết lập** và bấm tải lại: Ollama tải tiếp phần còn thiếu. |
| tiktoken báo lỗi tải file khi offline | Chạy bước mồi `python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"` một lần khi có mạng. |
| `⚠ PROMPT CÓ THỂ VƯỢT num_ctx` | Ước tính × 1.25 vượt `num_ctx`: tăng `LAB_NUM_CTX` hoặc giảm `--scale`. Tùy phiên bản, Ollama có thể cắt prompt; xem thêm cảnh báo `Prompt có thể đã bị cắt`. |

Dọn dẹp (hoặc bấm **Thiết lập → Dọn dẹp khi xong việc**):

```bash
docker compose down        # tắt và xóa container Redis
ollama stop qwen3.5:9b     # giải phóng RAM
deactivate                 # thoát venv
```

---

## Hạn chế của bài benchmark

- Token "ước tính" dùng tiktoken, không phải tokenizer thật; dùng cho **so sánh tương đối** giữa hai chế độ.
- Một model, một máy, `temperature=0`: mỗi câu là một mẫu. Muốn kết luận chắc hơn cần nhiều model và nhiều câu hơn.
- Luật chấm là regex heuristic. Có thể chấm sai trong trường hợp biên; khi ❌ hãy đọc trace để tự đánh giá.
- Dữ liệu và tool là giả lập; mô tả tool được viết kỹ nhưng vẫn gọn hơn nhiều tool production thật.
- "Token mới nếu có prefix cache" là mô hình đơn giản (prefix tăng dần), không mô phỏng chính xác chính sách cache của
  từng nhà cung cấp.
- Thời gian phụ thuộc phần cứng và KV cache; chỉ nên so sánh trong cùng một lần chạy.

---

## License

[MIT](LICENSE)
