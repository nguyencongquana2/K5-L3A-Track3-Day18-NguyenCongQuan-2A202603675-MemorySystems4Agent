# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Công Quân
- **MSSV:** `2A202603675`
- **Link repo:** `https://github.com/nguyencongquana2/K5-L3A-Track3-Day18-NguyenCongQuan-2A202603675-MemorySystems4Agent.git`
- **Commit nền (base commit trước khi thêm bài làm):** `fab9df1fdb1654067011e421e7fe56078792d5dc` *(cần cập nhật commit mới nhất sau khi commit & push bài nộp)*
- **Môi trường:** Windows, Python `3.14.3`
- **Lệnh cài đặt và chạy kiểm chứng:**
  ```powershell
  python -m pip install -r lab/config/requirements.txt
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py lab/tests/autograder -q
  python lab/tools/test_lab.py lab/tests/student -q
  python lab/src/benchmark.py
  python lab/tools/test_lab.py -q
  ```

---

## Thiết kế CP1–CP3

1. **Token estimator dùng chung (`estimate_tokens` trong `lab/src/memory_store.py`):**
   - Chuẩn hóa khoảng trắng đầu/cuối; chuỗi rỗng hoặc chỉ có khoảng trắng trả `0`.
   - Chuỗi có nội dung trả `max(1, math.ceil(len(cleaned) / 4))`. Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung hàm này để phép đo token nhất quán.

2. **Ba lớp memory và định dạng hồ sơ (`UserProfileStore`, `CompactMemoryManager`, `AdvancedAgent`):**
   - **Within-session memory:** Lưu lịch sử hội thoại theo `thread_id`. Ở `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi thread giữ một `SessionState` trên RAM, không chia sẻ qua thread mới và không tạo `User.md`. Ở `AdvancedAgent` (`lab/src/agent_advanced.py`), `_resolve_thread_key` còn tách biệt namespace nếu hai `user_id` khác nhau vô tình dùng chung `thread_id`.
   - **Persistent memory (`UserProfileStore` trong `lab/src/memory_store.py`):** Lưu mỗi user vào `<state_dir>/profiles/<user>/User.md` với định dạng Markdown `- **Label** (\`key\`): value` và chuẩn hóa xuống dòng LF (`newline="\n"`).
     - `path_for` kiểm tra `user_id`, từ chối ký tự thoát thư mục (`/`, `\`, `:`, `..`, `\x00`) bằng `ValueError`, đồng thời kiểm tra `.resolve().is_relative_to(root_dir.resolve())`. User ID có ký tự đặc biệt/Unicode được slugify kèm 8 ký tự hash SHA-256 để tránh đụng độ giữa hai user hợp lệ khác nhau.
     - `edit_text` thay thế đúng một lần xuất hiện (`str.replace(..., 1)`), trả `bool`. Khi có correction ở `AdvancedAgent._persist_updates`, dòng cũ trong `User.md` được thay bằng giá trị mới, không giữ giá trị lỗi thời.
   - **Compact memory (`CompactMemoryManager` & `summarize_messages`):**
     - Khi `len(messages) > keep_messages` và tổng token (`summary` + `messages`) vượt `threshold_tokens`, phần tin nhắn cũ (`older`) được nén vào `summary`, giữ nguyên `keep_messages` tin nhắn gần nhất và tăng `compactions` lên 1.
     - `_merge_summaries` tách riêng các fact đã trích xuất (`Facts: ...`) và danh sách lịch sử rút gọn (`History: ...`, giới hạn `max_items=6`, mỗi snippet tối đa 120 ký tự), giúp giữ lại các fact ổn định ban đầu qua nhiều lần nén liên tiếp.

3. **Xử lý correction và nhiễu (`extract_profile_updates`):**
   - Dùng `split_sentences`, `normalize_text` (Unicode NFC) và `find_known_locations` từ `vi_text.py`.
   - Bỏ qua câu hỏi (`_is_question`: dấu `?`, cụm từ hỏi như `phải không`, `là gì`, `ở đâu`, `có ... không`) và câu yêu cầu nhắc lại (`nhắc lại`, `cho biết`, `hỏi lại`, `thử nhớ`).
   - Tách câu theo mệnh đề (`,`, `;`, `chứ`, `nhưng`, `thay vì`, `dù trước đó`), loại bỏ mệnh đề phủ định (`không còn`, `không phải`, `trước đây`) và nhiễu (`chỉ là câu đùa`, `đi họp`, `công tác`, `du lịch`, `không sống ở đó`), chỉ giữ fact khẳng định hiện tại.

---

## Hai bảng benchmark CP4

Kết quả trích trực tiếp từ [lab/results/benchmark.txt](file:///c:/Users/ADMIN/Documents/Cong_Quan/06_AITC/04_Track3/01_Lab/Day18/K5-L3A-Track3-Day18-NguyenCongQuan-2A202603675-MemorySystems4Agent/lab/results/benchmark.txt) (chạy lặp lại 2 lần với state tạm sạch cho kết quả giống hệt nhau):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2933 | 13263 | 0.00 | 0.64 | 0 | 0 |
| Advanced | 3183 | 23562 | 0.64 | 3.50 | 530 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2679 | 22329 | 0.00 | 0.83 | 0 | 0 |
| Advanced | 2720 | 9143 | 1.00 | 5.00 | 394 | 13 |

### Công thức và phạm vi phép đo (`lab/src/benchmark.py`)

- **Cross-session recall (`recall_points`):** Chuẩn hóa Unicode NFC và `casefold()` trước khi so khớp `expected_contains`. Đủ tất cả chuỗi kỳ vọng = `1.0`, có ít nhất 1 chuỗi = `0.5`, không có chuỗi nào hoặc `expected` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang `0–5`):**
  $$\text{quality} = \min\Big(5.0,\; 4.0 \times \text{recall\_points} + 0.5 \times \mathbb{I}[\text{không phải câu "chưa có thông tin / không biết"}] + 0.5 \times \mathbb{I}[10 \le \text{len(answer)} \le 300]\Big)$$
  *(Đây là heuristic nhẹ cho chế độ offline để kiểm tra độ đầy đủ từ khóa và hình thức câu trả lời, không phải đánh giá ngữ nghĩa của LLM thật.)*
- **Phạm vi cộng token/compact & state sạch:** Mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng (`dataclasses.replace(config, state_dir=...)`). Ngay sau các `turns` của từng conversation, mỗi câu trong `recall_questions` được hỏi trên một `thread_id` mới tách biệt hoàn toàn. `Agent tokens only` cộng ước lượng `user + assistant` của mọi lượt (training + recall). `Prompt tokens processed` cộng ngữ cảnh thực tế mỗi lượt (Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + `summary` + `recent messages`).

---

## Phân tích và test CP5

1. **Recall qua instance mới và chi phí ở hội thoại ngắn vs dài:**
   - Ở cả hai suite, `BaselineAgent` đạt `0.00` cross-session recall vì câu hỏi recall chạy trên thread mới và Baseline không lưu `User.md`. `AdvancedAgent` đọc lại `User.md` từ đĩa nên nhớ được khi khởi tạo instance mới.
   - Ở **Standard Benchmark** (các hội thoại ngắn 10 lượt, chưa vượt ngưỡng compact `Compactions = 0`), `AdvancedAgent` có `Prompt tokens processed` cao hơn Baseline (`23,562` vs `13,263`) do mỗi lượt đều mang thêm `User.md` vào prompt.
   - Ở **Long-Context Stress Benchmark** (16 lượt dài), Baseline phải mang toàn bộ lịch sử tăng tuyến tính (`22,329` prompt tokens), trong khi `AdvancedAgent` kích hoạt nén **13 lần** và giảm lượng ngữ cảnh phải xử lý xuống còn **`9,143` prompt tokens** (giảm ~59%) mà vẫn đạt recall **`1.00`** và quality **`5.00`**.

2. **Memory growth, xử lý correction/nhiễu và giới hạn mô phỏng offline:**
   - `Memory growth` tăng `530` bytes (Standard) và `394` bytes (Stress) cho thấy `User.md` chỉ lưu fact cô đọng thay vì phình to theo log hội thoại.
   - **Giới hạn của heuristic offline:**
     - `extract_profile_updates` dựa trên regex tiếng Việt nên có thể bỏ sót các cách diễn đạt tự nhiên mới hoặc ghi đè giá trị trước đó nếu người dùng bổ sung ý phụ (đây là nguyên nhân khiến Standard recall đạt `0.64` thay vì `1.00`, ví dụ một số câu nói về `style` hoặc `mối quan tâm` theo cách diễn đạt khác).
     - `recall_points` chỉ so khớp chuỗi con (`expected_contains`), chưa đánh giá được câu trả lời có mâu thuẫn ngữ nghĩa hay không nếu không kiểm tra thêm danh sách từ cấm ở test.

3. **Bốn test cá nhân (`lab/tests/student/test_agents.py`) và lỗi đã phát hiện:**
   - Log chạy thật được lưu tại [pytest-core.txt](file:///c:/Users/ADMIN/Documents/Cong_Quan/06_AITC/04_Track3/01_Lab/Day18/K5-L3A-Track3-Day18-NguyenCongQuan-2A202603675-MemorySystems4Agent/lab/results/pytest-core.txt) (`27 passed`), [pytest-student.txt](file:///c:/Users/ADMIN/Documents/Cong_Quan/06_AITC/04_Track3/01_Lab/Day18/K5-L3A-Track3-Day18-NguyenCongQuan-2A202603675-MemorySystems4Agent/lab/results/pytest-student.txt) (`4 passed`), và toàn bộ suite `test_lab.py -q` đạt `51 passed`.
   - **Lỗi thực tế đã tìm được và sửa:**
     1. *Line ending CRLF trên Windows:* Khi chạy `test_user_markdown_read_write_edit`, `file_size` trả `44` bytes thay vì `42` bytes như `len(text.encode("utf-8"))` do Python mặc định ghi `\r\n` trên Windows. Đã sửa `UserProfileStore.write_text` dùng `newline="\n"` và `read_text` chuẩn hóa `\r\n` → `\n`; chạy lại toàn bộ test đều pass.
     2. *Regex tên riêng dùng `re.IGNORECASE`:* Cờ `re.IGNORECASE` khiến `[A-ZÀ-ỸĐ]` khớp cả chữ thường (ví dụ `"tên và mối quan tâm"` bị trích thành tên). Đã sửa sang `(?i:...)` chỉ cho phần tiền tố, giữ phân biệt hoa/thường cho tên riêng và bổ sung lọc câu yêu cầu nhắc lại (`nhắc lại`, `cho biết`), giúp Stress recall tăng từ `0.50` lên `1.00`.

---

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (toàn bộ tập trung vào phần bắt buộc offline `100/100`).
- **Tự đánh giá phần bắt buộc (C1–C10):** Đã hoàn thiện đầy đủ code CP1–CP4, 4 test cá nhân CP5, log chạy thật, `check_frozen.py` hợp lệ (`39/39`) và báo cáo cá nhân.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Antigravity (trợ lý AI trong IDE) hỗ trợ rà soát cấu trúc repo, gợi ý hoàn thiện các module `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, viết test `test_agents.py` và chẩn đoán lỗi Windows CRLF / regex trích xuất fact. Toàn bộ code, test và benchmark đều được chạy kiểm chứng trực tiếp trên máy cá nhân.
- **Nguồn tham khảo:** Tài liệu nội bộ trong `docs/` (`CHECKPOINTS.md`, `contracts.md`, `RUBRIC.md`, `RULES.md`, `SUBMISSION.md`) và helper `lab/src/vi_text.py`.
- **Khó khăn gặp phải:** Trên môi trường Windows hiện tại, thư mục temp mặc định (`AppData\Local\Temp\pytest-of-ADMIN`) gặp `PermissionError` khi chạy pytest, cần trỏ `TEMP`/`TMP` sang thư mục tạm có quyền ghi khi chạy kiểm thử.
