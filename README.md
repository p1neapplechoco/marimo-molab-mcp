# MCP cho marimo trên Molab

<!-- mcp-name: io.github.p1neapplechoco/marimo-molab-mcp -->

Agent có thể chuyển dataset và checkpoint trực tiếp giữa máy chạy MCP và Molab, chạy Python trong kernel của notebook và theo dõi quá trình training. Các thao tác tài khoản như đăng nhập, chọn GPU và lấy token từ **Pair an agent** dùng cửa sổ Chromium riêng. Sau khi ghép nối, MCP truyền dữ liệu qua API của runtime. [Molab](https://docs.marimo.io/guides/molab/) · [marimo Pair](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/)

## Cài đặt hoặc cập nhật lên 0.2.0

[PyPI](https://pypi.org/project/marimo-molab-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.p1neapplechoco%2Fmarimo-molab-mcp/versions/latest)

### Codex với gói PyPI

Khi PyPI có bản 0.2.0, chạy các lệnh sau trên máy của owner. Thay `/duong-dan/du-lieu` bằng đường dẫn tuyệt đối đến thư mục dataset và kết quả bạn muốn chia sẻ với agent.

```bash
uvx --from 'marimo-molab-mcp==0.2.0' playwright install chromium
codex mcp add molab -- uvx marimo-molab-mcp@0.2.0 owner --workspace /duong-dan/du-lieu
uvx marimo-molab-mcp@0.2.0 --version
```

Nếu client đã có mục `molab`, giữ nguyên các đường dẫn `--state-dir`, `--workspace`, `--connection` đang dùng và thay phiên bản cũ trong cấu hình. Khởi động lại server MCP để nhận danh sách tool mới. Kiểm tra `serverInfo.version` là `0.2.0` và tìm `upload_file` trong danh sách tool. Dùng `reconnect_kernel` để tiếp tục notebook đang chạy.

### Chạy từ mã nguồn hoặc wheel

Chạy bản **0.2.0** từ mã nguồn trong thư mục dự án. Chế độ `owner` dùng phiên đăng nhập Molab của bạn.

```bash
uv sync --frozen
uv run --frozen playwright install chromium
```

Mở Codex trong thư mục dự án đã được đánh dấu tin cậy. Cấu hình [.codex/config.toml](.codex/config.toml) khai báo server `molab` chạy mã nguồn trong thư mục này. Không cần đăng ký thêm server toàn cục.

Để dùng MCP từ dự án khác, chạy lệnh sau trong thư mục chứa README này. Thay `/duong-dan/du-lieu` bằng thư mục trên máy chạy MCP mà bạn cho phép agent đọc và ghi.

```bash
codex mcp add molab -- uv run --frozen --directory "$PWD" marimo-mcp owner \
  --workspace /duong-dan/du-lieu
```

Nếu nhận được tệp wheel từ người chia sẻ, có thể cài trực tiếp từ thư mục chứa tệp đó.

```bash
wheel="$PWD/marimo_molab_mcp-0.2.0-py3-none-any.whl"
uvx --from "$wheel" playwright install chromium
codex mcp add molab -- uvx --from "$wheel" marimo-mcp owner --workspace /duong-dan/du-lieu
```

Yêu cầu agent **“Mở Molab để tôi đăng nhập.”** Tool `molab_open` trả về `tab_id`. Đăng nhập trực tiếp trong cửa sổ Chromium rồi yêu cầu **“Tạo notebook GPU trên tab đó, ghép nối agent và cho tôi biết kernel nhìn thấy GPU nào.”** Agent gọi `molab_init_notebook` với `tab_id` đã mở. Các lần sau có thể gọi trực tiếp tool này để tạo notebook mới từ phiên đăng nhập đã lưu.

## Chuyển dữ liệu và chạy experiment

Chế độ `owner` dùng `list_notebooks` để tìm notebook, `molab_init_notebook` để mở theo ID, hoặc `create_notebook` với `{"title": "Experiment 01"}` để tạo mới. Nếu notebook đã chạy đúng GPU, dùng `{"notebook":"nb_ABC123","gpu":false,"pair":true}` để giữ cấu hình. Khi đã có kết nối, ưu tiên `list_connections` rồi `reconnect_kernel`.

Thay `ID` bằng `connection_id` mà MCP trả về. Ở chế độ `agent`, bỏ trường này trong mọi ví dụ. Mỗi hàng là một lần gọi tool.

| Tool | Đối số |
| --- | --- |
| `upload_file` | `{"connection_id":"ID","local_path":"data/train.csv","remote_path":"data/train.csv"}` |
| `execute_code` | `{"connection_id":"ID","code":"from pathlib import Path\nprint(Path('data/train.csv').stat().st_size)"}` |
| `upload_file` | `{"connection_id":"ID","local_path":"train.py","remote_path":"train.py"}` |
| `run_async` | `{"connection_id":"ID","job_id":"exp01-run01","code":"import runpy\nrunpy.run_path('train.py', run_name='__main__')"}` |
| `get_job_status` | `{"connection_id":"ID","job_id":"exp01-run01","tail_bytes":4096}` |
| `list_files` | `{"connection_id":"ID","path":"results"}` |
| `download_file` | `{"connection_id":"ID","remote_path":"results/model.pt","local_path":"exp01/model.pt"}` |

### Tệp lớn

- `local_path` nằm trong `--workspace` trên máy chạy MCP. Mặc định là thư mục làm việc của server. `remote_path` là đường dẫn tuyệt đối trên pod hoặc tương đối với thư mục làm việc của kernel. MCP tự tạo thư mục đích.
- Cả hai chiều dùng `chunk_size` theo byte, mặc định 8 MiB, tối đa 64 MiB. Mỗi lượt upload kiểm tra SHA-256 của từng phần. Cả hai chiều xác minh SHA-256 toàn tệp trước khi đưa vào đường dẫn đích. Có thể truyền thêm `sha256` mong đợi. Kết quả gồm đường dẫn, `size`, `sha256` và `resumed_from`.
- Nếu mất mạng, gọi lại với cùng đối số để tiếp tục từ tệp tạm. Khi máy chủ bỏ qua HTTP Range, download bắt đầu lại từ đầu. Chỉ đặt `overwrite: true` khi muốn thay nội dung đã có. Chọn thời hạn gọi tool đủ cho dung lượng và băng thông.
- Dùng `read_file` để đọc log UTF-8, ví dụ `{"connection_id":"ID","path":"train.log","offset":-4096,"limit":4096}`. Dùng `next_offset` để đọc trang tiếp theo. Tệp nhị phân đi qua `download_file`.

### Chạy mã, theo dõi và khôi phục

- `execute_code` dùng scratchpad của kernel hiện tại. Kết quả có `success`, `stdout`, `stderr`, `truncated` và `output`. Mỗi luồng console trả tối đa 65.536 ký tự. Kết quả hiển thị lớn và nội dung đa phương tiện được lưu trong `local_dir` của workspace và trả qua `output.local_path`.
- `run_async` dùng tiến trình Python riêng trên pod, kế thừa môi trường và thư mục làm việc. Hãy import thư viện và đọc dữ liệu trong script vì tiến trình này có bộ nhớ riêng. Dùng `job_id` duy nhất cho mỗi lần chạy. Nếu timeout, gọi `get_job_status` trước. Gọi lại với cùng ID và cùng mã trên cùng kernel sẽ trả job cũ. Mã khác cùng ID trả `conflict`.
- `get_job_status` trả trạng thái, đuôi log, đường dẫn `stdout_path` và `stderr_path`, cùng mã thoát khi hoàn tất. `interrupt_execution` với `job_id` gửi SIGINT cho nhóm tiến trình của job. Kiểm tra trạng thái sau khi gửi. Để ngắt lệnh foreground của cả kernel, chỉ truyền `session_id` từ `notebook_sessions` và `connection_id` nếu là owner.
- Sau khi MCP khởi động lại, dùng `list_connections` để chọn đúng notebook rồi gọi `reconnect_kernel` với ID đó. Lần đầu trên mỗi máy, MCP lưu định danh session, notebook và tiến trình Python. Lần sau MCP kiểm tra lại và yêu cầu Pair mới nếu kernel đã đổi. Mỗi kết nối có khóa riêng, nên có thể dùng các `connection_id` khác nhau song song. Dùng tên tệp kết quả riêng cho từng experiment.
- Job đã khởi chạy có thể tiếp tục khi MCP mất kết nối, miễn là pod và kernel vẫn hoạt động. Đổi compute hoặc shutdown có thể làm mất job và dữ liệu tạm. Tải checkpoint về trước khi dừng.

### Cell, GPU và Hugging Face

| Tool | Cách dùng |
| --- | --- |
| `create_cell`, `update_cell`, `run_cell` | Tạo với `code`, tùy chọn `run: true`. Dùng `cell_id` để sửa hoặc chạy lại. Đặt `expected_code` khi sửa nếu cần tránh ghi đè thay đổi mới. |
| `get_cell_output` | Truyền `cell_id`, tùy chọn `local_dir`. Nhận `artifacts[].local_path`, kích thước và checksum cho kết quả cuối cùng, gồm ảnh, video, bảng, HTML, biểu đồ JSON và log. Bảng tương tác chứa các dòng đã hiển thị. Tool giữ nguyên trạng thái chạy của cell. |
| `configure_compute` | Owner truyền riêng `tab_id` để đọc cấu hình hiện tại. Muốn thay đổi, thêm `cpu` theo số lõi, `ram_gb` theo GiB và/hoặc `gpu` (`true` chọn RTX PRO 6000 khi có, `false` chọn CPU). Thay đổi có thể restart runtime và cần Pair lại. |
| `get_gpu_stats` | Xem VRAM theo MiB và phần trăm sử dụng GPU. Số lần OOM từ PyTorch chỉ phản ánh tiến trình kernel đã khởi tạo CUDA. Với job riêng, xem thêm `stderr`. |
| `shutdown_runtime` | Owner truyền `notebook` (ID hoặc URL) hoặc `tab_id` để dừng đúng runtime. |
| `huggingface_sync` | Chạy job đồng bộ trực tiếp giữa pod và repo model hoặc dataset đã có. Cài `huggingface_hub` và thiết lập quyền truy cập trên pod, chẳng hạn qua `HF_TOKEN` trong secrets. Giữ token ngoài đối số MCP. |

Ví dụ tải checkpoint lên Hugging Face khi bạn muốn ghi vào repo. Dùng `get_job_status` để theo dõi. Khi dùng `direction: "download"`, `remote_path` là thư mục gốc trên pod và đường dẫn trong repo được giữ nguyên. Dùng `kind: "folder"` cho cả thư mục.

```json
{"connection_id":"ID","direction":"upload","repo_id":"account/project","repo_type":"model","remote_path":"results/model.pt","path_in_repo":"exp01/model.pt","job_id":"exp01-push"}
```

## Tạo notebook và giao cho agent

| Tham số của `molab_init_notebook` | Hành vi |
| --- | --- |
| `notebook` | URL Molab hoặc ID `nb_…` của notebook đã có. MCP tìm lại editor đang mở hoặc mở notebook theo ID rồi chờ editor sẵn sàng. |
| `tab_id` | Truyền tab notebook để tiếp tục trên đó. Nếu chỉ truyền tab dashboard hoặc bỏ cả hai tham số, MCP tạo notebook mới. |
| `gpu` | Mặc định `true`. Chọn GPU do Molab cung cấp và áp dụng cấu hình. Việc đổi GPU có thể khởi động lại kernel và làm mất biến trong bộ nhớ. Đặt `false` để bỏ qua bước chọn GPU. |
| `pair` | Mặc định `true`. Lấy thông tin kết nối từ hộp thoại Pair của editor và ghi ra tệp cục bộ. |

Khi bật cả hai tùy chọn, MCP dùng token vừa lấy để chạy `nvidia-smi` trong kernel. Kết quả `status: completed` kèm `kernel_gpu.devices` cho biết tên GPU và dung lượng bộ nhớ do driver trả về. Trong chế độ owner, truyền `connection_id` vào các tool `notebook_*` để làm việc ngay với notebook.

Để cấp quyền cho một agent khác, chuyển riêng tệp tại đường dẫn `connection_file` cho máy chạy agent bằng kênh riêng. Trên Linux/macOS, tệp phải thuộc về người chạy server và có quyền `0600`. Máy chạy agent chỉ cần tệp Pair và thư mục dữ liệu riêng. Với bản PyPI, đăng ký như sau.

```bash
codex mcp add molab-notebook -- uvx marimo-molab-mcp@0.2.0 agent \
  --connection /duong-dan/connection.json --workspace /duong-dan/du-lieu
```

Khi dùng mã nguồn, chạy trong thư mục chứa dự án.

```bash
codex mcp add molab-notebook -- uv run --frozen --directory "$PWD" marimo-mcp agent \
  --connection /duong-dan/connection.json --workspace /duong-dan/du-lieu
```

Agent này gọi `notebook_sessions`, `notebook_cells` hoặc `notebook_execute` trực tiếp. Kết nối được chọn khi khởi động. Token là thông tin xác thực cho runtime do Molab cung cấp, có quyền thực thi Python và truy cập dữ liệu mà kernel đọc được. Tệp nằm trong thư mục `connections/` của owner, cùng cấp với thư mục Chromium `browser/`. Việc xóa bản sao cục bộ chỉ xóa bản sao đó. Hãy giữ tab editor mở trong lúc làm việc.

Nếu đang có sẵn editor trên trình duyệt của mình, mở **Actions → Pair an agent → Other Agents → Copy prompt**. Dán prompt vào lệnh bên dưới, sau đó nhấn Ctrl-D trên Linux/macOS. Lệnh in ra đường dẫn tệp kết nối.

```bash
uv run --frozen marimo-mcp import-pair
```

Với giao diện tách **Copy command** và **Copy token**, chạy `marimo-mcp import-pair --ask-token` qua `uv run`, dán command và kết thúc bằng Ctrl-D, sau đó dán token vào lời nhắc ẩn. MCP chỉ phân tích nội dung đã sao chép.

## Mở lại và dừng notebook đã có

Gọi `molab_list_notebooks` với `{}` để xem danh sách notebook đã lưu trong tài khoản, kể cả notebook chưa đặt tên hoặc đang dừng. Kết quả có `id`, `title` và `notebook_url`. Nếu `complete` là `false` vì dashboard giới hạn số kết quả, có thể thu hẹp theo tên hoặc ID bằng `{"query": "tên cần tìm"}`.

Chọn một ID từ danh sách rồi gọi `molab_init_notebook` với đối số dưới đây và thay ID bằng ID trong URL của bạn. Có thể dùng URL đầy đủ thay cho ID. MCP kiểm tra đúng notebook và chờ editor sẵn sàng trước khi cấu hình GPU và lấy token. Với `gpu: false`, MCP dùng cấu hình compute hiện có.

```json
{"notebook": "nb_ABC123", "gpu": true, "pair": true}
```

Để dừng runtime, gọi `molab_terminate_notebook` với cùng ID hoặc `tab_id` của notebook. Tool dùng thao tác **Shutdown notebook** trên dashboard Molab. Việc dừng kết thúc tiến trình đang chạy và làm mất biến trong bộ nhớ. Notebook đã lưu vẫn có thể mở lại bằng ID cũ.

```json
{"notebook": "nb_ABC123"}
```

Cả hai thao tác thuộc chế độ owner. Khi mở lại, dùng `connection_id` hoặc `connection_file` vừa nhận cho phiên mới. Kết quả `stopped` xác nhận runtime đã dừng. `already_stopped` cho biết notebook đã dừng từ trước. Khi nhận `termination_unverified`, gọi lại cùng tool và ID để kiểm tra trạng thái đã gửi.

## Công cụ

| Công cụ | Tác vụ |
| --- | --- |
| `molab_open`, `molab_tabs`, `molab_close_tab` | Mở dashboard hoặc URL notebook, tìm tab editor và quản lý tab. |
| `molab_init_notebook`, `molab_attach_gpu`, `molab_pair_agent` | Tạo hoặc tiếp tục notebook, cấu hình GPU, lấy thông tin Pair cho agent. |
| `molab_list_notebooks` | Liệt kê notebook trong workspace và tìm theo tên trên dashboard. |
| `molab_browse_notebooks`, `molab_star_notebook`, `molab_notebook_visibility` | Duyệt Discover, Stars, khóa học và bộ sưu tập. Gắn hoặc bỏ sao. Xem mức hiển thị hoặc đặt `public` hay `unlisted`. |
| `notebook_agents`, `notebook_inbox`, `notebook_send_message` | Trên marimo 0.26.1+, kết nối hộp thư với `action: "connect"`, đọc với `"read"` và đóng với `"disconnect"`. Kiểm tra ID người nhận trước khi gửi. Tin nhắn có thể được các bên đọc sự kiện notebook nhìn thấy. |
| `molab_terminate_notebook` | Dừng runtime của notebook được chọn qua ID, URL hoặc tab. |
| `molab_snapshot`, `molab_screenshot`, `molab_action` | Đọc giao diện và thao tác với menu, editor, hộp thoại, canvas. Dùng cho các mục Molab hiển thị như đổi tên, fork, chia sẻ, nhập GitHub, tải tệp lên hoặc xuất notebook. |
| `notebook_sessions`, `notebook_gpu_status` | Tìm phiên đang mở và kiểm tra GPU bên trong kernel. |
| `notebook_cells`, `notebook_cell` | Đọc mã và ID cell. Tạo, sửa, chạy hoặc xóa cell qua runtime. Dùng `expected_code` để phát hiện cell đã bị người khác sửa. |
| `notebook_execute`, `notebook_widget`, `notebook_package` | Thử Python trong scratchpad, đặt giá trị widget và quản lý package của notebook. |

Ví dụ mở menu **Share** bằng `molab_action`. Lấy chỉ số frame và tên nút từ `molab_snapshot` của tab hiện tại.

```json
{
  "tab_id": "ID-trong-molab_tabs",
  "action": {"kind": "click", "frame": 0, "target": {"role": "button", "name": "Share"}}
}
```

Dùng `kind: "copy"` cho nút sao chép liên kết, `"upload"` với ô chọn tệp hoặc nút mở file picker và `"download"` với nút xuất tệp. Hai thao tác tệp nhận `path` tương đối với `--workspace`. Download cần tên tệp mới trong thư mục đã tồn tại. Snapshot có thể gồm nhiều frame, mỗi frame có cây điều khiển và chỉ số riêng. Các bước xác thực ngoài Molab được thực hiện trực tiếp trong cửa sổ của owner.

Ví dụ thêm cell bằng `notebook_cell` trong chế độ agent. Ở chế độ owner, bổ sung `connection_id` vào cùng đối tượng.

```json
{"action": "create", "code": "samples = [3, 5, 8]", "run": true}
```

Sau đó gọi `notebook_execute` với `{"code": "print(sum(samples))"}`. Kết quả chuẩn là `16` trong `stdout`. Dùng `notebook_cell` để các thay đổi mã xuất hiện trong editor và được lưu vào notebook.

## Khi thao tác bị gián đoạn

- Nếu nhận `incomplete`, giữ `tab_id`, đọc `stage`, `code` và `next_tool`. Khi đã có `notebook_url`, tiếp tục trên notebook đó. Khi client mất kết nối giữa chừng, dùng `molab_tabs` tìm tab đã mở trước khi tạo lại.
- Khi nhận `gpu_unverified`, xem `kernel_gpu.detail`. Nếu kernel đang khởi động, gọi lại `notebook_gpu_status` với `connection_id`. Nếu Molab đã thay token hoặc session sau khi restart, gọi `molab_pair_agent` trên tab cũ và dùng kết nối mới.
- Nếu Molab báo thiếu GPU hoặc giới hạn tài khoản, kết quả sẽ ghi trạng thái tương ứng khi UI cho biết. Có thể ghép nối notebook hiện tại bằng `molab_pair_agent` nếu muốn tiếp tục dùng CPU.
- Nếu Molab đổi tên nút hoặc bố cục, dùng snapshot, screenshot và action để thao tác với các điều khiển đang hiển thị. Để dùng phiên owner trên máy có desktop, chạy ở chế độ mặc định có cửa sổ. Trên Linux, nếu client MCP không truyền biến môi trường desktop, server tự dùng Chromium headless với profile hiện tại. Cũng có thể chọn `owner --headless` khi profile đã đăng nhập.

## Client MCP khác và kiểm thử

Server dùng transport `stdio`. Với client hỗ trợ `mcpServers`, ví dụ dưới đây giới hạn agent ở một kết nối Pair. Để dùng bản wheel, thay `"marimo-molab-mcp@0.2.0"` bằng ba đối số `"--from", "/duong-dan/marimo_molab_mcp-0.2.0-py3-none-any.whl", "marimo-mcp"`.

```json
{
  "mcpServers": {
    "molab": {
      "command": "uvx",
      "args": ["marimo-molab-mcp@0.2.0", "agent", "--connection", "/duong-dan/connection.json", "--workspace", "/duong-dan/du-lieu"]
    }
  }
}
```

Để chạy dưới quyền owner trên máy của bạn, cài Chromium như trên và dùng `"args": ["marimo-molab-mcp@0.2.0", "owner", "--workspace", "/duong-dan/du-lieu"]`. Owner hỗ trợ `--state-dir` để chọn nơi lưu profile và tệp Pair, mặc định là `$XDG_DATA_HOME/marimo-mcp` hoặc `~/.local/share/marimo-mcp`. Cấu hình Codex trong dự án đặt thời hạn 1.800 giây mỗi lần gọi để hỗ trợ tệp lớn. Nếu dùng Chrome cài sẵn, đặt `MARIMO_MCP_BROWSER_CHANNEL=chrome` cho server.

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests
```

Bộ test chạy với Chromium và dữ liệu mô phỏng cho luồng dashboard → GPU → Pair, kiểm tra phân quyền tệp, giao thức runtime và hai chế độ MCP qua stdio. Cấp phát GPU trên dịch vụ thật cần phiên Molab đã đăng nhập và GPU khả dụng cho tài khoản.
