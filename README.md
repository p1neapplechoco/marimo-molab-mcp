# marimo MCP for Molab

<!-- mcp-name: io.github.p1neapplechoco/marimo-molab-mcp -->

Use your coding agent to upload a dataset to [Molab](https://docs.marimo.io/guides/molab/), run Python in a live marimo notebook, and download the resulting checkpoint. You can disconnect during training and check the job later, as long as the runtime stays up.

The server speaks **MCP over stdio**. You can use any MCP client that launches a local process.

[PyPI](https://pypi.org/project/marimo-molab-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.p1neapplechoco%2Fmarimo-molab-mcp/versions/latest) · [Releases](https://github.com/p1neapplechoco/marimo-molab-mcp/releases)

## Quick start

Install [uv](https://docs.astral.sh/uv/) on the machine where your agent runs. Choose how the agent should connect.

| Mode | Use it when | What the agent can do |
| --- | --- | --- |
| `owner` | You sign in to Molab on this machine. | Manage notebooks, choose compute, pair with kernels, and use all notebook tools. |
| `agent` | Someone gave you a [Pair file](#share-access-to-one-notebook). | Run Python, transfer files, and manage jobs and cells on one paired runtime. No browser required. |

In **owner mode**, install Chromium once. The server opens a separate window for sign-in, compute settings, and [marimo Pair](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/). After pairing, files go directly through the runtime API.

```bash
uvx --from 'marimo-molab-mcp==0.2.2' playwright install chromium
```

### Choose a launch command

Your client runs one of these commands for you. Replace `/path/to/project` with the absolute path to the folder your agent can read and write on the machine running MCP.

```bash
# Manage your Molab account
uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/project

# Connect to one paired notebook
uvx marimo-molab-mcp@0.2.2 agent --connection /path/to/connection.json --workspace /path/to/project
```

If your client asks for separate fields, set the command to `uvx` and pass the rest as arguments. Keep each path in a single argument, even if it contains spaces. Clients that only accept a remote HTTP URL can't run this server directly.

## Set up your client

| Client | Setup |
| --- | --- |
| Claude Code | [Register a server for the current project](#claude-code) |
| GitHub Copilot CLI or Codex | [Add a server from the terminal](#github-copilot-and-codex) |
| Claude Desktop, Cursor, Gemini CLI, Antigravity, Windsurf, VS Code | [Add a JSON entry](#json-configuration) |
| OpenCode | [Use a local command array](#opencode) |

Already configured? [Check the connection](#check-the-connection) or [run a training script](#run-a-training-script).

### Claude Code

Run the registration command in the project where you want to use Molab. [Claude Code](https://code.claude.com/docs/en/mcp) keeps this configuration local to you and the current project by default.

```bash
claude mcp add --transport stdio molab -- uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/project
claude mcp get molab
```

If you have a Pair file, use this command instead.

```bash
claude mcp add --transport stdio molab-notebook -- uvx marimo-molab-mcp@0.2.2 agent \
  --connection /path/to/connection.json --workspace /path/to/project
claude mcp get molab-notebook
```

Look for `Connected`. This confirms Claude Code can start the server. You still need a live kernel to run notebook tools.

### GitHub Copilot and Codex

Pick the line for your client. For agent mode, replace everything after `--` with the paired notebook command above.

```bash
# GitHub Copilot CLI
copilot mcp add --timeout 1800000 molab -- uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/project

# Codex
codex mcp add molab -- uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/project
```

In an open [Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-mcp-servers) session, use `/mcp reload` and then `/mcp get molab`. The timeout above allows 30 minutes per call for large transfers.

### JSON configuration

For clients that read `mcpServers`, add the `molab` entry to your existing configuration. Keep any servers you already have.

```json
{
  "mcpServers": {
    "molab": {
      "command": "uvx",
      "args": ["marimo-molab-mcp@0.2.2", "owner", "--workspace", "/path/to/project"]
    }
  }
}
```

| Client | Where to put it |
| --- | --- |
| [Claude Desktop](https://modelcontextprotocol.io/docs/develop/connect-local-servers) | Open **Settings → Developer → Edit Config** to edit `claude_desktop_config.json`. |
| [Cursor](https://cursor.com/docs/context/mcp) | `.cursor/mcp.json` for one project or `~/.cursor/mcp.json` for your account. |
| [Gemini CLI](https://geminicli.com/docs/tools/mcp-server/) | `.gemini/settings.json` in the project or `~/.gemini/settings.json`. |
| [Google Antigravity](https://antigravity.google/docs/mcp/?tab=ide) | `~/.gemini/config/mcp_config.json` or `.agents/mcp_config.json` in a trusted workspace. |
| [Windsurf](https://docs.devin.ai/windsurf/plugins/cascade/mcp) | Choose **Open MCP config file** in Cascade's MCP menu and refresh after saving. |
| [VS Code with Copilot](https://code.visualstudio.com/docs/agents/reference/mcp-configuration) | Use `~/.copilot/mcp-config.json` on the host running Copilot. Skip this if you already added the server with Copilot CLI on that host. |

If you're editing VS Code's `.vscode/mcp.json` instead, use `servers` as the top-level key and include `"type": "stdio"` in the `molab` entry.

For **agent mode**, use this `args` array in any of the configurations above.

```json
["marimo-molab-mcp@0.2.2", "agent", "--connection", "/path/to/connection.json", "--workspace", "/path/to/project"]
```

### OpenCode

[OpenCode](https://opencode.ai/docs/mcp-servers/) expects the executable and arguments in one array under `mcp`. Add this to [`opencode.json`](https://opencode.ai/docs/config/) and check the connection with `opencode mcp list`.

```json
{
  "mcp": {
    "molab": {
      "type": "local",
      "command": ["uvx", "marimo-molab-mcp@0.2.2", "owner", "--workspace", "/path/to/project"]
    }
  }
}
```

## Check the connection

Restart your client or reload its MCP servers. Check that `upload_file` and `execute_code` appear in the tool list. If a desktop app can't find `uvx`, use its absolute path. When upgrading, keep your existing `--workspace`, `--state-dir`, and `--connection` paths. You can check the installed version with `uvx marimo-molab-mcp@0.2.2 --version` or the client's `serverInfo.version`.

In **owner mode**, ask your agent to open Molab. It calls `molab_open` and gets a `tab_id`. Sign in directly in the Chromium window. Keep the editor open while you work.

**For a new notebook**

> Create a GPU notebook called Experiment 01, pair with it, and tell me which GPU the kernel sees. Wait for me before starting training.

**For an existing notebook**

> Find Experiment 01 in my saved notebooks. Reconnect if there's a saved connection. Otherwise, pair with the existing notebook and keep its current compute settings. Run `print(4 + 8)` and show me stdout.

The second prompt should return `12`. Opening a stopped notebook can start a runtime.

In **agent mode**, start with `notebook_sessions` and `reconnect_kernel`. The server selects the Pair file at startup, so omit `connection_id` from every call.

## Run two agents at once

On Linux and macOS, start each trusted client in `owner` mode under the same OS account. Keep the same `--state-dir` and give each client its own project folder. Use version 0.2.2 or later in every client that opens the dashboard. Give each client one of these commands.

```bash
uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/experiment-a
uvx marimo-molab-mcp@0.2.2 owner --workspace /path/to/experiment-b
```

The first client to use the dashboard starts Chromium. Its browser and display settings apply until the last browser client disconnects. Both clients use the existing Molab sign-in. Each sees only its own tabs and popups through `molab_tabs`. When a client disconnects, its tabs close. Other clients keep their tabs.

**Use a separate notebook for each independent experiment.** Both owners can manage the same account and see the same saved Pair connections. If they choose the same kernel, they share Python variables, GPU memory and the effect of an interrupt or shutdown. To limit a client to one notebook, give it a [Pair file](#share-access-to-one-notebook) and use `agent` mode.

For a running notebook, look up its exact `nb_…` ID in `list_connections` and pass the matching `connection_id` to `reconnect_kernel`. This works without Chromium, including on Windows. If the notebook has no saved connection, use `list_notebooks` to identify it before opening the editor.

### Sign in outside Playwright

If Google declines sign-in in the automated window, wait until it's safe to close the owner sessions using that profile. Run this command in a desktop session.

```bash
uvx marimo-molab-mcp@0.2.2 login
```

Sign in directly in the Chrome or Chromium window, then close that window before starting your clients. The command uses the dedicated MCP profile. If you set `--state-dir` on `owner`, pass the same directory to `login`. A different state directory starts with its own sign-in and Pair files.

For a browser installed outside the usual locations, use `login --executable /path/to/browser` and set `MARIMO_MCP_BROWSER_EXECUTABLE` to the same path in each client. Leave `MARIMO_MCP_BROWSER_CHANNEL` unset if you want MCP to use that executable. You can also [import a Pair prompt](#share-access-to-one-notebook) from an editor in your usual browser.

## Choose the right notebook

| ID | Where to find it | When to use it |
| --- | --- | --- |
| `notebook` | The `nb_…` ID or URL from `list_notebooks` | Open or shut down a saved notebook, even if its editor is closed. |
| `tab_id` | `molab_open` or `molab_tabs` | Work with a specific editor or dashboard tab. |
| `connection_id` | The Pair result or `list_connections` | Select a paired runtime in owner mode. Omit it in agent mode. |
| `session_id` | `notebook_sessions` | Select a session if more than one is available, or interrupt foreground code. |

**To reconnect**, call `list_connections` and pass the saved `connection_id` to `reconnect_kernel`. This checks the running kernel without starting a new pod. The first connection on a machine records the session, notebook, and Python process. If the kernel has changed, use `molab_pair_agent` on its editor tab to pair again.

**To open a saved notebook**, call `list_notebooks` with `{}` or a filter such as `{"query":"Experiment 01"}`. Results include stopped and untitled notebooks. If `complete` is false, check `detail` and narrow the query. Pass the returned ID or URL to `molab_init_notebook`.

```json
{"notebook": "nb_ABC123", "gpu": false, "pair": true}
```

**To create a notebook**, call `create_notebook` with `{"title":"Experiment 01"}`. Both `create_notebook` and `molab_init_notebook` request a GPU and pair by default. Set `pair` to `false` to skip pairing. With both options enabled, the server checks the GPU with `nvidia-smi`. Look for `status: completed` and the device name and memory in `kernel_gpu.devices`.

You can also call `molab_init_notebook` with an editor's `tab_id` to continue setup. Passing only a dashboard tab or omitting both `tab_id` and `notebook` creates a new notebook.

## Run a training script

Suppose your local workspace contains `data/train.csv` and `train.py`, and the script writes a checkpoint to `results/model.pt`. Each row below is one tool call. Replace `ID` with your `connection_id` in owner mode. In agent mode, remove that field.

| Tool | Arguments |
| --- | --- |
| `upload_file` | `{"connection_id":"ID","local_path":"data/train.csv","remote_path":"data/train.csv"}` |
| `execute_code` | `{"connection_id":"ID","code":"from pathlib import Path\nprint(Path('data/train.csv').stat().st_size)"}` |
| `upload_file` | `{"connection_id":"ID","local_path":"train.py","remote_path":"train.py"}` |
| `run_async` | `{"connection_id":"ID","job_id":"exp01-run01","code":"import runpy\nrunpy.run_path('train.py', run_name='__main__')"}` |
| `get_job_status` | `{"connection_id":"ID","job_id":"exp01-run01","tail_bytes":4096}` |
| `list_files` | `{"connection_id":"ID","path":"results"}` |
| `download_file` | `{"connection_id":"ID","remote_path":"results/model.pt","local_path":"exp01/model.pt"}` |

Wait for `get_job_status` to report `succeeded` before the last two calls. You can run several notebooks in parallel by using a separate `connection_id` and local output directory for each experiment.

### Transfer large files

- `local_path` points inside `--workspace` on the machine running the server. The workspace defaults to the server's working directory. `remote_path` can be absolute on the pod or relative to the kernel's working directory. The server creates missing destination directories.
- `chunk_size` is in bytes. It defaults to 8 MiB and supports up to 64 MiB. Uploads verify each chunk. Both directions verify the whole file's SHA-256 before putting it in place. Pass `sha256` if you already know the expected digest.
- If the connection drops, repeat the call with the same arguments. The server resumes from the partial file. Downloads start over if the runtime ignores HTTP Range requests. The result includes both paths, `size`, `sha256`, and `resumed_from`.
- Set `overwrite: true` only when you intend to replace an existing file. Allow enough time in your MCP client for the transfer to finish.

To read the last 4 KiB of a UTF-8 log, call `read_file` with `{"connection_id":"ID","path":"train.log","offset":-4096,"limit":4096}`. Offsets and limits count bytes. Use `next_offset` to keep reading, or `download_file` for binary data.

### Choose how to run Python

| Tool | Where the code runs | What you get |
| --- | --- | --- |
| `execute_code` | The live kernel's scratchpad | `success`, `stdout`, `stderr`, `truncated`, and `output`. Each console stream returns up to 65,536 characters. Large or rich results go to `output.local_path` under `local_dir` in the workspace. |
| `run_async` | A separate Python process on the pod | A `job_id` for polling. The script inherits the kernel's environment and working directory. It has its own memory, so import packages and load data in the script. |
| `create_cell`, `update_cell`, `run_cell` | A saved notebook cell | Code you can inspect, edit, and rerun in the editor. |

Give each training run a unique `job_id` **before** submitting it. If the call times out, check `get_job_status` first. On the same kernel, resubmitting the same ID and code returns the existing job. Different code under that ID returns `conflict`.

`get_job_status` returns the tail of each log, `stdout_path`, `stderr_path`, and the exit code when available. Use `tail_bytes` to choose how much of each stream to read. The default is 8,192 bytes and the maximum is 16,384.

To interrupt a background job, pass its `job_id` to `interrupt_execution`. This sends SIGINT to the job's process group. Poll again to confirm it exited. To interrupt foreground execution across the kernel, omit `job_id` and pass the exact `session_id` from `notebook_sessions`. Include `connection_id` in owner mode.

A background job can keep running through an MCP restart while the pod and kernel stay up. Reconnect to the same kernel before polling again.

## Work with cells and outputs

Use `notebook_cells` to read the current code and cell IDs. For example, in agent mode, call `create_cell` with the following arguments.

```json
{"code": "samples = [3, 5, 8]", "run": true}
```

Save the `cell_id` from `create_cell` for later edits and reruns. Call `execute_code` with `{"code":"print(sum(samples))"}`. You should see `16` in `stdout`. Pass the previous source as `expected_code` to `update_cell` if you want the edit to fail when someone else has changed the cell.

To save the last output without rerunning the cell, call `get_cell_output` with `cell_id` and an optional `local_dir`. Each entry in `artifacts` includes a `local_path`, size, and SHA-256. The server can save images, video, HTML, tables, chart specifications, and console logs. Interactive tables include the rows displayed in the notebook.

## Manage compute and shut down

Call `configure_compute` with just `tab_id` to inspect the current resources. Add `cpu` for CPU cores, `ram_gb` for memory in GiB, or `gpu` to change the GPU selection.

**The meaning of `gpu: false` depends on the tool.** With `molab_init_notebook` or `create_notebook`, it leaves the compute settings alone. With `configure_compute`, it switches to CPU only. Setting `gpu: true` in `configure_compute` requests an RTX PRO 6000 when available.

Changing compute can restart the runtime and clear in-memory variables. Save checkpoints first and pair again after a restart. `get_gpu_stats` reports VRAM in MiB and GPU utilization. PyTorch out-of-memory counters cover only the kernel process and require initialized CUDA. For a background job, check the job's `stderr` too.

When you've downloaded everything you need, call `shutdown_runtime` with `{"notebook":"nb_ABC123"}`, a Molab URL in `notebook`, or the editor's `tab_id`. This stops running processes and clears memory. You can reopen the saved notebook later with the same ID and use the new Pair connection.

- `stopped` confirms shutdown. `already_stopped` means the runtime was already off.
- If you get `termination_unverified`, repeat the call with the same target to check the outcome.

## Sync checkpoints with Hugging Face

`huggingface_sync` transfers files directly between the pod and an existing model or dataset repository. Install `huggingface_hub` on the pod and configure access there, for example with `HF_TOKEN` in Molab secrets. Keep the token out of tool arguments.

This example commits a checkpoint to `account/project`. Replace the repository and connection IDs before running it.

```json
{
  "connection_id": "ID",
  "direction": "upload",
  "repo_id": "account/project",
  "repo_type": "model",
  "remote_path": "results/model.pt",
  "path_in_repo": "exp01/model.pt",
  "job_id": "exp01-push"
}
```

Poll `get_job_status` with the job ID. For `direction: "download"`, `remote_path` is the destination directory on the pod. The tool preserves the path inside the repository. Set `kind: "folder"` to sync a directory.

## Share access to one notebook

In owner mode, `molab_init_notebook` with pairing enabled or `molab_pair_agent` returns a `connection_file` path. Send the file to the person running the agent through a private channel. They can use the [agent launch command](#choose-a-launch-command) with a workspace on their own machine.

**Treat the Pair file like a password.** Anyone with a valid token can run Python and read data available to the kernel. Store the file outside the workspace. On Linux and macOS, it must belong to the user running the server. Use `chmod 600` to restrict access. Deleting one copy leaves other copies intact.

### Import a Pair prompt

If you already have the editor open in your own browser, choose **Actions → Pair an agent → Other Agents → Copy prompt**. Run the command below, paste the prompt into the terminal, then press Ctrl-D on Linux or macOS.

```bash
uvx marimo-molab-mcp@0.2.2 import-pair
```

The command parses the prompt and prints the path to the private connection file. If the editor shows **Copy command** and **Copy token** separately, run `import-pair --ask-token`. Paste the command, press Ctrl-D, then enter the token at the hidden prompt.

## More tools

| Task | Tools |
| --- | --- |
| Manage browser tabs | `molab_open`, `molab_tabs`, `molab_close_tab` |
| Find and share notebooks | `molab_browse_notebooks` lists Discover, Stars, courses, and collections. Use `molab_star_notebook` to add or remove a star. `molab_notebook_visibility` reads or sets `public` or `unlisted`. Anyone with the link can view an unlisted notebook. |
| Check a GPU | `molab_attach_gpu` requests a GPU from the editor. `notebook_gpu_status` checks the device name and memory inside the kernel. |
| Edit the notebook | `notebook_cell` supports create, edit, run, and delete. `notebook_execute` runs scratchpad code. `notebook_widget` sets a widget value and `notebook_package` manages dependencies. |
| Message another agent | On marimo 0.26.1 or later, set `action` in `notebook_inbox` to `connect`, `read`, or `disconnect`. Check `notebook_agents` for the recipient ID before calling `notebook_send_message`. Other readers of notebook events may see the message. |
| Use the original tool names | `molab_list_notebooks` is an alias for `list_notebooks`. `molab_terminate_notebook` is an alias for `shutdown_runtime`. |

### Use the Molab interface

For actions such as forking a notebook, importing from GitHub, or opening the Share menu, inspect the tab with `molab_snapshot` or `molab_screenshot`. Each frame has its own controls. Use the frame index and button name from the current snapshot in `molab_action`.

```json
{
  "tab_id": "TAB_ID",
  "action": {"kind": "click", "frame": 0, "target": {"role": "button", "name": "Share"}}
}
```

Use `kind: "copy"` for a copy button, `"upload"` for a file input or picker, and `"download"` for an export button. Browser uploads and downloads take a `path` relative to `--workspace`. Browser downloads need a new filename in an existing directory. Complete any external sign-in steps in the owner's browser window.

## Troubleshooting

| What happened | What to do |
| --- | --- |
| Setup returned `incomplete` | Keep `tab_id`. Check `stage`, `code`, and `next_tool`. If you have a `notebook_url`, resume there. After a disconnect, check `molab_tabs` before creating another notebook. |
| Setup returned `gpu_unverified` | Check `kernel_gpu.detail`. If the kernel is starting, retry `notebook_gpu_status` with the same `connection_id`. If the token or session changed, call `molab_pair_agent` on the editor tab. |
| Molab has no GPU available or reports an account limit | You can pair the current notebook with `molab_pair_agent` and keep working on CPU. |
| A button moved or changed names | Take a fresh snapshot or screenshot and use `molab_action` with the controls you see. |
| Another browser is using the profile | Keep the active experiment running. Use an existing Pair connection if available. Once the old owner can safely exit, restart all owners with the [same updated build](#run-two-agents-at-once). Leave Chromium's lock files alone. |
| The sign-in window never opens | Start owner mode in a desktop session. On Linux, the server runs headless if the client passes neither `DISPLAY` nor `WAYLAND_DISPLAY`. For an existing signed-in profile, you can also set `owner --headless`. |

Owner mode stores the Chromium profile in `browser/` and Pair files in `connections/` under `$XDG_DATA_HOME/marimo-mcp` or `~/.local/share/marimo-mcp`. Use `--state-dir` to choose another location. Set `MARIMO_MCP_BROWSER_CHANNEL=chrome` to use an installed copy of Chrome.

## Run from source or a wheel

From the repository root, install the locked dependencies and Chromium.

```bash
uv sync --frozen
uv run --frozen playwright install chromium
```

For a local checkout, replace the [PyPI launch command](#choose-a-launch-command) with one of these commands. Replace `/path/to/marimo-mcp` with the absolute path to this repository.

```bash
# Owner
uv run --frozen --directory /path/to/marimo-mcp marimo-mcp owner \
  --workspace /path/to/project

# One paired notebook
uv run --frozen --directory /path/to/marimo-mcp marimo-mcp agent \
  --connection /path/to/connection.json --workspace /path/to/project
```

If you open this repository as a trusted project in Codex, [.codex/config.toml](.codex/config.toml) already registers the local server with a 1,800-second timeout per tool call.

For a downloaded wheel, run the first two lines in the directory containing the wheel. Give your client the last line as its launch command, substituting the absolute path to the wheel for `"$wheel"`.

```bash
wheel="$PWD/marimo_molab_mcp-0.2.2-py3-none-any.whl"
uvx --from "$wheel" playwright install chromium
uvx --from "$wheel" marimo-mcp owner --workspace /path/to/project
```

In a JSON client configuration, replace `"marimo-molab-mcp@0.2.2"` with `"--from", "/path/to/marimo_molab_mcp-0.2.2-py3-none-any.whl", "marimo-mcp"`.

### Tests

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests
```

The tests use Chromium and simulated Molab pages for notebook setup, GPU selection, and pairing. They also check file permissions, runtime communication, and both server modes over stdio. To verify GPU allocation on Molab itself, you'll need a signed-in account with GPU access and available capacity.
