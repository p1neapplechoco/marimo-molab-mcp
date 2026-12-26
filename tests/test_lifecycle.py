import re
import shutil
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import lifecycle
from marimo_mcp.browser import Browser

DASHBOARD = "https://molab.marimo.io/notebooks"
NOTEBOOK = DASHBOARD + "/nb_test"
POD = "https://test.sb.molab.run"
PAIR = f"URL: {POD}/base/\nSession: test-session\nUse `export MARIMO_TOKEN=example-fake-token`."


@pytest.fixture
async def editor(tmp_path):
    # Route all traffic locally, including the distinct editor iframe origin.
    owner = Browser(tmp_path / "profile", headless=True)
    async with async_playwright() as driver:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(driver.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        chromium = await driver.chromium.launch(executable_path=chrome)
        context = await chromium.new_context()
        pages = {
            DASHBOARD: f"""<button onclick="location.href='{NOTEBOOK}'">Create a notebook</button>""",
            NOTEBOOK: f"""<header>
                <button onclick="panel.hidden=false">4 CPU · 32 GiB</button>
                <section id="panel" hidden>
                  <h3>Configure Resources</h3><label>GPUs
                    <button role="combobox" onclick="options.hidden=false" id="combo">None</button>
                  </label>
                  <div id="options" role="listbox" hidden>
                    <div role="option" onclick="combo.textContent=this.textContent; options.hidden=true">RTX Pro 6000 (Blackwell)</div>
                  </div>
                  <button onclick="window.applied=(window.applied||0)+1;panel.hidden=true">Save and restart</button>
                </section></header>
                <iframe src="{POD}"></iframe>""",
            POD
            + "/": f"""<button data-testid="notebook-menu-dropdown" aria-label="Config" onclick="actions.hidden=false"></button>
                <div id="actions" role="menu" hidden><button role="menuitem" onclick="pair.showModal()">Pair an agent</button></div>
                <dialog id="pair" aria-labelledby="pair-title">
                    <h2 id="pair-title">Pair an agent to this notebook</h2>
                    <button role="tab">Codex</button>
                    <div><code>uvx marimo@latest pair prompt --url '{POD}/base/' --session test-session --with-token</code><button>Copy command</button></div>
                    <div><code>********oken</code><button aria-label="Copy token" onclick="navigator.clipboard.writeText('example-fake-token')"></button></div>
                    <button onclick="pair.close()">Close</button>
                </dialog>""",
        }

        async def handle(route):
            await route.fulfill(
                content_type="text/html", body=pages.get(route.request.url, "")
            )

        await context.route("**/*", handle)
        page = await context.new_page()
        yield owner, page, pages
        await chromium.close()


async def test_create_gpu_pair_and_resume(editor):
    owner, page, _ = editor
    await page.goto(DASHBOARD)
    assert await lifecycle.create_notebook(owner, page) == page
    assert await lifecycle.create_notebook(owner, page) == page
    assert page.url == NOTEBOOK
    assert (await lifecycle.ensure_gpu(owner, page))["gpu"] == "requested"
    assert (await lifecycle.ensure_gpu(owner, page))["gpu"] == "configured"
    assert await page.evaluate("window.applied") == 1
    grant = await lifecycle.issue_pair_token(owner, page)
    assert grant == {
        "url": POD + "/base",
        "session": "test-session",
        "token": "example-fake-token",
    }


@pytest.mark.parametrize("tab", ["Other Agents", "Any agent", None])
async def test_copy_prompt_from_other_agents(editor, tab, monkeypatch):
    owner, page, pages = editor
    monkeypatch.setattr(lifecycle, "_TIMEOUT", 1500)
    selector = f'<button role="tab">{tab}</button>' if tab else ""
    pages[POD + "/"] = f"""<dialog open aria-label="Pair an agent">
        {selector}<button aria-label="Copy prompt"
        onclick="navigator.clipboard.writeText(document.getElementById('prompt').value)">Copy</button>
        <textarea id="prompt"></textarea></dialog>"""
    await page.goto(NOTEBOOK)
    await page.frame_locator("iframe").locator("#prompt").fill(PAIR)
    assert await lifecycle.issue_pair_token(owner, page) == lifecycle.parse_pair_prompt(
        PAIR
    )


@pytest.mark.parametrize("client", ["Claude", "Claude Code", "OpenCode", "Terminal"])
async def test_pair_fallback_uses_available_command_tab(editor, client, monkeypatch):
    owner, page, pages = editor
    monkeypatch.setattr(lifecycle, "_TIMEOUT", 1500)
    pages[POD + "/"] = f"""<dialog open aria-label="Pair an agent">
        <button role="tab" aria-selected="true">Other Agents</button>
        <button role="tab" disabled>Unavailable</button>
        <button role="tab" onclick="terminal.hidden=false; promptCopy.hidden=true">{client}</button>
        <button id="promptCopy" aria-label="Copy prompt"
            onclick="navigator.clipboard.writeText('URL: {POD}/base')">Copy</button>
        <section id="terminal" hidden>
          <div><code>uvx marimo pair prompt --url '{POD}/base/' --notebook 'nb-host' --with-token</code>
            <button>Copy command</button></div>
          <button aria-label="Copy token"
            onclick="navigator.clipboard.writeText('example-fake-token')">Copy</button>
        </section>
    </dialog>"""
    await page.goto(NOTEBOOK)
    assert await lifecycle.issue_pair_token(owner, page) == {
        "url": POD + "/base",
        "notebook": "nb-host",
        "token": "example-fake-token",
    }


async def test_signed_out_dashboard_halts_and_retries(editor):
    owner, page, pages = editor
    pages[DASHBOARD] += "<button>Sign In</button>"
    await page.goto(DASHBOARD)
    with pytest.raises(lifecycle.LifecycleError) as error:
        await lifecycle.create_notebook(owner, page)
    assert error.value.code == "sign_in_required"
    assert page.url == DASHBOARD
    await page.get_by_role("button", name="Sign In").evaluate("el=>el.remove()")
    assert (await lifecycle.create_notebook(owner, page)).url == NOTEBOOK


async def test_quota_or_unknown_gpu_never_restarts(editor):
    owner, page, _ = editor
    await page.goto(NOTEBOOK)
    await page.locator("#combo").evaluate("el=>el.textContent='unrecognized'")
    with pytest.raises(lifecycle.LifecycleError) as error:
        await lifecycle.ensure_gpu(owner, page)
    assert error.value.code == "unknown_gpu"
    await page.locator("#panel").evaluate(
        "el=>el.insertAdjacentHTML('beforeend','<p>GPU access is temporarily restricted for your account.</p>')"
    )
    with pytest.raises(lifecycle.LifecycleError) as error:
        await lifecycle.ensure_gpu(owner, page)
    assert error.value.code == "gpu_unavailable"
    assert await page.evaluate("window.applied") is None


async def test_unknown_create_outcome_never_resubmits(editor, monkeypatch):
    owner, page, pages = editor
    pages[DASHBOARD] = (
        '<button onclick="window.submitted=(window.submitted||0)+1">Create a notebook</button>'
    )
    await page.goto(DASHBOARD)
    monkeypatch.setattr(lifecycle, "_TIMEOUT", 500)
    for _ in range(2):
        with pytest.raises(lifecycle.LifecycleError) as error:
            await lifecycle.create_notebook(owner, page)
        assert error.value.code == "creation_pending"
    assert await page.evaluate("window.submitted") == 1


@pytest.mark.parametrize(
    "text, token, code",
    [
        ("URL: https://example.org\nToken: private-example", None, "invalid_pair_url"),
        (f"URL: {POD}", "******xyz", "missing_pair_token"),
        (f"marimo pair prompt --url '{POD}' --with-token", None, "missing_pair_token"),
        ("No URL", "example-fake-token", "invalid_pair_prompt"),
    ],
)
def test_parser_errors_do_not_include_secrets(text, token, code):
    with pytest.raises(lifecycle.LifecycleError) as error:
        lifecycle.parse_pair_prompt(text, token)
    assert error.value.code == code
    assert "private-example" not in str(error.value)


async def test_resume_incomplete_gpu_selection(editor):
    owner, page, _ = editor
    await page.goto(NOTEBOOK)
    option = page.locator("[role=option]")
    await option.evaluate("""option => option.addEventListener('click', () => {
        const msg = document.createElement('p');
        msg.id='quota'; msg.textContent='GPU quota exceeded';
        document.querySelector('#panel').appendChild(msg);
    }, {once:true})""")
    with pytest.raises(lifecycle.LifecycleError) as error:
        await lifecycle.ensure_gpu(owner, page)
    assert error.value.code == "gpu_unavailable"
    assert await page.evaluate("window.applied") is None
    await page.locator("#quota").evaluate("el=>el.remove()")
    assert (await lifecycle.ensure_gpu(owner, page))["gpu"] == "requested"
    assert await page.evaluate("window.applied") == 1


async def test_existing_unsaved_form_is_preserved(editor):
    owner, page, _ = editor
    await page.goto(NOTEBOOK)
    await page.get_by_role("button", name=re.compile(r"^4 CPU")).click()
    await page.get_by_role("combobox").click()
    await page.get_by_role("option").click()
    assert (await lifecycle.ensure_gpu(owner, page))["gpu"] == "selected"
    assert await page.locator("#panel").is_visible()
    assert await page.evaluate("window.applied") is None


async def test_wait_for_restart_and_refresh_stale_dialog(editor):
    owner, page, _ = editor
    await page.goto(NOTEBOOK)
    await page.evaluate("""() => {
        const save = document.querySelector('#panel > button');
        save.onclick = () => {
            save.disabled = true;
            save.textContent = '';
            setTimeout(() => {
                save.disabled = false;
                save.textContent = 'Save and restart';
                window.restartFinished = true;
            }, 500);
        };
        document.addEventListener('keydown', e=>{
            if(e.key==='Escape') document.querySelector('#panel').hidden=true;
        });
    }""")
    pod = page.frame_locator("iframe")
    await pod.get_by_test_id("notebook-menu-dropdown").click()
    await pod.get_by_role("menuitem").click()
    await pod.locator("#pair").evaluate("""el => {
        el.addEventListener('close', () => {
            const button=el.querySelector('[aria-label="Copy token"]');
            button.onclick=()=>navigator.clipboard.writeText('refreshed-token');
        });
    }""")
    await lifecycle.ensure_gpu(owner, page)
    assert await page.evaluate("window.restartFinished")
    assert not await page.locator("#panel").is_visible()
    assert (await lifecycle.issue_pair_token(owner, page))["token"] == "refreshed-token"


async def test_current_hosted_compute_form_applies_gpu(editor):
    owner, page, _ = editor
    await page.goto(NOTEBOOK)
    await page.locator("header > button").evaluate("""button => {
        button.setAttribute("aria-label", "Configure compute: 4 CPU, 32 GiB");
        document.querySelector("h3").textContent = "Compute";
        document.querySelector("#panel > button").textContent = "Apply and restart";
    }""")
    result = await lifecycle.ensure_gpu(owner, page)
    assert result["gpu"] == "requested"
    assert await page.evaluate("window.applied") == 1


@pytest.fixture
async def compute(editor):
    owner, page, pages = editor
    pages[NOTEBOOK] = """
        <button aria-label="Configure compute: 4 CPU, 32 GiB" onclick="panel.hidden=false">Compute</button>
        <section id="panel" hidden>
          <h3>Compute</h3>
          <div><div><span>CPU cores</span><span>4 cores</span></div>
            <div><button role="slider" aria-label="CPU cores"></button></div>
            <div><span>2 cores</span><span>8 cores</span></div>
          </div>
          <div><div><span>Memory</span><span>32 GiB</span></div>
            <div><button role="slider" aria-label="Memory"></button></div>
            <div><span>16 GiB</span><span>64 GiB</span></div>
          </div>
          <label>GPU<select id="gpu"><option>None</option><option>RTX Pro 6000 (Blackwell)</option></select></label>
          <button id="apply" disabled onclick="window.restarts++; panel.hidden=true; this.disabled=true">Apply and restart</button>
        </section>
        <script>
          window.restarts=0;
          document.onkeydown=e=>{if(e.key==="Escape") panel.hidden=true};
          gpu.onchange=()=>{apply.disabled=false};
          document.querySelectorAll('[role=slider]').forEach((el,i)=>{
              const levels=i?[16,32,64]:[2,4,8], unit=i?" GiB":" cores";
              el.ariaValueMin="0"; el.ariaValueMax="2";
              let index=1;
              function show(){
                  el.ariaValueNow=String(index); el.ariaValueText=levels[index]+unit;
              }
              show();
              el.onkeydown=e=>{
                  if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
                  index=Math.max(0,Math.min(2,index+(e.key==="ArrowLeft"?-1:1)));
                  show(); apply.disabled=false;
              };
          })
        </script>
    """
    await page.goto(NOTEBOOK)
    return owner, page


async def test_compute_reads_and_sets_exact_discrete_values_with_one_restart(compute):
    owner, page = compute
    before = await lifecycle.configure_compute(owner, page)
    assert before["status"] == "current"
    assert (before["cpu"], before["ram_gb"], before["gpu"]) == (4, 32, False)
    assert before["cpu_range"] == [2, 8] and before["ram_gb_range"] == [16, 64]
    assert await page.evaluate("window.restarts") == 0
    updated = await lifecycle.configure_compute(owner, page, gpu=True, cpu=8, ram_gb=16)
    assert updated["status"] == "requested"
    assert (updated["cpu"], updated["ram_gb"], updated["gpu"]) == (8, 16, True)
    assert "RTX Pro 6000" in updated["model"]
    assert (await lifecycle.configure_compute(owner, page, cpu=8))[
        "status"
    ] == "unchanged"
    assert await page.evaluate("window.restarts") == 1
    disabled = await lifecycle.configure_compute(owner, page, gpu=False)
    assert (disabled["cpu"], disabled["ram_gb"], disabled["gpu"]) == (8, 16, False)
    assert await page.evaluate("window.restarts") == 2


async def test_unavailable_level_never_rounds_or_leaves_partial_draft(compute):
    owner, page = compute
    with pytest.raises(lifecycle.LifecycleError) as exc:
        await lifecycle.configure_compute(owner, page, gpu=True, cpu=8, ram_gb=48)
    assert exc.value.code == "resource_unavailable"
    current = await lifecycle.configure_compute(owner, page)
    assert (current["cpu"], current["ram_gb"], current["gpu"]) == (4, 32, False)
    assert await page.evaluate("window.restarts") == 0


async def test_fixed_plan_reports_resources_and_preserves_disabled_gpu(compute):
    owner, page = compute
    await page.locator("[role=slider]").first.evaluate(
        """el=>el.parentElement.parentElement.innerHTML='<span>CPU</span><span>4 cores</span>'"""
    )
    await page.locator("#gpu").evaluate("el=>el.disabled=true")
    with pytest.raises(lifecycle.LifecycleError) as exc:
        await lifecycle.configure_compute(owner, page, cpu=8)
    assert exc.value.code == "resource_unavailable"
    updated = await lifecycle.configure_compute(owner, page, cpu=4, ram_gb=64)
    assert (updated["cpu"], updated["ram_gb"], updated["gpu"]) == (4, 64, False)
    assert await page.evaluate("window.restarts") == 1
