import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright

root = Path(__file__).resolve().parents[1]
server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(root / "web")))
Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/models/rag.html"
out = root / "evidence"
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.environ.get("CHROME", "/usr/bin/chromium"),
        headless=True,
        args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
    )
    for view in [{"width": 1440, "height": 960}, {"width": 390, "height": 844}]:
        page = browser.new_page(viewport=view)
        errors = []
        external = []
        page.on("pageerror", lambda error, captured=errors: captured.append(str(error)))
        page.on(
            "request",
            lambda r, captured=external: (
                captured.append(r.url) if not r.url.startswith(f"http://127.0.0.1:{server.server_port}") else None
            ),
        )
        page.goto(url)
        assert page.locator("#method").input_value() == "balanced"
        page.locator("details").first.locator("summary").click()
        page.locator("#sources").fill(
            "The library opened in May 2018. It has fifty books.\n\n"
            "The archive is in Chennai. It holds photographs and maps."
        )
        page.locator("#q").fill("When did the library open?")
        page.locator("#q").press("Enter")
        assert "May 2018" in page.locator("#answer").inner_text()
        assert "SELECTED" in page.locator("#citations").inner_text()
        assert page.locator("#decisionDetail").inner_text().startswith("Gate score ")
        page.screenshot(path=str(out / f"selective-accepted-{view['width']}.png"), full_page=True)
        page.locator("#q").fill("Which spaceship landed on Mars?")
        page.locator("#q").press("Enter")
        expect(page.locator("#outcome")).to_contain_text("Abstained", timeout=3000)
        assert "SELECTED" not in page.locator("#citations").inner_text()
        page.screenshot(path=str(out / f"selective-rejected-{view['width']}.png"), full_page=True)
        page.locator("#q").fill("When did the library open?")
        for value in ["v2strict", "recall", "net", "strict", "lex"]:
            page.locator("#method").select_option(value)
            assert page.locator("#answer").inner_text()
        page.locator("#sources").fill("<script>alert(1)</script> The library opened in May 2018.")
        page.locator("#method").select_option("lex")
        assert page.locator("#citations script").count() == 0
        assert not errors, errors
        assert not external, external
        # page width not larger than viewport (overflowing table wrapper allowed internally).
        assert page.evaluate("document.documentElement.scrollWidth") <= view["width"] + 1
        page.close()
    browser.close()
server.shutdown()
print("Browser regression passed desktop and mobile; no external requests or JS errors.")
