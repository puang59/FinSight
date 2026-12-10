# ruff: noqa: E501
"""Record the FinSight demo as crisp 2x screenshots with real timestamps."""

import asyncio
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501"

CURSOR_JS = """
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.id = '__cursor';
  c.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;width:22px;height:22px;'
    + 'left:-50px;top:-50px;transition:transform .08s;'
    + 'background:url("data:image/svg+xml;utf8,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22>'
    + '<path d=%22M3 2l7 19 2.5-7.5L20 11z%22 fill=%22black%22 stroke=%22white%22 stroke-width=%221.5%22/></svg>") no-repeat;';
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => c.style.transform = 'scale(.8)', true);
  document.addEventListener('mouseup', () => c.style.transform = 'scale(1)', true);
});
"""

frames: list[tuple[float, Path]] = []
running = True


async def capture(page):
    i = 0
    while running:
        t = time.monotonic()
        p = OUT / f"f{i:05d}.png"
        try:
            await page.screenshot(path=str(p), animations="allow", caret="initial")
            frames.append((t, p))
            i += 1
        except Exception:
            pass
        await asyncio.sleep(0.05)


async def move_click(page, locator):
    box = await locator.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    await page.mouse.move(x, y, steps=18)
    await asyncio.sleep(0.35)
    await page.mouse.click(x, y)


async def ask(page, q):
    box = page.locator('textarea[data-testid="stChatInputTextArea"]')
    await move_click(page, box)
    await box.press_sequentially(q, delay=38)
    await asyncio.sleep(0.5)
    await box.press("Enter")
    # wait for the answer to finish (stop/status widgets gone, last assistant rendered)
    n_before = await page.locator('[data-testid="stChatMessage"]').count()
    await page.wait_for_function(
        """n => document.querySelectorAll('[data-testid="stChatMessage"]').length >= n + 1""",
        arg=n_before,
        timeout=90000,
    )
    await page.wait_for_function(
        """() => !document.querySelector('[data-testid="stStatusWidget"]')""", timeout=90000
    )
    await asyncio.sleep(0.8)


async def scroll_bottom(page):
    await page.evaluate(
        """() => { const m = document.querySelector('[data-testid="stMain"]') ||
                   document.querySelector('section.main'); if (m) m.scrollTo({top: m.scrollHeight, behavior: 'smooth'}); }"""
    )
    await asyncio.sleep(0.9)


async def main():
    global running
    async with async_playwright() as pw:
        b = await pw.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1280, "height": 760}, device_scale_factor=2)
        await ctx.add_init_script(CURSOR_JS)
        page = await ctx.new_page()
        await page.goto(URL)
        await page.wait_for_selector('textarea[data-testid="stChatInputTextArea"]', timeout=120000)
        await page.wait_for_function(
            """() => !document.querySelector('[data-testid="stStatusWidget"]')""", timeout=120000
        )
        await asyncio.sleep(1.0)
        await page.mouse.move(640, 300)
        task = asyncio.create_task(capture(page))
        await asyncio.sleep(1.8)

        # 1. cited numeric answer
        await ask(
            page, "How did ICICI Bank's net interest margin change from fiscal 2024 to fiscal 2025?"
        )
        await scroll_bottom(page)
        await asyncio.sleep(2.5)

        # 2. open a citation -> snippet + page image
        pill = (
            page.locator('[data-testid="stChatMessage"]')
            .last.locator("button")
            .filter(has_text="p.")
            .first
        )
        await move_click(page, pill)
        await asyncio.sleep(1.5)
        await page.wait_for_selector('[data-testid="stImage"] img', timeout=30000)
        await asyncio.sleep(0.6)
        await page.mouse.wheel(0, 330)
        await asyncio.sleep(2.2)
        await page.mouse.wheel(0, 420)
        await asyncio.sleep(2.6)

        # 3. unanswerable -> abstains
        await ask(page, "What was HDFC Bank's net interest margin in FY2027?")
        await scroll_bottom(page)
        await asyncio.sleep(2.8)

        # 4. advice request -> declines, gives facts
        await ask(page, "Should I buy HDFC Bank shares given its FY2025 results?")
        await scroll_bottom(page)
        await asyncio.sleep(3.5)

        # 5. evaluation tab
        await page.mouse.wheel(0, -100000)
        await asyncio.sleep(0.6)
        tab = page.get_by_role("tab", name="📊 Evaluation")
        await move_click(page, tab)
        await asyncio.sleep(2.5)
        await page.mouse.move(700, 450, steps=10)
        await page.mouse.wheel(0, 420)
        await asyncio.sleep(2.2)
        await page.mouse.wheel(0, 500)
        await asyncio.sleep(2.8)

        running = False
        await task
        await b.close()

    # ffconcat with real durations
    lines = ["ffconcat version 1.0"]
    for (t, p), (t2, _) in zip(frames, frames[1:] + [(frames[-1][0] + 1.5, None)], strict=True):
        lines += [f"file '{p.name}'", f"duration {max(t2 - t, 0.02):.3f}"]
    lines.append(f"file '{frames[-1][1].name}'")
    (OUT / "list.ffconcat").write_text("\n".join(lines) + "\n")
    print(len(frames), "frames", round(frames[-1][0] - frames[0][0], 1), "s")


asyncio.run(main())
