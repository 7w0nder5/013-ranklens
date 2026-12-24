"""Offline browser smoke tests. Install playwright and a Chromium browser first."""

import argparse
import json
import tempfile
from copy import deepcopy
from pathlib import Path

from playwright.sync_api import sync_playwright

from ranklens import compare, read_study
from ranklens.output import hit_changes, html

ROOT = Path(__file__).resolve().parents[1]


def check(browser, folder):
    errors, traffic = [], []
    page = browser.new_page(viewport={"width": 1400, "height": 980}, offline=True)
    page.set_default_timeout(4000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: traffic.append(r.url) if r.url.startswith("http") else None)
    study = read_study(ROOT / "examples" / "demo.json")
    report = compare(study, "keyword", "hybrid")
    path = folder / "report.html"

    def display(value):
        path.write_text(html(value), encoding="utf-8")
        page.goto(path.as_uri(), wait_until="load")

    display(report)
    assert page.locator("#report").is_visible()
    assert page.locator(".query-card").count() == 12
    assert page.get_by_text("命中丢失", exact=True).count() == 2
    assert page.get_by_text("新增命中", exact=True).count() == 2
    buttons = page.locator(".query-head")
    first = buttons.first.element_handle()
    buttons.first.click()
    buttons.nth(1).click()
    assert first.evaluate("node => node.isConnected")
    assert buttons.first.get_attribute("aria-expanded") == "false"
    assert page.locator(".rank-table").count() == 2
    buttons.nth(1).click()
    assert page.locator(".rank-table").count() == 0
    page.locator("#lost-only").check()
    assert page.locator(".query-card").count() == 2
    page.locator("#gained-only").check()
    assert page.locator(".query-card").count() == 4
    page.locator("#lost-only").uncheck()
    assert page.locator(".query-card").count() == 2
    assert "SDK-03" in page.locator("#row-list").inner_text()
    page.locator("#search").fill("OPS-04")
    assert page.locator(".query-card").count() == 1
    with page.expect_download() as changes:
        page.locator("#download-changes").click()
    assert json.loads(changes.value.path().read_bytes()) == hit_changes(report)
    page.locator("#gained-only").uncheck()
    page.locator("#search").fill("OPS-03")
    assert page.locator(".query-card").count() == 1
    page.locator(".query-head").click()
    assert page.locator(".rank-table").count() == 2
    assert page.locator(".grade.unknown").count() == 3
    page.locator("#search").fill("")
    page.locator("#language").click()
    assert page.locator("html").get_attribute("lang") == "en"
    page.locator(".slice-button").first.click()
    assert page.locator(".query-card").count() == 4
    page.locator(".slice-button").first.click()
    assert page.locator(".query-card").count() == 12
    with page.expect_download() as d:
        page.locator("#download").click()
    assert json.loads(d.value.path().read_bytes()) == report
    for width in (320, 390, 768, 1024, 1440):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    for key, bad in (("gate", "false"), ("summary", -1), ("rows", 0.5)):
        for missing in (True, False):
            invalid = deepcopy(report)
            block = invalid[key] if key != "rows" else invalid["rows"][0]
            field = "require_judged" if key == "gate" else "unjudged"
            if missing:
                del block[field]
            else:
                block[field] = bad
            display(invalid)
            assert page.locator("#message").is_visible()
            assert page.locator("#download").is_disabled()
            assert page.locator("#download-changes").is_disabled()
    attack = "</script><img src=x onerror=window.pwned=1>"
    study["queries"][0]["text"] = attack
    study["queries"][0]["slice"] = "__proto__"
    study["queries"][0]["runs"]["hybrid"] = ["constructor", "__proto__"]
    display(compare(study, "keyword", "hybrid"))
    assert attack in page.locator("#row-list").inner_text()
    assert page.evaluate("window.pwned === undefined")
    assert not errors and not traffic, (errors, traffic)
    print(
        "PASS: offline, filters, ranking, translation, JSON, five widths, six malformed reports, injection"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--channel")
    choice.add_argument("--edge", type=Path, help="Absolute path to an installed Microsoft Edge executable")
    options = parser.parse_args()
    if options.edge and (not options.edge.is_absolute() or not options.edge.is_file()):
        parser.error("--edge must name an installed executable")
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(headless=True, channel=options.channel, executable_path=options.edge)
        try:
            check(browser, Path(tmp))
        finally:
            browser.close()
