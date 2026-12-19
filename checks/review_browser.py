"""Verify the two generated private packets. Only ephemeral test clicks are used."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from ranklens import read_study
from ranklens.contract import fingerprint


def check(browser, folder, name, study_name, size):
    page = browser.new_page(offline=True, viewport={"width": 390, "height": 820})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(4000)
    page.goto((folder / f"{name}-review.html").resolve().as_uri())
    expect(page.locator("#workspace")).to_be_visible()
    data = json.loads(page.locator("#review-data").text_content())
    study = read_study(folder / study_name)
    queue = json.loads((folder / f"{name}-queue.json").read_bytes())
    assert data["sha256"] == queue["sha256"] == fingerprint(study)
    expected = {
        (row["id"], doc)
        for row in study["queries"]
        for system in ("BM25", "WidePool")
        for doc in row["runs"][system][:10]
        if doc not in row["grades"]
    }
    assert len(expected) == size == len(data["items"]) == len(data["trace"])
    assert data["items"] == queue["items"]
    assert expected == {(i["query"], i["document"]) for i in data["items"]}
    assert all(i["grade"] is None for i in data["items"])
    assert "runs" not in data and "baseline" not in data
    page.locator("summary").click()
    expect(page.locator("#trace")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#quick button").last.click()
    expect(page.locator("#judged")).to_have_text("已判定 1 项")
    with page.expect_download() as action:
        page.locator("#export").click()
    saved = json.loads(action.value.path().read_bytes())
    assert saved == {
        "sha256": data["sha256"],
        "items": [{**data["items"][0], "grade": data["max_grade"]}],
    }
    page.reload()
    expect(page.locator("#judged")).to_have_text("已判定 0 项")

    def upload(review):
        page.locator("#import-file").set_input_files(
            {
                "name": "test.json",
                "mimeType": "application/json",
                "buffer": json.dumps(review).encode(),
            }
        )

    upload(saved)
    expect(page.locator("#judged")).to_have_text("已判定 1 项")
    expect(page.locator("#position")).to_have_text(f"第 2 / {size} 项")
    upload({**saved, "sha256": "stale"})
    expect(page.locator("#status")).to_contain_text("指纹")
    upload({**saved, "items": 2 * saved["items"]})
    expect(page.locator("#status")).to_contain_text("重复")
    upload({**saved, "items": []})
    expect(page.locator("#status")).to_contain_text("覆盖")
    page.locator("#previous").click()
    page.locator("#clear").click()
    expect(page.locator("#judged")).to_have_text("已判定 0 项")
    template = (Path(__file__).resolve().parents[1] / "experiments" / "review.html").read_text(
        encoding="utf8"
    )
    for invalid in (0, 5, 1.5, True):
        bad = {
            **data,
            "max_grade": invalid,
            "items": [],
            "queries": {},
            "documents": {},
            "trace": [],
        }
        page.set_content(template.replace("__REVIEW_DATA__", json.dumps(bad)))
        expect(page.locator("#fatal")).to_be_visible()
        expect(page.locator("#fatal-detail")).to_contain_text("max_grade")
        expect(page.locator("#workspace")).to_be_hidden()
    assert not errors, errors
    page.close()
    print(f"{name}: {size} exact pairs, source trace, progress, stale/duplicate rejection, undo OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--channel")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True)
        try:
            check(browser, args.folder, "scifact", "SciFact-study.json", 3798)
            check(browser, args.folder, "nfcorpus", "NFCorpus-source-study.json", 3172)
        finally:
            browser.close()
