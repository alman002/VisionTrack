"""Open the running local app in Chromium, exercise it and capture generated footage only."""

from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main() -> None:
    out = Path("artifacts/browser")
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chromium", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1030}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(30000)
        page.goto("http://127.0.0.1:8501/")

        def button(name: str):
            return page.get_by_role("button", name=name, exact=True)

        def capture(name: str):
            page.wait_for_timeout(600)
            page.screenshot(path=out / f"{name}.png")

        try:
            button("Run demo").wait_for()
            capture("empty")
            button("Run demo").click()
            player = page.locator("video")
            player.wait_for()
            page.wait_for_function("document.querySelector('video')?.readyState >= 2")
            player.evaluate("v => {v.muted = true; return v.play()}")
            page.wait_for_function("document.querySelector('video')?.currentTime > 0.4")
            player.evaluate("v => {v.pause(); v.currentTime=1.55}")
            print(
                "Playback:",
                player.evaluate("v => [v.videoWidth, v.videoHeight, v.duration, v.currentTime]"),
            )
            capture("dashboard")
            page.set_viewport_size({"width": 390, "height": 844})
            capture("mobile")
            page.set_viewport_size({"width": 1440, "height": 1030})
            for name in ("CSV", "JSON", "MP4"):
                with page.expect_download() as download:
                    button(name).click()
                item = download.value
                print(item.suggested_filename, item.path().stat().st_size)
                assert item.path().stat().st_size > 0
            page.get_by_text("Compare", exact=True).click()
            slider = page.get_by_role("slider").first
            slider.press("ArrowRight")
            expect(page.get_by_text("Frame 1 ", exact=False).first).to_be_visible()
            capture("compare")
            page.get_by_role("tab", name="Analytics").click()
            capture("analytics")
            page.get_by_role("tab", name="Model evaluation").click()
            capture("evaluation")
            page.get_by_role("tab", name="Inspection").click()
            button("Settings").click()
            page.get_by_text("Challenging", exact=True).click()
            button("Apply and reprocess").click()
            page.get_by_text("Challenging demo", exact=False).first.wait_for()
            capture("challenging")
            button("Reset").click()
            player.wait_for(state="detached")
            sample = Path("artifacts/demo/source.mp4")
            if sample.exists():
                button("Upload").click()
                page.locator('input[type="file"]').set_input_files(sample)
                button("Analyze clip").click()
                player.wait_for()
                page.get_by_text("source.mp4", exact=False).first.wait_for()
                page.wait_for_function("document.querySelector('video')?.readyState >= 2")
                capture("uploaded")
            assert not errors, errors
            print("Browser smoke passed.")
        except Exception:
            capture("error")
            print(page.locator("body").inner_text()[:1800], errors)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
