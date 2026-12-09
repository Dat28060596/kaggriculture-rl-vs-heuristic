"""Screen-record one replay playing in Kaggle's viewer at normal (1x) speed and save it as MP4.

    python demo/record_playback.py hybrid_ql_vs_team        # -> demo/out/hybrid_ql_vs_team_1x.mp4

Needs playwright and ffmpeg. A full 720-turn game takes about 4-5 minutes, in real time.
"""
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "out"
W, H = 1280, 720


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "hybrid_ql_vs_team"
    tmp = Path(tempfile.mkdtemp(prefix="kagg_rec_"))
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception:
            browser = pw.chromium.launch(channel="chrome")
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(tmp),
                                  record_video_size={"width": W, "height": H})
        page = ctx.new_page()
        t_open = time.monotonic()
        page.goto((OUT / f"{stem}.html").as_uri())
        page.wait_for_selector(".kaggriculture-container", timeout=120000)
        page.wait_for_timeout(2000)
        page.locator('button[aria-label="Pause"]').first.click()
        page.wait_for_selector('button[aria-label="Play"]')
        page.evaluate("""() => {const i=document.querySelector('input[type=range]');  // back to turn 0
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(i,'0');
            i.dispatchEvent(new Event('input',{bubbles:true})); i.dispatchEvent(new Event('change',{bubbles:true}));}""")
        page.wait_for_timeout(1500)  # show turn 0 briefly
        start = time.monotonic() - t_open - 1.0
        page.locator('button[aria-label="Play"]').first.click()
        page.wait_for_function("document.querySelector('input[type=range]').value == '719'", timeout=900000, polling=500)
        page.wait_for_timeout(4000)  # hold the final banks
        video = page.video.path()
        ctx.close()
        browser.close()
    mp4 = OUT / f"{stem}_1x.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(start, 0):.2f}", "-i", str(video),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow", "-r", "30",
                    "-movflags", "+faststart", str(mp4)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", mp4, f"{mp4.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
