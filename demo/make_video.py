"""Render demo/out/demo.mp4 and a short README GIF (copied to demo/media/) from the recorded replays.

Frames come from Kaggle's replay viewer in headless Chromium (Playwright): the replay is
paused and stepped turn by turn, so every frame is an exact game state. Title cards sit
between the games. Needs: playwright (with Chromium) and ffmpeg on PATH.

    python demo/make_video.py            # after record_replay.py / make_index.py
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "out"
FPS, STRIDE, W, H = 30, 2, 1280, 720  # 720 turns / 2 = 360 frames = 12 s per game

CLIPS = [
    ("hybrid_ql_vs_team", "1 · Hybrid RL vs the heuristic",
     "Q-learning decides only <b>when to sell</b>; the heuristic does the rest.",
     "Across the held-out test seeds: <b>+231 coins</b> on average vs the heuristic [95% CI +85, +405].<br>"
     "A fixed rule, <i>sell everything</i>, does a little better: +332."),
    ("standalone_ddqn_vs_team", "2 · Standalone RL vs the heuristic",
     "DDQN runs the <b>whole farm</b> by picking a daily goal.",
     "Standalone learners lose by <b>150,000–170,000 coins</b> on average.<br>"
     "Fixed goals (e.g. always HOLD) lose about as much: the simple executor is the bottleneck."),
    ("team_vs_dsm", "3 · The heuristic vs DSM (3rd place on Kaggle)",
     "A published top agent: buys all land early and keeps investing.",
     "Every variant we tried still loses to DSM and Farmcore by <b>~30,000 coins</b>.<br>"
     "Selling better cannot close a gap that comes from expanding the farm."),
]

CSS = """<style>body{margin:0;width:1280px;height:720px;display:flex;align-items:center;justify-content:center;
background:#18261F;color:#F5F2E9;font-family:Inter,Segoe UI,system-ui,sans-serif}
.c{max-width:1040px;padding:0 60px} .k{color:#E39A4C;font-weight:600;letter-spacing:.08em;text-transform:uppercase;font-size:20px}
h1{font-size:52px;line-height:1.12;margin:14px 0 22px} p{font-size:28px;line-height:1.45;margin:0 0 16px;color:#dcd6c6}
b{color:#fff} .s{display:flex;gap:28px;margin:26px 0} .s div{flex:1;background:#22352b;border-radius:14px;padding:18px 22px}
.s span{display:block;font-size:20px;color:#b9b2a0} .s strong{font-size:44px} .w{color:#E39A4C}</style>"""


def card(page, html, frames_dir, n, seconds):
    page.set_content(CSS + f'<div class="c">{html}</div>')
    page.wait_for_timeout(150)
    shot = frames_dir / f"{n:05d}.png"
    page.screenshot(path=str(shot))
    for i in range(1, int(seconds * FPS)):
        shutil.copy(shot, frames_dir / f"{n + i:05d}.png")
    return n + int(seconds * FPS)


def score_card(stem, title, verdict):
    r = json.loads((OUT / f"{stem}.log").read_text(encoding="utf-8").strip().splitlines()[-1])
    (a, b), (x, y) = r["players"], r["final_banks"]
    cells = "".join(f'<div><span>{n}</span><strong class="{"w" if v == max(x, y) else ""}">{v:,}</strong></div>'
                    for n, v in ((a, x), (b, y)))
    return f'<div class="k">{title} · final banks, this game</div><div class="s">{cells}</div><p>{verdict}</p>'


def main():
    tmp = Path(tempfile.mkdtemp(prefix="kagg_video_"))
    frames = tmp / "frames"
    frames.mkdir()
    n = 0
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception:  # bundled Chromium missing: use the installed Chrome
            browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": W, "height": H})
        n = card(page, '<div class="k">Kaggriculture · Kaggle game environment</div>'
                       '<h1>Can reinforcement learning beat a carefully designed heuristic farmer?</h1>'
                       '<p>Two farms, one shared market, 30 days, 720 turns. Real games from our agents, '
                       'shown in Kaggle\'s own replay viewer.</p>', frames, n, 4)
        for stem, title, setup, verdict in CLIPS:
            n = card(page, f'<div class="k">{title.split(" · ")[0]}</div><h1>{title.split(" · ")[1]}</h1><p>{setup}</p>',
                     frames, n, 3)
            page.goto((OUT / f"{stem}.html").as_uri())
            page.wait_for_selector(".kaggriculture-container", timeout=60000)
            page.wait_for_timeout(1500)
            pause = page.locator('button[aria-label="Pause"]')
            if pause.count():
                pause.first.click()
            for step in list(range(0, 720, STRIDE)) + [719] * FPS:  # hold the last turn for 1 s
                page.evaluate("""s => {const i=document.querySelector('input[type=range]');
                    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(i,String(s));
                    i.dispatchEvent(new Event('input',{bubbles:true}));
                    i.dispatchEvent(new Event('change',{bubbles:true}));
                    return new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}""", step)
                page.screenshot(path=str(frames / f"{n:05d}.png"))
                n += 1
            n = card(page, score_card(stem, title.split(" · ")[1], verdict), frames, n, 5)
        n = card(page, '<div class="k">Answer</div><h1>Not yet: RL helps only as a small layer on top of the heuristic.</h1>'
                       '<p>Hybrid selling learners gain a few hundred coins, but none beat a simple fixed rule, '
                       'and the published top agents win by expanding the farm, not by selling better.</p>',
                 frames, n, 5)
        browser.close()

    mp4 = OUT / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow",
                    "-movflags", "+faststart", str(mp4)], check=True)
    # README GIF: the first game only, sped up, small.
    gif = OUT / "demo_hybrid_vs_heuristic.gif"
    start, length = 4 + 3, 12 + 1
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(length), "-i", str(mp4),
                    "-vf", "setpts=0.5*PTS,fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                    str(gif)], check=True)
    shutil.rmtree(tmp)
    print("wrote", mp4, f"{mp4.stat().st_size/1e6:.1f} MB;", gif, f"{gif.stat().st_size/1e6:.1f} MB; frames", n)


if __name__ == "__main__":
    main()
