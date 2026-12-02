"""Render the exhibition title scenes (video/scenes.html) to 1080p MP4 files, frame by frame.

usage:
  python video/render.py                      # all scenes -> video/out/<scene>.mp4
  python video/render.py intro outro          # only these
  python video/render.py --still intro 3.5    # one PNG frame, for checking a layout

Needs google-chrome and ffmpeg (set FFMPEG=/path/to/ffmpeg if it is not on PATH) and the `websockets` package.
Frames are stepped by time, not recorded in real time, so the output is smooth even on a busy PC.
"""
import asyncio, base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FPS = 30
PORT = 9334


def ffmpeg_bin():
    f = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or shutil.which(str(Path.home() / ".local/bin/ffmpeg"))
    if not f:
        sys.exit("ffmpeg not found: install it (sudo apt install ffmpeg) or set FFMPEG=/path/to/ffmpeg")
    return f


async def main(args):
    still = args[:1] == ["--still"]
    prof = tempfile.mkdtemp(prefix="render-chrome-")
    chrome = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=1",
                               "--window-size=1920,1080", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception:
                time.sleep(0.2)
        ws_url = [t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"]
        async with websockets.connect(ws_url, max_size=100_000_000) as ws:
            n = 0

            async def cmd(method, **params):
                nonlocal n; n += 1; my = n
                await ws.send(json.dumps({"id": my, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("id") == my:
                        if "error" in m: raise RuntimeError(f"{method}: {m['error']}")
                        return m.get("result", {})

            async def js(expr):
                r = await cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
                if "exceptionDetails" in r: raise RuntimeError(r["exceptionDetails"])
                return r.get("result", {}).get("value")

            await cmd("Emulation.setDeviceMetricsOverride", width=1920, height=1080, deviceScaleFactor=1, mobile=False)
            await cmd("Page.navigate", url=(HERE / "scenes.html").as_uri())
            for _ in range(100):
                if await js("document.readyState === 'complete' && !!window.SCENES"): break
                await asyncio.sleep(0.1)
            await js("document.fonts.ready.then(() => true)")
            scenes = await js("window.SCENES")

            async def frame(name, t, fmt="jpeg"):
                await js(f"render({json.dumps(name)}, {t})")
                shot = await cmd("Page.captureScreenshot", format=fmt, **({"quality": 95} if fmt == "jpeg" else {}))
                return base64.b64decode(shot["data"])

            OUT.mkdir(exist_ok=True)
            if still:
                name, t = args[1], float(args[2])
                await js(f"show({json.dumps(name)})")
                p = OUT / f"{name}_{t:.1f}.png"; p.write_bytes(await frame(name, t, "png")); print("saved", p); return

            for name in (args or list(scenes)):
                dur, dst = scenes[name], OUT / f"{name}.mp4"
                await js(f"show({json.dumps(name)})")
                ff = subprocess.Popen([ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg",
                                       "-i", "-", "-vf", "scale=out_range=tv,format=yuv420p", "-color_range", "tv", "-c:v", "libx264", "-profile:v", "high", "-level", "4.1", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                                       "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
                frames = round(dur * FPS)
                for i in range(frames):
                    ff.stdin.write(await frame(name, i / FPS))
                ff.stdin.close(); ff.wait()
                print(f"{dst}  {dur:.1f}s  {frames} frames")
    finally:
        chrome.terminate()
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
