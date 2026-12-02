"""Join the title scenes and your screen recordings into one looping exhibition video.

usage:
  python video/assemble.py video/clips/word_demo.mp4 video/clips/sentence_demo.mp4
  python video/assemble.py WORD_CLIP SENTENCE_CLIP --music song.mp3 --out video/out/exhibition.mp4

Order: intro -> how it works -> "01 Word mode" -> WORD_CLIP -> "02 Sentence mode" -> SENTENCE_CLIP -> outro.
Your clips may be any size or frame rate: they are scaled to fit 1920x1080 on the paper background, at 30 fps.
The outro ends on the same plain paper frame the intro starts on, so the video loops without a visible jump.
Run video/render.py first so video/out/{intro,how,word,sentence,outro}.mp4 exist.
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = "0xE8DFCD"   # the paper colour as it appears in the rendered scenes (base colour plus grain)


def duration(ff, path):
    """Length in seconds, read from ffmpeg's own header dump (works without ffprobe)."""
    err = subprocess.run([ff, "-i", str(path)], capture_output=True, text=True).stderr
    h, m, sec = err.split("Duration: ")[1].split(",")[0].split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("word_clip"); ap.add_argument("sentence_clip")
    ap.add_argument("--music", help="optional background music; looped/trimmed to the video and faded at both ends")
    ap.add_argument("--out", default=str(HERE / "out" / "exhibition.mp4"))
    a = ap.parse_args()
    ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or shutil.which(str(Path.home() / ".local/bin/ffmpeg")) or sys.exit("ffmpeg not found (set FFMPEG=/path/to/ffmpeg)")
    o = HERE / "out"
    parts = [o / "intro.mp4", o / "how.mp4", o / "word.mp4", Path(a.word_clip), o / "sentence.mp4", Path(a.sentence_clip), o / "outro.mp4"]
    for p in parts:
        if not p.exists(): sys.exit(f"missing {p} (run video/render.py for the title scenes)")

    cmd = [ff, "-y", "-loglevel", "error"]
    for p in parts: cmd += ["-i", str(p)]
    fit = (f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color={PAPER},"
           "fps=30,setsar=1,scale=out_range=tv,format=yuv420p")
    # short fades in and out on the recordings so they blend with the title cards
    chains = []
    for i, p in enumerate(parts):
        extra = ""
        if p.parent != o:
            d = duration(ff, p)
            extra = f",fade=t=in:st=0:d=0.4:color={PAPER},fade=t=out:st={max(0, d - 0.4):.2f}:d=0.4:color={PAPER}"
        chains.append(f"[{i}:v]{fit}{extra}[v{i}]")
    graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[v]"
    cmd += ["-filter_complex", graph, "-map", "[v]", "-color_range", "tv", "-c:v", "libx264", "-profile:v", "high", "-level", "4.1", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    tmp = Path(a.out).with_suffix(".noaudio.mp4") if a.music else Path(a.out)
    subprocess.run(cmd + [str(tmp)], check=True)

    if a.music:
        dur = duration(ff, tmp)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-stream_loop", "-1", "-i", a.music,
                        "-filter_complex", f"[1:a]atrim=0:{dur:.2f},afade=t=in:d=1.5,afade=t=out:st={dur - 2:.2f}:d=2,volume=0.6[a]",
                        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", a.out], check=True)
        tmp.unlink()
    print("saved", a.out)


if __name__ == "__main__":
    main()
