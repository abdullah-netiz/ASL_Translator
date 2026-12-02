# Exhibition video

A silent, looping video of about 80 seconds for the project stand. The title scenes are already made
(`out/intro.mp4`, `out/how.mp4`, `out/word.mp4`, `out/sentence.mp4`, `out/outro.mp4`). You only record two
screen captures of the app and run one command to join everything.

## Why about 80 seconds, with no voice

People walking past an exhibition stand watch for 10 to 30 seconds and usually cannot hear the sound. So:

- every part must make sense **without sound**: the app already shows the English text on screen;
- the **real demo appears within 20 seconds**, so most visitors see it;
- it **loops seamlessly**: the outro fades to the same plain paper that the intro starts on.

## The script

| Time | Clip | What is on screen | Source |
|---|---|---|---|
| 0:00 to 0:08 | Intro | Hand skeleton draws itself and changes handshapes (5, A, L, V, I love you); title "Sign to English" | made: `out/intro.mp4` |
| 0:08 to 0:18 | How it works | Camera, Landmarks, Sign model, Words, Qwen 2.5, English, drawn one by one | made: `out/how.mp4` |
| 0:18 to 0:21 | Card | "01 Word mode: one sign in, one English word out" | made: `out/word.mp4` |
| 0:21 to 0:41 | **Word demo** | App in **Word** mode. Sign 4 words, pausing after each so the word appears: **HELLO**, **THANK YOU**, **WATER**, **SCHOOL** (about 5 s each) | **you record** |
| 0:41 to 0:45 | Card | "02 Sentence mode: signs in ASL order become a natural English sentence" | made: `out/sentence.mp4` |
| 0:45 to 1:15 | **Sentence demo** | App in **Sentence** mode. 3 sentences, lowering hands after each one so it is translated: **TOMORROW ME GO SCHOOL** ("I will go to school tomorrow."), **YOU NAME WHAT** ("What is your name?"), **ME WANT DRINK WATER** ("I want to drink water.") | **you record** |
| 1:15 to 1:23 | Outro | 2,304 signs · 89% on everyday signs by people it never saw · 15 fps live in a browser | made: `out/outro.mp4` |

All the signs above are in the demo vocabulary. You can swap in others from the
"Supported signs" list in the app.

## 1. Record the two demo clips

Record the **screen of the app**, not a phone filming the monitor.

1. Start the server, open `http://localhost:8000` in Chrome and press **F11** for full screen. Keep the browser
   zoom at 100%.
2. Set up for clean recognition: plain background, light on the face and hands, a dark plain top, head to waist in view.
3. Start the screen recorder:
   - **On this PC (Ubuntu):** press **Ctrl + Shift + Alt + R** to start, and the same keys to stop. Or press
     **Print Screen**, choose the video camera icon, then "Screen". The file goes to `~/Videos/Screencasts/`.
   - **On Windows:** Win + Alt + R (Xbox Game Bar), or OBS Studio.
4. Record **Word mode** first, then **Sentence mode**, as separate recordings. Do 3 or 4 takes of each and keep the
   best. Choosing the best take is normal. Never edit the translated text afterwards: visitors may ask to try it live.

Cut each recording down to just the signing (from a second before the first sign to a second after the last result):

```bash
ffmpeg -ss 00:00:03 -to 00:00:24 -i ~/Videos/Screencasts/word.webm  -c:v libx264 -crf 18 video/clips/word_demo.mp4
ffmpeg -ss 00:00:02 -to 00:00:33 -i ~/Videos/Screencasts/sent.webm  -c:v libx264 -crf 18 video/clips/sentence_demo.mp4
```

(`-ss` is the start time and `-to` the end time. Watch the recording once to find them.
`ffmpeg` is installed in `~/.local/bin`.)

## 2. Join everything (one command)

```bash
python video/assemble.py video/clips/word_demo.mp4 video/clips/sentence_demo.mp4
# optional quiet music (royalty-free, e.g. from the YouTube Audio Library):
python video/assemble.py video/clips/word_demo.mp4 video/clips/sentence_demo.mp4 --music calm.mp3
```

Result: `video/out/exhibition.mp4`, 1920×1080, 30 fps, H.264. Clips of any size or frame rate are fitted onto the
paper background, and each recording fades in and out.

**Prefer a normal editor?** Use CapCut, DaVinci Resolve or Kdenlive (`sudo apt install kdenlive`). Put the seven
clips in the order of the table above on one track, add 0.3 s cross-dissolves between them, and export as MP4 (H.264)
at 1080p.

## 3. Play it on a loop at the stand

- **TV with a USB stick:** copy `exhibition.mp4` to the stick. In the TV's media player, set Repeat to "All" or "One".
  The file uses H.264 High@4.1, which almost every TV supports.
- **Laptop:** `vlc --loop --fullscreen --no-video-title-show video/out/exhibition.mp4`. Set the screen
  to never sleep while it plays.
- Keep the live app running on a second screen if you can, so visitors can try it after watching.

## Changing the title scenes

The scenes are an HTML page, so the text is easy to edit. To add team names or a university name to the outro,
or to change any text, edit `video/scenes.html`, preview it in a browser
(`video/scenes.html?scene=outro&play`), then re-render:

```bash
python video/render.py            # all scenes, about 4 minutes
python video/render.py outro      # only one
python video/render.py --still outro 5   # a single PNG frame to check layout
```

The scene timings are in the `dur:` values in `scenes.html`.
