# 1-minute demo: "the sim dog follows me" (for a screen recording)

**Setup (before recording):** laptop on a table at about chest height, 3–4 m of free floor in front, good light, plain background. Run:

```powershell
.\.venv-win\Scripts\Activate.ps1
python apps/run_pipeline.py --source webcam --robot sim2d --record experiments/demo_video
```

Start a screen recording (Windows: `Win + Alt + R` with Xbox Game Bar, or OBS).

| Time | You do | Viewers see |
|---|---|---|
| 0:00–0:05 | Stand 2 m in front of the camera, facing it | Webcam: your box (grey). Sim: dog in IDLE |
| 0:05–0:10 | Raise your **index finger** and hold ~1 s | Your box turns green (locked); state STOPPED |
| 0:10–0:15 | **Thumb up**, hold ~1 s | State FOLLOW; the sim dog walks up behind you |
| 0:15–0:25 | Walk slowly backwards and sideways (stay in view) | The dog follows you in the sim, 1.2 m behind |
| 0:25–0:30 | Stretch your **left arm out** sideways, hold | Mode → side_left; the dog moves to your left |
| 0:30–0:35 | Stretch your **right arm out** | Mode → side_right; the dog swaps sides |
| 0:35–0:40 | Walk closer to the camera | The dog **holds** when you're within 0.75 m |
| 0:40–0:45 | **Open palm**, hold briefly | State STOPPED: everything halts at once |
| 0:45–0:52 | Step out of the camera view for 3 s, come back | LOST → the dog turns to look → FOLLOW again (thumb up if it stopped) |
| 0:52–0:60 | **Fist** (sit), then **victory** (stand) | SITTING, then IDLE |

If a gesture doesn't fire, use the keys: L lock, F follow, SPACE stop, 4 / 5 side, S sit, T stand.
Afterwards `python apps/replay.py experiments/demo_video` replays it without you standing there.
