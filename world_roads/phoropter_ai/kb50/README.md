# The generation test on your PC (RTX 4060)

Eight AIs learn refraction on a simulated Topcon KB-50S for 7 days, in generations. The rules are in `DESIGN.md`.
It works in the background: busy at most 80% of the time, at low priority, so you can keep using the PC.

## 1. Install (once, about 15 minutes)

1. **Python**: install Python 3.12 from python.org. On the first installer screen tick **"Add python.exe to PATH"**.
2. **NVIDIA driver**: make sure it is reasonably recent (GeForce Experience or nvidia.com).
3. Open **PowerShell** (Start menu → type PowerShell) and run:

   ```
   py -m pip install --upgrade pip
   py -m pip install numpy psutil
   ```

4. **PyTorch with CUDA**: go to pytorch.org → *Get Started*, choose *Stable, Windows, Pip, Python, CUDA* (the
   newest CUDA listed) and run the command it shows, with `py -m pip` in place of `pip3`. It looks like:

   ```
   py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

5. Unzip `kb50.zip` somewhere with a few GB free, for example `C:\kb50`.

## 2. Benchmark (3 minutes)

```
cd C:\kb50
py bench.py
```

It prints your GPU, CPU and memory, checks the simulation, and measures how fast the exams run. **Send me the
printout**: I'll confirm the settings (or adjust them) before the 7 days start. If it says "GPU: none found",
PyTorch was installed without CUDA: redo step 4.

## 3. The 7-day run

Double-click **`start_7_days.bat`** (or, in PowerShell in that folder: `py pbt.py`).

* Leave the window open (minimise it). Closing it stops the run; starting it again **resumes** where it left off
  (it saves every 10 minutes and at every generation).
* It keeps the PC from sleeping while it runs (the screen can still turn off). If it's a laptop, keep it plugged in.
* **Pause Windows Update for a week** (Settings → Windows Update → Pause updates), so a forced restart doesn't stop
  it. If the PC does restart, just start it again.
* Everything goes in `runs_kb50\`. `status.txt` shows each generation (every 6 hours): every AI's score on the
  same 2,000 test patients, which ones were replaced by copies of which, and what they've learned to use.
* To make it lighter on the PC: `py pbt.py --duty 0.6` (busy 60% of the time). To stop for good: close the window.

## 4. At the end

Zip the `runs_kb50` folder and send it (it will be a few hundred MB). From it: the family tree, each AI's
exam of the same patient at every generation, the best AI against the textbook examiner on the same patients, and
the film.

## Files

| File | What it is |
|---|---|
| `sim.py` | the KB-50S exam simulation (patients, optics, the keys, the answers), on the GPU |
| `pbt.py` | the generation test: 8 AIs, PPO, a generation every 6 hours |
| `borish.py` | the textbook (Borish) examiner on the same keys, for the comparison |
| `bench.py` | the benchmark |
| `check.py` | checks the simulation against the earlier models (needs the full project) |
| `DESIGN.md` | the rules of the exam and of the test |
