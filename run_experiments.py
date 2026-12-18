"""Runs the v2 experiment plan one job at a time. Finished runs are not
repeated: their saved log is shown instead, so this is safe to re-run."""
import os, subprocess, sys

PLAN = ([("full", s, 8, "outputs_v2") for s in (42, 43, 44)] +
        [("v1", s, 8, "outputs_v2") for s in (42, 43, 44)] +
        [("v1", 42, 30, "outputs_v1_30ep")] +
        [(f"no_{p}", 42, 8, "outputs_v2") for p in ("clahe", "lora", "cross", "distill")])

for variant, seed, epochs, out in PLAN:
    tag = f"{out}/{variant}_s{seed}"
    if os.path.exists(tag + ".json"):
        print("(saved run)", end=" ")
    else:
        os.makedirs(out, exist_ok=True)
        with open(tag + ".log", "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, "-W", "ignore", "dinov2_cnn_v2.py", "--variant", variant,
                                   "--seed", str(seed), "--epochs", str(epochs), "--out_dir", out],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            sys.exit(f"{tag} failed, see {tag}.log")
    print(open(tag + ".log", encoding="utf-8").read(), flush=True)
