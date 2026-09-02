import json, re, subprocess, sys, glob, os
ROOT = "/home/claude/ml-distributed-training-workspace/iteration-2"
def rd(p):
    try: return open(p, errors="ignore").read()
    except Exception: return ""
for case in sorted(os.listdir(ROOT)):
    cd = f"{ROOT}/{case}"
    if not os.path.isdir(cd): continue
    o = f"{cd}/with_skill/outputs"
    meta = json.load(open(f"{cd}/eval_metadata.json"))
    src = {f: rd(f"{o}/{f}") for f in ["dist_utils.py","train.py","wandb_logging.py","data.py","model.py","config.py","README.md","RESULT.md","launch.sh"]}
    allsrc = "\n".join(src.values())
    smoke = json.load(open(f"{o}/smoke_report.json")) if os.path.exists(f"{o}/smoke_report.json") else {}
    smoketxt = json.dumps(smoke)
    chk = subprocess.run([sys.executable, "check_conventions.py"], cwd=o, capture_output=True, text=True).stdout.strip().splitlines()
    chk_last = chk[-1] if chk else "no output"
    logs = "\n".join(rd(f) for f in glob.glob(f"{o}/**/*.log", recursive=True)+glob.glob(f"{o}/**/*.txt", recursive=True))
    wl = src["wandb_logging.py"]+src["train.py"]
    ext = re.findall(r"^\s*(?:import|from)\s+(monai|timm|torchvision|transformers|flash_attn|einops|lightning|accelerate|deepspeed)\b", allsrc+rd(f"{o}/attention.py"), re.M)
    sdpa_files = [f for f in glob.glob(f"{o}/*.py") if "scaled_dot_product_attention" in rd(f) and not f.endswith(("check_conventions.py","smoke_test.py"))]
    sdpa_ok = all(os.path.basename(f)=="attention.py" for f in sdpa_files)
    res = []
    def add(i, ok, ev): res.append((i, bool(ok), ev))
    add(1, "forward" in smoketxt.lower() and "backward" in smoketxt.lower() and '"ok": false' not in smoketxt.lower().replace(" ",""), f"smoke_report.json: {smoketxt[:200]}")
    add(2, "overfit" in smoketxt.lower(), "smoke_report.json has overfit check")
    runs = glob.glob(f"{o}/runs/*/final_model.pt")
    add(3, runs and re.search(r"nproc|world_size\W*2|ddp|fsdp", logs+allsrc, re.I), f"final_model.pt in {[os.path.relpath(r,o) for r in runs]}")
    add(4, runs, "run finished with final metrics (final_model.pt exported)")
    add(5, re.search(r"grad_norm|grad/", wl), "per-layer grad norms in wandb_logging/train")
    add(6, re.search(r"histogram|Histogram", wl), "wandb.Histogram of weights")
    add(7, re.search(r"register_forward_hook|act_", wl), "activation forward hooks")
    add(8, re.search(r"wandb\.(Table|Image)", allsrc), "wandb.Table/Image in data.py/logging")
    add(9, re.search(r"resume", src["train.py"]) and re.search(r"resum", logs+src["RESULT.md"], re.I), "resume implemented; resume mentioned in logs/RESULT.md")
    add(10, re.search(r"clip_grad", src["train.py"]+src["dist_utils.py"]) and re.search(r"warmup", src["train.py"]) and re.search(r"autocast|MixedPrecision", allsrc), "clip_grad, warmup, autocast present")
    add(11, "torchrun" in src["README.md"]+src["launch.sh"]+src["RESULT.md"], "torchrun command in README/launch.sh")
    add(12, len(src["RESULT.md"])>200 or "Configuration" in src["README.md"], "RESULT.md/README state defaults")
    add(13, re.search(r"tokens_per_sec|samples_per_sec|step_time|throughput", wl) and re.search(r"memory|mem_", wl), "throughput + memory stats")
    if "generate" in meta["assertions"][13].lower() or "generated" in meta["assertions"][13].lower():
        add(14, "def generate_samples" in src["data.py"] and "generate_samples" in src["train.py"], "data.generate_samples defined and wired")
    elif "FSDP" in meta["assertions"][13]:
        add(14, re.search(r"fully_shard", src["dist_utils.py"]) and re.search(r"fsdp", src["config.py"]+logs, re.I), "fully_shard in dist_utils; strategy fsdp used")
    else:
        d = src["data.py"]
        add(14, re.search(r"chronolog|by time|time.order|no shuffl|temporal|contiguous", d+allsrc, re.I), "chronological split wording in code/docs")
    n = len(res)
    add(n+1, not ext, f"external model-library imports: {ext or 'none'}")
    add(n+2, sdpa_ok and "use_flash" in allsrc+rd(f"{o}/attention.py") and "use_flash_attention" in src["config.py"], f"SDPA only in attention.py {[os.path.basename(f) for f in sdpa_files]}; flag use_flash_attention in Config")
    add(n+3, chk_last.startswith("0 convention"), f"check_conventions.py: {chk_last}")
    add(n+4, all(h in src["README.md"] for h in ["Overview","Quickstart","Configuration","Conventions","Testing","Logging","Resuming","Troubleshooting"]), "README has all required headings")
    texts = meta["assertions"] + [
        "No model code imports from external model libraries (monai, timm, torchvision, transformers, flash_attn, ...)",
        "Attention goes through the single native Attention module, controlled by the use_flash_attention flag",
        "The project's convention checker reports 0 violations (Google-style docstrings, type hints, 80 columns, import order)",
        "README documents Overview, Quickstart, Configuration, Conventions, Testing, Logging, Resuming and Troubleshooting"]
    exps = [{"text": texts[i-1], "passed": ok, "evidence": ev} for i, ok, ev in res]
    json.dump({"expectations": exps, "summary": {"passed": sum(e["passed"] for e in exps), "failed": sum(not e["passed"] for e in exps), "total": len(exps), "pass_rate": sum(e["passed"] for e in exps)/len(exps)}}, open(f"{cd}/with_skill/grading.json","w"), indent=1)
    meta["assertions"] = texts
    json.dump(meta, open(f"{cd}/eval_metadata.json","w"), indent=1)
    print(case, sum(e["passed"] for e in exps), "/", len(exps), [e["text"][:40] for e in exps if not e["passed"]])
