import json, re, subprocess, sys, glob, os
ROOT="/home/claude/ml-distributed-training-workspace/iteration-3"
def rd(p):
    try: return open(p,errors="ignore").read()
    except Exception: return ""
def find_root(o):
    c=[os.path.dirname(p) for p in glob.glob(f"{o}/**/train.py",recursive=True) if "/tmp/" not in p]
    return sorted(c,key=len)[0] if c else o
for case in sorted(os.listdir(ROOT)):
    cd=f"{ROOT}/{case}"
    if not os.path.isdir(cd): continue
    meta=json.load(open(f"{cd}/eval_metadata.json")); A=meta["assertions"]
    for cfg in ("with_skill","old_skill"):
        o0=f"{cd}/{cfg}/outputs"; o=find_root(o0)
        py=glob.glob(f"{o}/*.py")
        code="\n".join(rd(p) for p in py)
        S=lambda n: rd(f"{o}/{n}")
        res_txt=rd(f"{o0}/RESULT.md")+rd(f"{o}/RESULT.md")
        smoke=rd(f"{o}/smoke_report.json").lower()
        chk=subprocess.run([sys.executable,"check_conventions.py"],cwd=o,capture_output=True,text=True).stdout.strip().splitlines() if os.path.exists(f"{o}/check_conventions.py") else []
        chk_last=chk[-1] if chk else "no checker"
        wl=S("wandb_logging.py")+S("train.py")
        ext=re.findall(r"^\s*(?:import|from)\s+(monai|timm|torchvision|transformers|flash_attn|einops|lightning|accelerate|deepspeed)\b",code,re.M)
        sd=[f for f in py if "scaled_dot_product_attention" in rd(f) and not f.endswith(("check_conventions.py","smoke_test.py"))]
        finals=glob.glob(f"{o}/**/final_model.pt",recursive=True)
        jsonl=[p for p in glob.glob(f"{o}/**/metrics.jsonl",recursive=True)+glob.glob(f"{o}/**/metrics.csv",recursive=True) if "/tmp/" not in p]
        jl=[p for p in jsonl if p.endswith(".jsonl")]+[p for p in jsonl]
        def nlines(p): return len(rd(p).splitlines())
        mf=[p for p in jsonl if nlines(p)>3]
        rt="resume_test" in "".join(os.listdir(o)) 
        r=[]
        def add(ok,ev): r.append((bool(ok),ev))
        add("forward" in smoke and "backward" in smoke and "false" not in re.sub(r"\s","",smoke).replace('"passed":false','FALSE') .replace("FALSE","false") or "8/8" in res_txt, f"smoke report present={bool(smoke)}; RESULT mentions 8/8={('8/8' in res_txt)}")
        add("overfit" in smoke or "overfit" in res_txt.lower(),"overfit check in smoke/RESULT")
        add(finals and re.search(r"nproc|world_size|ddp",code+res_txt,re.I), f"final_model.pt: {[os.path.relpath(f,o) for f in finals][:3]}")
        add(finals,"run finished (final_model.pt exported)")
        add(re.search(r"grad_norm|grad/",wl),"grad norms logged")
        add(re.search(r"[Hh]istogram",wl),"weight/grad histograms")
        add(re.search(r"register_forward_hook|act_|activation",wl),"activation hooks")
        add(re.search(r"wandb\.(Table|Image)",code),"wandb Table/Image")
        add(re.search(r"resum",S("train.py")) and re.search(r"resum",res_txt,re.I),"resume implemented and demonstrated in RESULT")
        add(re.search(r"clip_grad",code) and re.search(r"warmup",code) and re.search(r"autocast|MixedPrecision",code),"clip/warmup/autocast")
        add(re.search(r"torchrun",S("README.md")+S("launch.sh")+res_txt),"torchrun command documented")
        add(len(res_txt)>200,"RESULT.md states defaults")
        add(re.search(r"tokens_per_sec|samples_per_sec|step_time|throughput",wl) and re.search(r"memory|mem_",wl),"throughput+memory")
        i=len(r)
        if "char" in case: add("generate_samples" in S("data.py") and "generate_samples" in S("train.py"),"generate_samples hook wired")
        else: add(re.search(r"read_csv|csv\.|genfromtxt|loadtxt",S("data.py")) ,"reads CSV in data.py")
        add(not ext,f"external model libs: {ext or 'none'}")
        add(len(sd)<=1 and all(os.path.basename(f)=="attention.py" for f in sd) and "use_flash_attention" in S("config.py"),f"SDPA files {[os.path.basename(f) for f in sd]}; flag in Config={'use_flash_attention' in S('config.py')}")
        add(chk_last.startswith("0 convention"),f"checker: {chk_last}")
        add(all(h in S("README.md") for h in ["Overview","Quickstart","Configuration","Testing","Logging","Resuming","Troubleshooting"]),"README headings")
        add(re.search(r"tqdm",code) and re.search(r"epoch",code) and (S("infer.py") or S("predict.py") or re.search(r"infer|predict",code,re.I)) and re.search(r"tqdm|progress",S("infer.py")+S("predict.py")+S("train.py")),"tqdm in train and inference code")
        add(mf and not os.path.exists("/nonexistent"),f"metrics files with data: {[os.path.relpath(p,o) for p in mf][:3]}")
        add(re.search(r"offline",wl+S("config.py")) and re.search(r"falling back|fallback|except",S("wandb_logging.py")) and (os.path.exists(f"{o}/sync_wandb.sh") or glob.glob(f"{o}/**/sync_wandb.sh",recursive=True) or re.search(r"wandb sync",code+S("README.md"))),"automatic offline fallback + sync instructions")
        add(rt and re.search(r"5/5|4/4|bit-identical|identical",res_txt) or re.search(r"duplicate",res_txt,re.I) and re.search(r"resume",res_txt,re.I),f"resume exactness evidence: resume_test.py={rt}")
        add(re.search(r"python (?:\./)?train\.py",res_txt) and re.search(r"torchrun",res_txt),"single-process train command and torchrun both appear in RESULT")
        add((glob.glob(f"{o}/**/inference/*",recursive=True) or re.search(r"infer|predict",res_txt,re.I)) and re.search(r"infer\.py|predict\.py",res_txt),"inference script run per RESULT")
        add(glob.glob(f"{o}/plot*.py") or glob.glob(f"{o}/**/plots/*.png",recursive=True) or glob.glob(f"{o}/export_metrics.py"),"plot/export script present")
        exps=[{"text":A[k],"passed":ok,"evidence":ev} for k,(ok,ev) in enumerate(r)]
        json.dump({"expectations":exps,"summary":{"passed":sum(e["passed"] for e in exps),"failed":sum(not e["passed"] for e in exps),"total":len(exps),"pass_rate":sum(e["passed"] for e in exps)/len(exps)}},open(f"{cd}/{cfg}/grading.json","w"),indent=1)
        print(case,cfg,sum(e["passed"] for e in exps),"/",len(exps),"FAILED:",[k+1 for k,e in enumerate(exps) if not e["passed"]])
