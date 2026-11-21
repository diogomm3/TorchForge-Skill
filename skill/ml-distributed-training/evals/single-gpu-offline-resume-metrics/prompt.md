---
tags: [ml-distributed-training]
max_turns: 60
timeout_seconds: 1500
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

i have data.csv in this folder (columns f1..f8 are numeric features, 'label' is a class 0/1/2). build me a small classifier + training script in pytorch. right now i only have ONE gpu on my workstation (so just rank 0) and no wandb login or internet on this machine, but i still want everything logged (weights & biases level: everything) and i want to be able to upload to wandb later. i also want every metric saved in a file so i can draw the graphs myself afterwards. i want tqdm progress bars for epochs and batches while training and when running inference, and training must be resumable if i kill it. later i'll move this to a multi-gpu cluster so keep it distributed-ready (torchrun, DDP). test forward and backward before anything else.
Input files: data.csv
