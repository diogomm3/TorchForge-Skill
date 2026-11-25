---
tags: [ml-distributed-training]
max_turns: 60
timeout_seconds: 1500
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

I have a folder of 32x32 png images in data/images/<class_name>/*.png (3 classes) and I'm going to scale this up to a much bigger CNN/ViT later so I want to set it up with FSDP from the start. Build me the model + dataset + training script, test that forward/backward works, and log everything you can to wandb (offline is fine for now, project 'shapes'). include image samples with predictions in wandb.
Input files: data/images/
