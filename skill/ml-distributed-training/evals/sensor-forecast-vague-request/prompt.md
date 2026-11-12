---
tags: [ml-distributed-training]
max_turns: 60
timeout_seconds: 1500
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

need a model that forecasts my sensor readings (sensors.csv, 6 sensors, one row per timestep), train it on multiple gpus and log to wandb. don't skimp on the logging.
Input files: sensors.csv
