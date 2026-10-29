---
tags: [ml-distributed-training]
max_turns: 60
timeout_seconds: 1500
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

i want to train a small GPT-style character-level language model on the text file input.txt in this folder. we have a 4xA100 box so please use distributed pytorch (DDP is fine), and i want everything logged to weights & biases, project name 'charlm-test' - samples, gradients, weights, activations, the lot. make sure the forward and backward pass actually work before we launch anything big.
Input files: input.txt
