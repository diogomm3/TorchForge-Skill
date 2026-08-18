#!/usr/bin/env bash
# Uploads this run's offline W&B data. Needs network and
# WANDB_API_KEY (or `wandb login`). Safe to run twice.
wandb sync runs/r1/wandb/offline-run-*
