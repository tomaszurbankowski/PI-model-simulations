# PI / mechanical power partitioning – simulation & figure scripts

This repository contains simulation code for a two-compartment parallel RC lung model, a 61×61 heterogeneity parameter sweep, and scripts to regenerate the manuscript figures.

## Contents
- code/ – simulation and sweep pipeline
- scripts/ – figure-generation scripts
- results/ – sweep outputs and validation summaries
- figures/ – exported figures (PDF/PNG)

## Requirements
Python >= 3.10

## Installation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Reproduce
Run sweep:
python code/run_sweep_v2_FIXED.py

Generate figures:
python scripts/make_fig1.py
python scripts/make_fig2_FIXED.py
python scripts/make_fig3_FIXED.py
python scripts/make_fig4_FIXED.py

No patient-level data were used.
