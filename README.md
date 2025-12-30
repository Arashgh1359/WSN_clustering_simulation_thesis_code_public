# Energy-Efficient Clustering in Wireless Sensor Networks

This repository contains a **cleaned and curated version** of the source code
developed for the MSc thesis entitled:

**"Review of Hybrid Metaheuristic Techniques for Clustering in WSNs and Introduction of an Improved Method"**

### Author
Arash Ghelich

### Degree
M.Sc. in Telecommunications Engineering (Telecommunication Networks)

---

## Overview
This project implements several metaheuristic-based clustering algorithms
for Wireless Sensor Networks (WSNs) with the goal of improving energy efficiency
and network lifetime.

The implemented algorithms include:
- Particle Swarm Optimization (PSO)
- Grey Wolf Optimization (GWO)
- Whale Optimization Algorithm (WOA)
- Hybrid WGWO (Whale–Grey Wolf Optimization)
- Hybrid WGWO_S (proposed Stage-based Hybrid Whale–Grey Wolf Optimization)

A unified multi-objective fitness function composed of seven normalized
sub-functions is employed to evaluate clustering quality.

---

## Repository Scope
This repository provides **only the core source code** required to reproduce
the proposed clustering mechanisms.

The following items are intentionally excluded:
- Simulation output files
- Generated figures and plots
- Log files
- Experimental or auxiliary scripts

This design choice ensures clarity, readability, and reproducibility of the
scientific contribution.

---

## Requirements
- Python 3.9 or higher

All required Python dependencies are listed in the `requirements.txt` file.

Install them using:
```bash
pip install -r requirements.txt
```
---

## Project Structure
```text
.
├── clustering/
│   ├── __init__.py
│   ├── base.py
│   ├── direct.py
│   ├── GWO.py
│   ├── LEACH.py
│   ├── PSO.py
│   ├── utils.py
│   ├── WGWO_Parallel.py
│   ├── WGWO_Serial.py
│   └── WOA.py
│
├── fitness/
│   ├── calculate_fitness.py
│   ├── y1.py
│   ├── y2.py
│   └── ...
│
├── config.py
├── main.py
├── metrics.py
├── network.py
├── node.py
├──simulation
├──visualization
└── README.md
```
