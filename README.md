# 🌊 Quantum Random Walk

A full-stack simulation of a **discrete-time quantum walk** on a line and 2-D grid using Qiskit.
Demonstrates why quantum walkers spread quadratically faster than classical random walkers — the core phenomenon behind Grover's search algorithm.

---

## Quickstart

```bash
# Backend
cd backend
pip install -r requirements.txt
python app.py        # starts on http://localhost:5001

# Frontend
open frontend/index.html   # no build step needed
```

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/walk/1d` | Quantum + classical 1-D walk comparison |
| `GET /api/walk/2d` | 2-D quantum walk heatmap |
| `GET /api/walk/decoherence` | Noise sweep: quantum → classical transition |
| `GET /api/walk/steps-sweep` | Spread (σ) vs N for both walkers |

### `/api/walk/1d` Params
| Param | Default | Range |
|---|---|---|
| `steps` | 10 | 2–20 |
| `shots` | 2048 | 512–4096 |
| `noise` | 0.0 | 0.0–0.3 |

---

## Features

- 🏃 **Race animation** — animated bar charts show quantum bimodal peaks vs classical bell curve
- 📊 **Distribution overlay** — Chart.js overlay of both distributions on one axis
- ⚠ **Decoherence sweep** — 6 noise levels showing quantum→classical collapse
- 🗺 **2-D heatmap** — Canvas-rendered probability map for 2-D walk
- 📈 **Spread vs Steps** — σ(N) chart proving O(N) quantum vs O(√N) classical
- 🔴 **Live noise slider** — instant re-run with any decoherence level

---

## Key Quantum Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Hadamard coin | `qc.h(coin[0])` on coin qubit each step |
| Superposition walk | Both directions happen simultaneously |
| Controlled shift | `CCX` + `CX` gates for position increment/decrement |
| Decoherence | `depolarizing_error` from `qiskit_aer.noise` |
| Bimodal distribution | Quantum interference creates twin peaks |
| Quadratic speedup | σ_quantum ∝ N vs σ_classical ∝ √N |
