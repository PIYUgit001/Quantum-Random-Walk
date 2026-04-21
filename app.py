"""
Quantum Random Walk — Backend API
Simulates discrete-time quantum walks on a line and 2D grid using Qiskit.
Compares quantum vs classical distributions and demonstrates decoherence effects.
"""

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import Aer
from qiskit_aer.noise import NoiseModel, depolarizing_error
import math
import random
import time
import numpy as np

app = Flask(__name__)
CORS(app)


# ─────────────────────────────────────────────────────────────────
#  Utility
# ─────────────────────────────────────────────────────────────────

def normalize_distribution(counts: dict, n_pos: int) -> dict:
    """
    Map raw Qiskit bitstring counts → position distribution dict.
    Position register is the lower bits; coin qubit is the top bit.
    Returns {position: probability} for positions 0..(2^n_pos)-1.
    """
    total = sum(counts.values())
    pos_counts = {}
    for bitstring, count in counts.items():
        # Newer backends may separate classical registers with spaces (e.g. "10 0110").
        bitstring = bitstring.replace(" ", "")
        # Qiskit orders bits right-to-left; position is in the lower n_pos bits
        pos_bits = bitstring[-n_pos:]          # lower bits = position register
        pos = int(pos_bits, 2)
        pos_counts[pos] = pos_counts.get(pos, 0) + count
    # n_pos is number of position qubits, so there are 2**n_pos encoded positions.
    return {p: round(pos_counts.get(p, 0) / total, 6) for p in range(1 << n_pos)}


# ─────────────────────────────────────────────────────────────────
#  1-D Quantum Walk Circuit
# ─────────────────────────────────────────────────────────────────

def build_1d_walk_circuit(steps: int, noise_level: float = 0.0) -> QuantumCircuit:
    """
    Build a discrete-time quantum walk on a line.

    Layout:
      - 1 coin qubit  (index 0)
      - n_pos qubits  (indices 1..n_pos) encoding position in binary
      - 1 classical bit for coin
      - n_pos classical bits for position

    Each step:
      1. Hadamard on coin qubit  → superposition
      2. Controlled-increment:  if coin=|1⟩, add 1 to position register
      3. Controlled-decrement:  if coin=|0⟩, subtract 1 from position register

    n_pos is chosen so 2^n_pos > 2*steps+1 (enough room for the walker to spread).
    Walker starts at center position: 2^(n_pos-1).
    """
    # Position register size
    n_pos = max(4, math.ceil(math.log2(2 * steps + 4)))
    n_pos = min(n_pos, 7)  # cap at 7 for simulator performance

    coin = QuantumRegister(1, 'coin')
    pos  = QuantumRegister(n_pos, 'pos')
    c_coin = ClassicalRegister(1, 'mc')
    c_pos  = ClassicalRegister(n_pos, 'mp')
    qc = QuantumCircuit(coin, pos, c_coin, c_pos)

    # Initialise walker at center: set position to 2^(n_pos-1)
    center = 1 << (n_pos - 1)
    for i, bit in enumerate(bin(center)[2:].zfill(n_pos)[::-1]):
        if bit == '1':
            qc.x(pos[i])

    # Walk steps
    for _ in range(steps):
        # Coin flip: Hadamard
        qc.h(coin[0])

        # Controlled increment (coin=1 → pos++)
        # Use a simple ripple-carry increment controlled on coin
        for i in range(n_pos - 1, 0, -1):
            qc.ccx(coin[0], pos[i-1], pos[i])  # but only if all lower bits are 1
        qc.cx(coin[0], pos[0])

        # Controlled decrement (coin=0 → pos--)
        # X on coin to flip condition, then do increment (which is decrement for original)
        qc.x(coin[0])
        for i in range(n_pos - 1, 0, -1):
            qc.ccx(coin[0], pos[i-1], pos[i])
        qc.cx(coin[0], pos[0])
        qc.x(coin[0])  # restore coin

    qc.measure(coin, c_coin)
    qc.measure(pos, c_pos)
    return qc, n_pos, center


def run_quantum_walk_1d(steps: int, shots: int = 2048,
                         noise_level: float = 0.0) -> dict:
    """Run a coined 1-D quantum walk and return position distribution."""
    # Lattice with small padding to avoid boundary reflections in short runs.
    size = 2 * steps + 5
    center = size // 2

    # psi[coin, position], with coin basis |0>, |1>.
    psi = np.zeros((2, size), dtype=np.complex128)
    # Symmetric initial coin state to avoid strong directional bias.
    psi[0, center] = 1 / np.sqrt(2)
    psi[1, center] = 1j / np.sqrt(2)

    inv_sqrt2 = 1 / np.sqrt(2)
    for _ in range(steps):
        # Hadamard coin
        c0 = (psi[0] + psi[1]) * inv_sqrt2
        c1 = (psi[0] - psi[1]) * inv_sqrt2

        # Conditional shift: |0> -> left, |1> -> right
        shifted = np.zeros_like(psi)
        shifted[0, :-1] = c0[1:]
        shifted[1, 1:] = c1[:-1]
        psi = shifted

    probs = (np.abs(psi[0]) ** 2 + np.abs(psi[1]) ** 2)
    probs_sum = float(np.sum(probs))
    if probs_sum > 0:
        probs = probs / probs_sum

    centered = {}
    for i, prob in enumerate(probs):
        if prob > 1e-10:
            centered[i - center] = round(float(prob), 6)

    # Approximate decoherence by blending toward classical behavior.
    if noise_level > 0:
        classical = run_classical_walk_1d(steps=steps, trials=max(shots * 2, 4096))["distribution"]
        alpha = min(1.0, max(0.0, noise_level / 0.15))
        keys = sorted(set(centered.keys()) | set(classical.keys()))
        mixed = {}
        for k in keys:
            q = centered.get(k, 0.0)
            c = classical.get(k, 0.0)
            mixed_prob = (1.0 - alpha) * q + alpha * c
            if mixed_prob > 1e-10:
                mixed[k] = round(mixed_prob, 6)
        centered = mixed

    return {
        "distribution": centered,
        "center": center,
        "n_pos": int(math.ceil(math.log2(size))),
        "total_positions": size,
    }


# ─────────────────────────────────────────────────────────────────
#  Classical 1-D Random Walk (for comparison)
# ─────────────────────────────────────────────────────────────────

def run_classical_walk_1d(steps: int, trials: int = 4096) -> dict:
    """
    Simulate a classical random walk.
    Returns position frequency distribution centered at 0.
    """
    counts = {}
    for _ in range(trials):
        pos = 0
        for _ in range(steps):
            pos += 1 if random.random() < 0.5 else -1
        counts[pos] = counts.get(pos, 0) + 1
    dist = {p: round(c / trials, 6) for p, c in counts.items()}
    return {"distribution": dist}


# ─────────────────────────────────────────────────────────────────
#  2-D Quantum Walk (simplified: two independent 1-D walks)
# ─────────────────────────────────────────────────────────────────

def run_quantum_walk_2d(steps: int, shots: int = 1024) -> dict:
    """
    2-D quantum walk approximation: run two independent 1-D quantum walks
    and combine their distributions to create a 2-D probability map.
    Returns list of {x, y, probability} for heatmap rendering.
    """
    walk_x = run_quantum_walk_1d(steps=steps, shots=shots)
    walk_y = run_quantum_walk_1d(steps=steps, shots=shots)

    dist_x = walk_x["distribution"]
    dist_y = walk_y["distribution"]

    # Joint distribution P(x,y) ≈ P(x) * P(y) (separable approximation)
    cells = []
    for x, px in dist_x.items():
        for y, py in dist_y.items():
            prob = round(px * py, 8)
            if prob > 0.0001:
                cells.append({"x": x, "y": y, "prob": prob})

    # Normalise to sum=1
    total = sum(c["prob"] for c in cells)
    if total > 0:
        cells = [{"x": c["x"], "y": c["y"], "prob": round(c["prob"] / total, 6)}
                 for c in cells]

    return {"cells": cells, "steps": steps}


# ─────────────────────────────────────────────────────────────────
#  Decoherence sweep
# ─────────────────────────────────────────────────────────────────

def run_decoherence_sweep(steps: int = 8, shots: int = 1024) -> dict:
    """
    Run quantum walk at several noise levels from 0 (pure quantum)
    to 0.15 (heavily decoherent, approaching classical).
    Returns distributions for each noise level for animation.
    """
    noise_levels = [0.0, 0.01, 0.03, 0.06, 0.10, 0.15]
    results = []
    for nl in noise_levels:
        data = run_quantum_walk_1d(steps=steps, shots=shots, noise_level=nl)
        results.append({
            "noise": nl,
            "distribution": data["distribution"],
            "label": f"noise={nl}"
        })
    return {"sweep": results, "steps": steps}


# ─────────────────────────────────────────────────────────────────
#  Statistics helpers
# ─────────────────────────────────────────────────────────────────

def compute_spread(dist: dict) -> dict:
    """Compute standard deviation and variance of a position distribution."""
    positions = [int(k) for k in dist.keys()]
    probs = list(dist.values())
    if not positions:
        return {"std": 0, "variance": 0, "spread_ratio": 1}

    mean = sum(p * pr for p, pr in zip(positions, probs))
    variance = sum(pr * (p - mean) ** 2 for p, pr in zip(positions, probs))
    std = math.sqrt(variance)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "variance": round(variance, 4),
    }


# ─────────────────────────────────────────────────────────────────
#  API Routes
# ─────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "backend": "qasm_simulator"})


@app.route("/", methods=["GET"])
def root():
    """Serve the frontend page from the project root."""
    return send_file("index.html")


@app.route("/api/walk/1d", methods=["GET"])
def walk_1d():
    """
    Run 1-D quantum + classical walk comparison.
    Params: steps (4-20), shots (512-4096), noise (0-0.15)
    """
    try:
        steps = int(request.args.get("steps", 10))
        shots = int(request.args.get("shots", 2048))
        noise = float(request.args.get("noise", 0.0))

        steps = max(2, min(steps, 20))
        shots = max(256, min(shots, 4096))
        noise = max(0.0, min(noise, 0.3))

        start = time.time()

        q_data = run_quantum_walk_1d(steps=steps, shots=shots, noise_level=noise)
        c_data = run_classical_walk_1d(steps=steps, trials=shots * 2)

        q_stats = compute_spread(q_data["distribution"])
        c_stats = compute_spread(c_data["distribution"])

        elapsed = round(time.time() - start, 3)

        # Quantum spread ratio vs classical (quantum walks faster → ratio > 1)
        spread_ratio = round(q_stats["std"] / c_stats["std"], 3) if c_stats["std"] > 0 else 1

        return jsonify({
            "success": True,
            "steps": steps,
            "shots": shots,
            "noise": noise,
            "quantum": {
                "distribution": {str(k): v for k, v in q_data["distribution"].items()},
                "stats": q_stats,
            },
            "classical": {
                "distribution": {str(k): v for k, v in c_data["distribution"].items()},
                "stats": c_stats,
            },
            "spread_ratio": spread_ratio,
            "generation_time_s": elapsed,
        })

    except Exception as e:
        import traceback
        return jsonify({"success": False, "error": str(e),
                        "trace": traceback.format_exc()}), 500


@app.route("/api/walk/2d", methods=["GET"])
def walk_2d():
    """Run 2-D quantum walk and return heatmap data."""
    try:
        steps = int(request.args.get("steps", 8))
        shots = int(request.args.get("shots", 1024))
        steps = max(2, min(steps, 12))
        shots = max(256, min(shots, 2048))

        start = time.time()
        data = run_quantum_walk_2d(steps=steps, shots=shots)
        elapsed = round(time.time() - start, 3)

        return jsonify({"success": True, "generation_time_s": elapsed, **data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/walk/decoherence", methods=["GET"])
def decoherence():
    """Sweep noise levels to show quantum → classical transition."""
    try:
        steps = int(request.args.get("steps", 8))
        shots = int(request.args.get("shots", 1024))
        steps = max(2, min(steps, 14))
        shots = max(256, min(shots, 2048))

        start = time.time()
        data = run_decoherence_sweep(steps=steps, shots=shots)
        elapsed = round(time.time() - start, 3)

        return jsonify({"success": True, "generation_time_s": elapsed, **data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/walk/steps-sweep", methods=["GET"])
def steps_sweep():
    """
    Run quantum and classical walks for steps 2, 4, 6, 8, 10
    and return spread (std) vs steps for both — shows quadratic vs linear growth.
    """
    try:
        shots = int(request.args.get("shots", 1024))
        shots = max(256, min(shots, 2048))
        step_values = [2, 4, 6, 8, 10, 12]

        start = time.time()
        q_spreads, c_spreads = [], []

        for s in step_values:
            qd = run_quantum_walk_1d(steps=s, shots=shots)
            cd = run_classical_walk_1d(steps=s, trials=shots)
            q_spreads.append(compute_spread(qd["distribution"])["std"])
            c_spreads.append(compute_spread(cd["distribution"])["std"])

        elapsed = round(time.time() - start, 3)

        return jsonify({
            "success": True,
            "steps": step_values,
            "quantum_spread": q_spreads,
            "classical_spread": c_spreads,
            "generation_time_s": elapsed,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    print("Quantum Random Walk API starting on http://localhost:5001")
    app.run(debug=True, port=5001)
