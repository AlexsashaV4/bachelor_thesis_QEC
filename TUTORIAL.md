# Tutorial — running and exploring the QEC simulations

This guide walks through the simulation code in [`QEC_Simulations/`](QEC_Simulations/).
It explains what each file does, which parameters to change and how to read the output.
It assumes you have read the matching sections of the thesis (Ch. 2, *Quantum error
correction codes*) or know the basics of the 3-qubit and Steane codes.

> All line numbers refer to the files as committed in this repository.

---

## 0. Setup

Create and activate the environment as described in the [README](README.md#quick-start), then
check that the legacy Qiskit stack is present:

```bash
conda activate qec-thesis          # or: source .venv/bin/activate
python -c "import qiskit; print(qiskit.__qiskit_version__)"
# {'qiskit-terra': '0.24.2', 'qiskit-aer': '0.12.2', 'qiskit-ignis': '0.7.1', ...}
```

Always run the scripts from inside `QEC_Simulations/`:

```bash
cd QEC_Simulations
```

Each script builds its circuit at import time, runs it and shows the plots with
`plt.show()`. Close the plot window to let the script continue. Set `MPLBACKEND=Agg` to
run without windows.

---

## 1. Three ideas used by every script

### 1.1 A "faulty gate" as the noise channel

Qiskit applies noise to *gates*, so the scripts insert an **identity gate labelled `"error"`**
where the channel should act. They then attach a Pauli error to every gate with that label:

```python
ident3 = qi.Operator(np.identity(8))               # does nothing on its own
qe = QuantumCircuit(3, name='error')
qe.unitary(ident3, [0, 1, 2], label='error')
qc.append(qe, [0, 1, 2])                           # place the channel in the circuit

bit_flip  = pauli_error([('X', p), ('I', 1 - p)])  # single-qubit bit-flip channel
three_q   = bit_flip.tensor(bit_flip).tensor(bit_flip)   # independent on 3 qubits
noise_model = NoiseModel(['unitary'])
noise_model.add_all_qubit_quantum_error(three_q, 'error')
```

Passing `noise_model=` to `execute(...)` makes every shot flip each qubit independently with
probability `p`, the channel defined in the thesis (*Quantum errors: Noise and Decoherence*).
Replace `'X'` with `'Z'` for a phase-flip channel.

### 1.2 Syndrome measurement and classically controlled recovery

Ancilla qubits collect the parities of the data qubits (`cx(data, ancilla)`), which are then
measured into a classical register `syndrome`. The recovery is a set of gates conditioned on
the value of that register:

```python
qc.x(0).c_if(cr, 1)   # syndrome register == 0b01  ->  flip q0
qc.x(1).c_if(cr, 3)   # syndrome register == 0b11  ->  flip q1
qc.x(2).c_if(cr, 2)   # syndrome register == 0b10  ->  flip q2
```

`c_if` takes the register value as an **integer**, with bit 0 being the least significant.

### 1.3 Reading a counts dictionary

`execute(...).result().get_counts()` returns a dictionary such as `{'001 01': 812, ...}`.
In Qiskit:

* registers are separated by spaces, and **the register added last is printed first**;
* inside a register, **bit 0 is the right-most character**.

So in the 3-qubit codes the key `'001 01'` reads `"q2 q1 q0  a1 a0"`: data outcome
`q0 = 1`, `q1 = q2 = 0`, and ancilla `a0 = 1`, `a1 = 0`. This matches the axis labels of the
histograms in the thesis.

---

## 2. 3-qubit phase-flip code — `3Phase_flip_QECC.py`

The simplest script to start with. Runtime is a few seconds.

**What it does**

1. Builds and saves a 9-qubit **Shor-code encoder** diagram (`Shor_enc.png`, lines 27–39).
   This part is only a drawing, and the circuit is discarded.
2. Prepares the information qubit `q0` in
   `|ψ⟩ = 1/√3 |0⟩ + √(2/3) |1⟩` (line 61).
3. Encodes with two CNOTs and rotates all three qubits to the Hadamard basis (lines 67–72).
4. Applies the `"error"` gate with a **Z** channel of probability `p_error = 0.1` (lines 88–98).
5. Rotates back with Hadamards, so a Z error is now an X error (`HZH = X`), measures the two
   parity checks into `syndrome`, corrects, decodes and measures the data into `outcome`.
6. Runs 10 000 shots and plots the histogram.

**Things to try**

| Change | Where | What to look for |
|---|---|---|
| Error probability | `p_error`, line 88 | Weight of the "wrong" bars grows like `3p²` |
| Initial state | `initial_state`, line 61 | Sum the probabilities of `q0 = 0` across all bars: it should stay ≈ \|α\|² |
| Number of shots | `shots=` in line 158 | Statistical fluctuations shrink as 1/√shots |
| Look at the state right after the noise | Uncomment lines 104–114 | Probability ≈ (1−p)³ = 0.729 of seeing no error |

For the last experiment, stop the script after the uncommented block (for example by
commenting out the rest). The rest of the circuit adds a second register named `outcome`,
which would clash with the first.

**How to read the result**: the right-hand two bits of each key are the syndrome.

| syndrome `a1 a0` | interpretation | recovery applied |
|---|---|---|
| `00` | no error | none |
| `01` | error on `q0` | `X` on `q0` |
| `11` | error on `q1` | `X` on `q1` |
| `10` | error on `q2` | `X` on `q2` |

For a single error, `q0` (the right-most bit of the left group) should be distributed like
the initial state whatever the syndrome.

---

## 3. 3-qubit bit-flip code: fidelity vs. p — `3Bit_flip_QECC.py`

This script estimates how often the code returns the correct state, as a function of the
physical error probability `p`, and compares it with the analytic curves from the thesis:

* without correction: `F = 1 − p`
* with the 3-qubit code: `F = 1 − 3p² + 2p³`

**How it works**

* `addErrorGate(qubit, prob, [qc.x])` (lines 31–45) draws a random number and, with
  probability `prob`, adds an `X` gate to the circuit. This is a Monte-Carlo noise model:
  every call to `Circuit(...)` builds a *different* random circuit.
* `Circuit(p, err)` (lines 50–180) returns `(circuit, initial_statevector, final_statevector)`.
  * `err=0`: encode → random X on each of the 3 qubits → syndrome → recovery (including
    resetting the ancillas) → decode → measure.
  * `err=1`: one bare qubit with a random X and no protection.
* The main loop (lines 184–202) builds `N = 300` random circuits at each of `lp = 20`
  values of `p` between 0 and 1. It counts the fraction whose final state equals the
  initial one.

**Run it**

```bash
python 3Bit_flip_QECC.py
```

It prints `n: k prob: p` for each of the 20 points and takes **several minutes**, because it
builds about 12 000 circuits. It then shows three plots and saves
`Fidelity_no_correction.png` and `Fidelity_yes_correction.png`.

**Things to try**

* Lower `N` (line 184) for a quick run, or raise it for smoother curves.
* Restrict `probs` to `np.linspace(0, 0.5, lp)` to zoom on the useful regime `p < 1/2`,
  where the corrected curve lies above `1 − p`.
* Look for the crossing at `p = 1/2`: above it, error correction makes things *worse*.

---

## 4. Steane `[[7,1,3]]` code — `Seven_qubit_code.py`

**Structure of the script**

| Block | Lines | Content |
|---|---|---|
| Faulty gates | 32–37 | two 7-qubit identity gates, `"error"` (X channel) and `"error2"` (Z channel) |
| Encoder | 52–71 | `Encoding7()`: three Hadamards and 12 CNOTs, information qubit is `q0` |
| Noise | 94–120 | `get_noise(p)`: independent X on all 7 qubits, attached to `"error"` |
| Ancillas | 136–145 | `anc_X` (qubits 7–9) for the Z-type stabilizers and `anc_Z` (qubits 10–12) for the X-type ones; registers `synd_X`, `synd_Z` |
| Stabilizers | 151–177 | `M1…M3` = `IIIZZZZ`, `IZZIIZZ`, `ZIZIZIZ`; `M4…M6` = the same patterns with `X` |
| Recovery | 206–208 | syndrome value `i+1` → correct qubit `i` |
| Decoding + run | 220–240 | inverse encoder, measure all 7 data qubits, 10 000 shots at `p = 0.1` |

The stabilizer strings are written with **qubit 0 on the left**: `IIIZZZZ` acts on
`q3 q4 q5 q6`. The recovery lookup is

| syndrome value (`synd_X` for X errors, `synd_Z` for Z errors) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| qubit corrected | q0 | q1 | q2 | q3 | q4 | q5 | q6 |

**Reading the output**: the script prints the counts dictionary. Keys have the form
`"outcomes synd_Z synd_X"`, for example `'0000000 000 101'`, where `outcomes` is
`q6 … q0` after decoding. The logical information is in `q0`, the right-most bit of the
first group.

At `p = 0.1` about 87% of the shots decode to `0000000`, close to the probability of at
most one error, `(1−p)⁷ + 7p(1−p)⁶ ≈ 0.85`. The rest are mostly two-error events that the
code mis-corrects into a logical error, as discussed in the thesis.

**Things to try**

* **Error rate:** change `get_noise(0.1)` in line 233.
* **Phase errors:** uncomment line 119 so that `"error2"` carries a Z channel (comment out
  line 118 to study Z errors alone, as in the thesis).
* **Different input:** uncomment lines 42 and 44 to prepare the information qubit `q0`
  in `1/√3 |0⟩ + √(2/3) |1⟩` before encoding.

---

## 5. Notebooks

Start Jupyter from the repository root:

```bash
jupyter lab QEC_Simulations/
```

### `3qubitcode.ipynb`: bit-flip code without classical control

Real IBM devices in 2021 could not run `c_if`, so this notebook implements the recovery
**with the ancillas only**, using Toffoli gates (cell 12):

```
ccx(a0, a1 -> q1)                         # syndrome 11 -> fix q1
x(a0); x(a1)                              # invert ancillas
cx(a0 -> q2); cx(a1 -> q0)                # fix q2 if a0=0, fix q0 if a1=0 ...
ccx(a0, a1 -> q0); ccx(a0, a1 -> q2)      # ... and undo both when syndrome was 00
```

The circuit needs 5 qubits and no classical register.

* **Simulator:** run cell 0 and then cells 3–15. Cell 15 runs the circuit on `aer_simulator`
  with a bit-flip noise model and plots the histogram.
* **Hardware (cells 1–2, 16–25):** these need a saved IBM Quantum account
  (`IBMQ.load_account()`) and the 2021 backends (`ibmq_bogota`, …). Both the `IBMQ`
  provider and those devices have since been retired, so these cells are kept as a
  record. Porting them would require `qiskit-ibm-runtime` and a modern Qiskit.

### `Quantum_Teleportaion.ipynb`

Builds the teleportation circuit used in the appendix and exports circuit diagrams
(`teleportation.eps`, `CNOT.eps`, `hadamard.eps`, `bell_circ.eps`).

### `Drawing_circuits.ipynb`

A scratchpad that produced several thesis figures: the Steane encoder and stabilizer
measurement diagrams, transversal gates, a Bloch-sphere plot and the Hamming-bound curve
`2^{n(H(p)−1)}` (cell 8).

---

## 6. Going further

* **Depolarizing noise:** replace `pauli_error` with
  `depolarizing_error(p, 1)` (already imported in every script). This applies X, Y or Z,
  each with probability p/3. The 3-qubit codes will now fail on the errors they cannot see,
  while the Steane code corrects any single-qubit error.
* **Noisy gates:** use `noise_model.add_all_qubit_quantum_error(depolarizing_error(p, 2), 'cx')`
  to make the syndrome extraction itself noisy. This is the starting point of the
  fault-tolerance discussion in Ch. 3.
* **Modern Qiskit:** to port the code to Qiskit ≥ 1.0, replace `execute(qc, backend, ...)`
  with `backend.run(transpile(qc, backend), ...)`, import `AerSimulator` from `qiskit_aer`,
  and replace `.c_if(...)` with `with qc.if_test((creg, value)):` blocks.
