# Quantum Error Correction — BSc Thesis

Source code, LaTeX sources and simulation results for the bachelor thesis
**"Quantum Error Correction"** (Alexander Ferraro, University of Trento, Department of
Physics, A.Y. 2020/2021; supervisor Prof. Philipp Hauke).

The thesis is a self-contained introduction to quantum error correction (QEC). It covers
qubits, noise and fidelity, the 3-qubit bit-flip and phase-flip codes, the
stabilizer formalism, the Shor `[[9,1,3]]` and Steane `[[7,1,3]]` codes, the quantum
Hamming bound, and fault-tolerant computation with the threshold theorem. The main codes
are simulated in Python with [Qiskit](https://qiskit.org/).

📄 **Read the thesis:** [`Quantum_Error_Correction___QEC_Final.pdf`](Quantum_Error_Correction___QEC_Final.pdf)
· **Slides:** [`Presentation.pdf`](Presentation.pdf)

---

## Repository layout

```
.
├── Quantum_Error_Correction___QEC_Final.pdf   final thesis (PDF)
├── Presentation.pdf                           defence slides
├── environment.yml / requirements.txt         Python environment (see below)
├── TUTORIAL.md                                step-by-step guide to the simulations
├── LICENSE, LICENSES/                         license texts (see "License" below)
│
├── QEC_Simulations/                           Python / Qiskit code
│   ├── 3Bit_flip_QECC.py        3-qubit bit-flip code: fidelity vs. error probability p
│   ├── 3Phase_flip_QECC.py      3-qubit phase-flip code with a Pauli-Z noise channel
│   ├── Rep_code.py              first, exploratory version of the bit-flip code
│   ├── Seven_qubit_code.py      Steane [[7,1,3]] code: encoding, stabilizers, recovery
│   ├── 3qubitcode.ipynb         bit-flip code with ancilla-only recovery for IBM hardware
│   ├── Quantum_Teleportaion.ipynb  teleportation circuit (figures for the appendix)
│   ├── Drawing_circuits.ipynb   circuit diagrams and plots used in the thesis
│   └── *.png / *.eps            figures produced by the code above
│
└── QEC_Latex/                                 LaTeX sources of the thesis
    ├── main.tex                 entry point
    ├── bibliography.bib         references
    ├── Frontmatter/             title page, introduction
    └── Mainmatter/              chapters, appendix, images/
```

### Where each simulation appears in the thesis

| Code | Thesis section | Related figures |
|---|---|---|
| `3Bit_flip_QECC.py` | Ch. 2, *Simulation of the 3 bit and phase flip code* | `3bitflipcode.png`, `outcome3bitflip.png`; also produces `Fidelity_no_correction.png`, `Fidelity_yes_correction.png` |
| `3Phase_flip_QECC.py` | Ch. 2, *Simulation of the 3 bit and phase flip code* | `3phaseflipcode.png`, `Result_phase_justafter.png`, `3Phase_Results.png`, `Shor_enc.png` |
| `Seven_qubit_code.py` | Ch. 2, *CSS codes → Simulation of the Seven qubit code* | `Encoding_Seven.png`, `7qubit_Xerrors.png`, `7qubit_phase10.png` |
| `3qubitcode.ipynb` | Conclusions (attempt on real IBM hardware) | — |
| `Quantum_Teleportaion.ipynb` | Appendix, *Quantum Teleportation* | `teleportation.eps`, `bell_circ.eps`, `CNOT.eps`, `hadamard.eps` |
| `Drawing_circuits.ipynb` | various circuit diagrams, Hamming-bound plot | `CNOTZ_gate_prop.*`, … |

---

## Quick start

### 1. Create the Python environment

You need **Python 3.11** (3.8–3.10 also work; 3.12 and newer do not).
Everything installs from prebuilt wheels on Linux, Windows and macOS, including
Apple Silicon.

**With conda**

```bash
conda env create -f environment.yml
conda activate qec-thesis
```

**With pip**

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

<details>
<summary>Why not just <code>pip install qiskit</code>?</summary>

The code uses the **legacy (pre-1.0) Qiskit API**: `execute`, `Aer`,
`qiskit.providers.aer`, `qiskit.ignis`, `IBMQ` and `c_if`. Qiskit 1.0 removed all of
these, so the latest `qiskit` cannot run the scripts. `requirements.txt` pins the newest
releases that still provide this API: `qiskit-terra 0.24.2` and `qiskit-aer 0.12.2`
(2023). Those releases support Python up to 3.11. For porting the code to Qiskit ≥ 1.0,
see the end of [TUTORIAL.md](TUTORIAL.md#6-going-further).
</details>

### 2. Run a simulation

```bash
cd QEC_Simulations
python 3Phase_flip_QECC.py      # ~seconds, opens matplotlib windows
python Seven_qubit_code.py      # ~seconds, prints the measurement counts
python 3Bit_flip_QECC.py        # Monte-Carlo sweep, takes several minutes
```

Run the scripts **from inside `QEC_Simulations/`**: they write their figures to the
current directory and will overwrite the committed PNGs there.
To run them without a display (e.g. on a server), prefix the command with `MPLBACKEND=Agg`.

### 3. Open the notebooks

```bash
jupyter lab QEC_Simulations/
```

See **[TUTORIAL.md](TUTORIAL.md)** for a walk-through of what each script does, which
parameters to change, and how to read its output.

---

## Building the thesis PDF

Requires a TeX distribution (TeX Live / MacTeX) with `biblatex`, `quantikz`,
`blochsphere`, `circuitikz` and `braket`.

```bash
cd QEC_Latex
latexmk -pdf main.tex
```

`biblatex` is configured with the `bibtex` backend, and `latexmk` runs it automatically.

---

## Notes

* **Research code.** This is exploratory code: several scripts contain commented-out
  blocks that you can uncomment to produce intermediate plots (e.g. measuring right after
  the noise channel). The tutorial points these out.
* **IBM Quantum hardware.** `3qubitcode.ipynb` uses the old `IBMQ` provider and 2021-era
  5-qubit backends (`ibmq_bogota`, …). Both have since been retired, so the hardware cells
  are kept for reference only. The simulator cells still run.
* The LaTeX layout is adapted from the BSc thesis template by [Matteo Seclì](https://github.com/matteosecli/QMC).

## License

The repository contains three kinds of material, under three free licenses:

| What | License | Text |
|---|---|---|
| Source code: `QEC_Simulations/*.py`, `*.ipynb`, environment files | MIT | [`LICENSE`](LICENSE) |
| Thesis content: LaTeX chapters, own figures, `*.pdf`, `TUTORIAL.md` | CC BY 4.0 | [`LICENSES/CC-BY-4.0.txt`](LICENSES/CC-BY-4.0.txt) |
| LaTeX template files derived from [matteosecli/QMC](https://github.com/matteosecli/QMC): `QEC_Latex/main.tex`, `QEC_Latex/Frontmatter/titlepage.tex`, `QEC_Latex/Frontmatter/preface.tex` | GPL-3.0 (license of the original template) | [`LICENSES/GPL-3.0.txt`](LICENSES/GPL-3.0.txt) |

## Citation

```bibtex
@thesis{Ferraro2021QEC,
  author      = {Alexander Ferraro},
  title       = {Quantum Error Correction},
  type        = {Bachelor's thesis},
  institution = {University of Trento, Department of Physics},
  year        = {2021},
  url         = {https://github.com/AlexsashaV4/bachelor_thesis_QEC}
}
```
