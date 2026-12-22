# Where Should Resident Layers Go?

Code and data for "Where Should Resident Layers Go? Optimal Placement for Weight Streaming in
Offloaded Large Language Model Inference".

| Path | Content |
|---|---|
| `placement/` | Iteration-time model, placements, Algorithm 1 and the local search |
| `runtime/` | GPU runtimes: layer kernels (`stream_bench.py`, `robust_bench.py`, `split_bench.py`, `local_session.py`) and the complete model (`full_llm.py`) |
| `results/raw/` | Logs of all measurement sessions |
| `results/summary/` | Tables derived from the logs |
| `paper/` | Manuscript source, figures and the analysis scripts in `paper/analysis/` |
| `tests/` | Tests of the model, the theorems and Algorithm 1 |
| `legacy/` | Earlier, superseded study; not used by this paper |

## Reproduce

    pip install -r requirements.txt pytest
    python -m pytest -q tests/test_placement.py
    python paper/analysis/analyze.py --out-root OUT     # main T4 runs, figures and numbers
    python paper/analysis/llm.py                        # complete model
    python paper/analysis/second_gpu.py                 # RTX 5000 Ada
    python paper/analysis/split.py                      # split of every layer
    python paper/analysis/robust.py                     # repeated sessions, LaTeX numbers and tables
    python paper/make_ieee.py OUT                       # manuscript (needs pdflatex)

New measurements need an NVIDIA GPU with PyTorch; see the docstring of each file in `runtime/`.
