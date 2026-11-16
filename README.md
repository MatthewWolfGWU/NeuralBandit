# NeuralBandit++

Reproduction and extension of Allesiardo, Féraud & Bouneffouf (2014),
*A Neural Networks Committee for the Contextual Bandit Problem* (arXiv:1409.8191).

## Setup

Python 3.11.

```bash
conda create -n neuralbandit --override-channels -c conda-forge python=3.11
conda activate neuralbandit
pip install -r requirements.txt
```

## Data preparation

```bash
python data/prepare_covertype.py
```

This downloads UCI Covertype to `data/raw/` and verifies its sha256. It then writes
`data/processed/covertype_94.npz`, which contains:

- `X`: (581012, 94) uint8
- `y`: (581012,) int8 in 0..6
- `perm`, `bin_edges`, `feature_names`, `shuffle_seed`, `raw_sha256`

The build is deterministic and takes about 3 seconds. Encoding choices are listed in
[`docs/assumptions.md`](docs/assumptions.md).

## Tests

```bash
pytest -q
```

The `processed` tests are skipped until the npz has been built.
