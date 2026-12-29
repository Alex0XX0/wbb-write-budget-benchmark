# Data

This directory is **not** committed to git (see `.gitignore`). Scripts read
datasets from here. Layout expected by the code:

```
data/
  mnist.npz
  fashion_mnist.npz
  shd_train.npz
  shd_test.npz
  jart-test/
    vteam.osdi
    vteam_budget.osdi
  openvaf/
    openvaf            # optional OpenVAF binary
```

## MNIST / Fashion-MNIST

`mnist_wbb.py`, `stats.py`, `crossing.py`, `fsciil.py`, `sim_neuromorph.py`,
`full_network.py`, `boundary.py`, `wod_fallback.py`, `cell_advanced.py`,
`bestcase.py`, `sweep.py` load `.npz` files with keys:

- `Xtr`, `ytr` — training images/labels
- `Xte`, `yte` — test images/labels

Convert the original IDX files (e.g. from https://github.com/zalandoresearch/fashion-mnist
or the classic MNIST release) to those keys and save as `data/mnist.npz` and
`data/fashion_mnist.npz`.

## SHD (Spiking Heidelberg Digits)

`shd_wbb.py` expects `data/shd_train.npz` and `data/shd_test.npz` from
https://zenkelab.org/ (SHD release). `h5py` is optional:
`pip install h5py`.

## OpenVAF / ngspice

The `.cir` files under `spice/openvaf/` reference `data/jart-test/*.osdi` and
`data/openvaf/openvaf`. They are optional: `verify.sh` does not need them.
See `spice/openvaf/README.md` for building/running the compact models.

Datasets retain their original licenses; they are not redistributed here.
No dataset checksums are currently shipped: add SHA-256 hashes for the
user-supplied `.npz` files before claiming checksum-verified reproducibility.
