"""Supply the opening shot with the measured velocity on the periodic grid."""

import sys
from pathlib import Path

import h5py


root = Path(__file__).resolve().parents[2]
run = root / "active-matter/data/valid/active_matter_L_10.0_zeta_15.0_alpha_-5.0.hdf5"
with h5py.File(run, "r") as source:
    velocity = source["t1_fields/velocity"][0, 36:51, ::2, ::2]
    sys.stdout.buffer.write(velocity.astype("<f4").tobytes())
