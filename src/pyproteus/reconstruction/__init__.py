"""RF image reconstruction with delay-and-sum, Stolt f-k, and Lu migration.

MATLAB name → Python:

==============================  ==========================================
``das_transmit_distance``       :func:`das_transmit_distance`
``compute_das_matrix``          :func:`compute_das_matrix`
``compute_das_matrix_general``  :func:`compute_das_matrix_general`
``load_RF_data``                :func:`load_rf_data` (+ :func:`iter_rf_frames`)
``DAS_reconstruction``          :func:`das_reconstruction`
``initialize_das_parameters``   :func:`initialize_das_parameters`
``DAS_reconstruction_general``  :func:`das_reconstruction_general`
==============================  ==========================================

Coordinates follow PROTEUS: ``x`` axial (depth), ``y`` lateral. Images are
``Nx``-by-``Ny``-by-``Nframes`` (axial-by-lateral). See ``docs/PARITY.md``
for the oracle status and the design differences with MATLAB (D-15).
"""

from .beamform import (
    DasEmptyFrameWarning,
    beamform_frames,
    clear_das_matrix_cache,
    das_reconstruction,
    das_time_axis,
    log_compress,
    pixel_axes,
    time_gain_compensation,
    time_to_peak,
)
from .das import (
    DasRecon,
    DasTransducer,
    DasTransmit,
    compute_das_matrix,
    compute_das_matrix_general,
    das_transmit_distance,
    transmit_apodization_weight,
)
from .fk import fk_migration
from .general import (
    DasDelayMismatchWarning,
    das_reconstruction_general,
    initialize_das_parameters,
    reconstruct_general,
)
from .lu import lu_migration
from .rf_data import PULSING_SCHEMES, frame_files, iter_rf_frames, load_rf_data

__all__ = [
    "PULSING_SCHEMES",
    "DasDelayMismatchWarning",
    "DasEmptyFrameWarning",
    "DasRecon",
    "DasTransducer",
    "DasTransmit",
    "beamform_frames",
    "clear_das_matrix_cache",
    "compute_das_matrix",
    "compute_das_matrix_general",
    "das_reconstruction",
    "das_reconstruction_general",
    "das_time_axis",
    "das_transmit_distance",
    "fk_migration",
    "frame_files",
    "initialize_das_parameters",
    "iter_rf_frames",
    "load_rf_data",
    "log_compress",
    "lu_migration",
    "pixel_axes",
    "reconstruct_general",
    "time_gain_compensation",
    "time_to_peak",
    "transmit_apodization_weight",
]
