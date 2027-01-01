#!/bin/sh
# Runtime libraries for k-wave-python's Linux k-Wave binaries (v1.4.1,
# kspaceFirstOrder-OMP and -CUDA, auto-downloaded by k-wave-python 0.6.x).
# They were built on Ubuntu 22.04 and link Ubuntu's renamed HDF5 1.10
# (libhdf5_serial.so.103, libhdf5_serial_hl.so.100); the CUDA binary also links
# CUDA 13's libnvrtc.so.13 and libnvJitLink.so.13. Other distributions (and
# Ubuntu without libhdf5-dev) lack them: the binary exits 127 (B-188).
# This makes an isolated, gitignored conda prefix next to this script with
# conda-forge's HDF5 1.10.6 (same sonames) plus the Ubuntu names as symlinks,
# and the CUDA 13.0 runtime-compilation libraries. Use the wrappers in
# tools/kwave_binaries/bin/linux (they put the prefix on LD_LIBRARY_PATH). Not fixable here:
# the binaries need glibc >= 2.35, and the CUDA one an NVIDIA driver >= 580.
set -e
here=$(cd "$(dirname "$0")" && pwd)
prefix="$here/.kwave-libs-linux"
"${CONDA_EXE:-conda}" create -y -p "$prefix" -c conda-forge --override-channels \
    "hdf5=1.10.6=nompi*" "cuda-version=13.0" cuda-nvrtc libnvjitlink
cd "$prefix/lib"
ln -sf libhdf5.so.103 libhdf5_serial.so.103
ln -sf libhdf5_hl.so.100 libhdf5_serial_hl.so.100
echo "k-Wave libraries in $prefix/lib"
