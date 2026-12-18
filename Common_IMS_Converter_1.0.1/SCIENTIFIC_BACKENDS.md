# Scientific backends

NumPy/SciPy provide numerical processing, h5py HDF5, pyimzML imzML,
Matplotlib the GUI spectrum plots, and pandas/openpyxl table export/import.
hdf5plugin supplies optional compression algorithms. pytest is a test extra.

V3 metadata/calibration and tile/chunk I/O use Python NativeExperiment.
ctypes loads the project's ims_native DLL/SO for checked zlib/Fibonacci decoding,
with Python fallback. The vendor .NET assembly and its runtime are not used.
Export float64 is not a promise that all existing processing runs in float64.
