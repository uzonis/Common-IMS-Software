# Common IMS Converter v1.0.1 command line

Use Python 3.14.x, preferably the offered folder-local environment. The Windows
launcher and Linux launcher accept the same CLI arguments as python -m converter.
The installed command is `common-ims-converter`.

    python -m converter version
    python -m converter info "input.meta"
    python -m converter convert --help
    python -m converter validate "output.h5"

Export compressed continuous and centroid files:

    python -m converter convert "input.meta" -o "output" --continuous --peak-picking --precision float64

Replay a saved alignment on all inputs that define the reference grid:

    python -m converter convert "moving.meta" "reference.meta" -o "output" --reference "reference.meta" --alignment "recipe.json" --continuous --no-peak-picking

The input arguments also accept canonical .h5/.hdf5 and .imzML sources.
--precision float16|float32|float64 now controls m/z axes only. Counts and both
TIC arrays always use uint32 with nearest-integer rounding (ties to even).
Invalid/negative/overflowing counts fail clearly. See COUNT_STORAGE.md.
Use --image-chunk-size 100 for the default chunk size and --v3-reader-mode single
or multi to control V3 reading. The parent remains the only HDF5 writer.

Create polynomial or linear fits in the alignment window and save their recipe.
Recipe replay is the CLI alignment interface. No per-pixel refitting occurs.
The current C kernel reports ims_alignment 0.7.8 ABI2 and supports double-output
alignment. Set IMS_CONVERTER_ALIGNMENT_BACKEND=numpy for a reference comparison
or native to require C. Full generated argument help is in CLI_HELP.txt.


## ROI coordinate files

Use X, Y and Z column headers in CSV or XLSX, or use one column of XYZ triples.
Quote triples in CSV. Set `--roi-coordinate-base` to 0 or 1 to match the
pixel coordinate convention. Out-of-bounds or invalid coordinates are
reported by axis and row.
