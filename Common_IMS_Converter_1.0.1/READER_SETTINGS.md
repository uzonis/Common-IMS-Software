# Reader mode and image chunk size

The CPU workers setting and CLI `--workers` set the converter-wide CPU
affinity during conversion. With a value of 1, all conversion threads and
worker processes share one logical CPU. With a value of 4, they share up
to four logical CPUs. The application uses the CPUs allowed by the operating
system at launch. A value of 0 chooses all but one of the available logical
CPUs when possible.

The GUI applies the limit to source loading and processing. Change the
setting between conversions or previews so each new task and its children
inherit the same limit. Reader modes and chunk counts can reduce the number
of workers that a format needs.

In the Settings page, under Image reading and streaming:

- **V3 reader mode: Single reader** is the factory default. One reader process
  serves regional peak-table generation and one reader process serves final
  conversion. The native decoder can still use internal threads.
- **Multi reader** uses the CPU worker setting (automatic or an explicit count),
  limited by available work. It applies to both regional and final V3 reading.
  When compression is enabled for final V3 export, these workers also compress
  blocks and calculate their TIC sums.
- **BIF6 export** uses the CPU worker limit independently of the V3 reader
  mode. Workers prepare batches of HDF5 chunks in RAM. Progress advances after
  the writer flushes each batch.
- **Image chunk size: 100 pixels** is the factory default for final conversion
  of V3, BIF6, HDF5 and imzML. It counts flattened spatial pixels, not mass bins,
  bytes, image rows or the acquisition's original physical storage chunks.

The final chunk in each layer may contain fewer pixels. V3 chunks may be
smaller than a row or cross row boundaries. BIF6, HDF5 and imzML readers also honor the
configured pixel count. Regional grid/ROI sizes remain separate scientific
sampling settings; the new image chunk size controls final conversion batches.

The old control on the regional-processing page is removed. Native and
experimental_parallel were redundant choices in that build; only the two
reader modes above are shown now. Both use the ims_native C library for V3 file access and uint64 decoding.

Save current values as defaults persists both new settings. Restoring factory
defaults restores Single reader / 100 pixels. Old settings migrate safe to
single, and experimental_parallel/parallel_experimental/native/native_python
to multi. Only the new v3_reader_mode key is saved. Explicit old choices are
preserved by migration; a new installation starts in Single reader mode.
The older PeakPickingSettings.v3_region_reader_mode field remains as an API
compatibility field; export.v3_reader_mode is the shared setting in export plans.
The old safe-mode chunking environment override cannot make Single reader parallel.

Each V3 worker creates an in-memory HDF5 file for one compressed block and
returns the compressed chunks and TIC summaries. The final writer installs
the chunks and flushes before progress advances. HDF5 intensity chunks use
the configured pixel count on their pixel axis (limited by the image size).
The log reports the partial output filename and periodically reports written
pixel counts and file sizes. The compressed partial file is renamed only when
the output passes finalization. Flush hands data to the operating system;
it does not disable Windows caching or guarantee power-failure durability.

For wide mass spectra, pixel count still matters. In the reported acquisition,
100 × 362,494 × 8 bytes is about 277 MiB for one uint64 spectrum block.
Alignment, decoding and other arrays require additional memory. Single reader avoids
multiplying that workspace by 31 reader processes. Multi reader still uses more
RAM. Decrease Image chunk size if memory is constrained. Smaller chunks and
per-chunk flushes can trade throughput for lower memory and clearer write progress.

CLI examples (the same command accepts .meta, .BIF6, HDF5 or imzML inputs):

    Run_V3_Converter.bat convert input.meta -o output --v3-reader-mode single --image-chunk-size 100 --continuous --peak-picking
    Run_V3_Converter.bat convert input.meta -o output --v3-reader-mode multi --workers 4 --image-chunk-size 50 --continuous --peak-picking

Linux: substitute sh Run_Converter.sh for Run_V3_Converter.bat. The default
reader mode does not restrict HDF5/imzML reader implementations; their final
conversion uses the shared pixel-chunk setting. Compression selection, numeric
precision, file schema, Henderson peak methods, weighted centroid masses,
C alignment and local Python 3.14.10 setup are retained.

The V3 streaming stall policy is unchanged: a batch that does not return for
180 seconds fails the export and retains incomplete-file diagnostics.
