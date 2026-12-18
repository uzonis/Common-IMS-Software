# Direct compressed HDF5 streaming

The converter writes continuous and centroid spectra in pixel chunks to the
selected HDF5 datasets. It flushes each pixel block before reporting progress
and renames the partial file after successful finalization. Failure or
cancellation parks incomplete files under `_failed_exports`.

## V3 worker compression

Each V3 worker process opens its own native acquisition reader. It decodes
uint64 spectra and applies the configured crop, alignment and peak integration.
For a compressed export, the worker stores the pixel block in a temporary
HDF5 file in RAM. The file uses the final intensity datasets' chunk shapes,
types and filters. The worker sends the finished compressed chunks, their
filter masks and TIC summaries to the writer, then releases the in-memory file.

The parent writes each result to its pixel coordinates as soon as the result
arrives. It installs the compressed intensity chunks with HDF5 direct chunk
writes. It writes the per-pixel TIC values and accumulates the bin-by-bin sums
to form the layer's `tic_spectra`. Each exported layer has its own TIC image
and sum spectrum. The final file is self-contained.

At most one block per worker is in flight. Memory depends on the number of
worker processes, the pixel chunk size and the spectrum width. Every worker
needs room for the uncompressed block it is processing. The last block can
contain fewer pixels than the configured size.

V3 Single reader uses one worker process. Select Multi reader to set the
number of concurrent workers. To run a compressed export with four workers:

```powershell
Run_V3_Converter.bat convert input.meta -o output --v3-reader-mode multi --workers 4 --image-chunk-size 80 --continuous --no-peak-picking --compress --compression gzip --compression-level 4
```

For Linux, use `sh Run_Converter.sh` as the launcher. See [Reader mode and
image chunk size](READER_SETTINGS.md).

## BIF6 worker processes

The supplied compact reader maps the file once in each process. It reads
bounded pixel spans from the mapped planes. The converter reuses the source
sum spectrum across reader instances while its file signature matches.
The source sum uses uint64 reductions and up to four reader threads within
the configured CPU limit.

Set CPU workers in the GUI or use `--workers` in the CLI for BIF6. With more
than one worker and at least two output chunks, BIF6 workers read batches of
preintegrated mass images and prepare HDF5 chunks and TIC sums in RAM. The
final writer installs them in pixel order, so floating-point layer TIC sums
follow the same reduction order as the serial export. This also handles
uncompressed output.

Each worker batch may hold multiple HDF5 chunks. The image chunk size still
sets the HDF5 chunk size. BIF6 progress advances after the batch is flushed.
The output records the worker count in `bif6_worker_processes`. The source
metadata and sum-spectrum scan run in the main process before export.

## Other export paths

imzML, canonical HDF5 and uncompressed V3 exports use the regular stream
writer. imzML reads its spectra through one parser in the converter process.
