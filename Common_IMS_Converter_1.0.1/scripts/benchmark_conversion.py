#!/usr/bin/env python3
"""Benchmark converter compression, worker limits, and HDF5 image chunk size."""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 ** 2

COLUMNS = (
    "run", "repeat", "compression", "level", "requested_workers",
    "peak_child_processes", "pixels_per_chunk", "seconds", "peak_tree_rss_mib",
    "hdf5_files", "hdf5_bytes", "uncompressed_bytes", "compression_ratio",
    "status", "exit_code", "log",
)


@dataclass(frozen=True)
class Compression:
    name: str
    level: int | None = None

    def arguments(self):
        if self.name == "none":
            return ["--no-compress"]
        options = ["--compress", "--compression", self.name]
        if self.level is not None:
            options.extend(["--compression-level", str(self.level)])
        return options


def compression_option(text):
    name, separator, level = text.lower().partition(":")
    if name in {"none", "lzf"}:
        if separator:
            raise argparse.ArgumentTypeError(f"{name} has no compression level.")
        return Compression(name)
    if name not in {"gzip", "zstd", "bitshuffle_zstd", "blosc2_zstd"}:
        raise argparse.ArgumentTypeError(f"Unknown converter compression filter: {name}")
    try:
        effort = int(level) if separator else 4
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Compression levels must be integers in 1–9.") from exc
    if not 1 <= effort <= 9:
        raise argparse.ArgumentTypeError("Compression levels must be in 1–9.")
    return Compression(name, effort)


def positive_int(text):
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def default_converter_python():
    executable = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return executable if executable.is_file() else Path(sys.executable)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description="Measure conversion time, process-tree RSS, and HDF5 compression.",
        epilog="Pass fixed conversion options after --, for example -- --mass-min 100 --mass-max 200.",
    )
    parser.add_argument("input", type=Path, help="One .meta, .imzML, .BIF6, or canonical HDF5 input")
    parser.add_argument("--out", type=Path, required=True, help="New directory for results and logs")
    parser.add_argument("--compression", nargs="+", type=compression_option, metavar="FILTER[:LEVEL]",
                        default=[Compression("gzip", 1), Compression("gzip", 4), Compression("gzip", 9)],
                        help="Default: gzip:1 gzip:4 gzip:9. A matching uncompressed run is included.")
    parser.add_argument("--skip-uncompressed", action="store_true",
                        help="Run compressed configurations only. Leave the compression ratio blank.")
    parser.add_argument("--workers", nargs="+", type=positive_int, default=[1, 4],
                        help="Converter-wide logical CPU limits (default: 1 4)")
    parser.add_argument("--chunk-pixels", nargs="+", type=positive_int, default=[50, 100],
                        help="Pixels per written image chunk (default: 50 100)")
    parser.add_argument("--repeat", type=positive_int, default=1, help="Repeats per configuration")
    parser.add_argument("--sample-ms", type=positive_int, default=100, help="RAM sample interval in ms")
    parser.add_argument("--keep-outputs", action="store_true", help="Keep every successful HDF5 output")
    parser.add_argument("--converter-python", type=Path, default=default_converter_python(),
                        help="Converter Python executable (defaults to the local .venv, then this Python)")
    if "--" in argv:
        split = argv.index("--")
        options, converter_options = argv[:split], argv[split + 1:]
    else:
        options, converter_options = argv, []
    args = parser.parse_args(options)
    args.input = args.input.resolve()
    args.converter_python = args.converter_python.absolute()
    if not args.input.is_file():
        parser.error(f"Input is missing: {args.input}")
    if not args.converter_python.is_file():
        parser.error(f"Converter Python executable is missing: {args.converter_python}")
    args.out = args.out.resolve()
    compressions = args.compression
    if args.skip_uncompressed:
        compressions = [item for item in compressions if item.name != "none"]
        if not compressions:
            parser.error("--skip-uncompressed requires at least one compressed setting.")
    else:
        compressions = [Compression("none"), *compressions]
    args.compression = list(dict.fromkeys(compressions))
    args.workers = list(dict.fromkeys(args.workers))
    args.chunk_pixels = list(dict.fromkeys(args.chunk_pixels))
    return args, converter_options


def converter_command(args, extra, output, compression, workers, chunk_pixels):
    return [
        str(args.converter_python), "-B", "-m", "converter", "convert", str(args.input),
        "--continuous", "--no-peak-picking", "--no-export-peak-table",
        "--layers", "all", "--mass-min", "", "--mass-max", "", "--precision", "float32",
        "--continuous-storage", "combined", "--centroid-storage", "combined",
        *extra,
        "--output", str(output), "--workers", str(workers),
        "--v3-reader-mode", "single" if workers == 1 else "multi",
        "--image-chunk-size", str(chunk_pixels),
        *compression.arguments(),
    ]


def sample_tree(parent, psutil):
    try:
        children = parent.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    resident_bytes = 0
    for process in [parent, *children]:
        try:
            resident_bytes += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return resident_bytes, len(children)


def stop_tree(parent, psutil):
    try:
        processes = [*reversed(parent.children(recursive=True)), parent]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        processes = [parent]
    for process in processes:
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    _, survivors = psutil.wait_procs(processes, timeout=3)
    for process in survivors:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def measure(command, output, log_path, interval, psutil):
    environment = dict(os.environ, IMS_CONVERTER_LOG_DIR=str(output / "diagnostics"))
    with log_path.open("wb") as log:
        start = time.perf_counter()
        with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                parent = psutil.Process(proc.pid)
            except psutil.NoSuchProcess:
                return proc.wait(), time.perf_counter() - start, 0, 0
            peak = peak_children = 0
            try:
                while True:
                    resident, children = sample_tree(parent, psutil)
                    peak = max(peak, resident)
                    peak_children = max(peak_children, children)
                    try:
                        exit_code = proc.wait(timeout=interval)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                stop_tree(parent, psutil)
                raise
            return exit_code, time.perf_counter() - start, peak, peak_children


def hdf5_outputs(output):
    """Use completed files listed by the converter, with a containment check."""
    manifests = list(output.glob("conversion_manifest_*.json"))
    if len(manifests) != 1:
        raise ValueError(f"Expected one conversion manifest in {output}")
    entries = json.loads(manifests[0].read_text(encoding="utf-8"))["outputs"]
    paths = []
    for entry in entries:
        path = Path(entry).resolve()
        if path.parent != output or path.suffix.lower() not in {".h5", ".hdf5"} or not path.is_file():
            raise ValueError(f"Unexpected conversion output: {path}")
        paths.append(path)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("The manifest must list distinct completed HDF5 files.")
    return paths


def run_benchmark(args, converter_options, psutil):
    args.out.mkdir(parents=True, exist_ok=False)
    results = args.out / "results.csv"
    (args.out / "benchmark.json").write_text(json.dumps({
        "input": str(args.input),
        "converter_python": str(args.converter_python),
        "converter_options": converter_options,
        "workers": args.workers,
        "chunk_pixels": args.chunk_pixels,
        "compression": [vars(item) for item in args.compression],
        "repeat": args.repeat,
        "sample_ms": args.sample_ms,
        "keep_outputs": args.keep_outputs,
    }, indent=2) + "\n", encoding="utf-8")
    n_runs = args.repeat * len(args.workers) * len(args.chunk_pixels) * len(args.compression)
    print(f"{n_runs} conversions. CSV output: {results}", flush=True)
    number = failures = 0
    with results.open("w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, fieldnames=COLUMNS)
        table.writeheader()
        for repeat, workers, chunk_pixels in product(range(1, args.repeat + 1), args.workers, args.chunk_pixels):
            uncompressed_bytes = None
            for compression in args.compression:
                number += 1
                name = f"run_{number:03d}"
                output = args.out / name
                output.mkdir()
                log_path = output / "converter.log"
                command = converter_command(args, converter_options, output, compression, workers, chunk_pixels)
                (output / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
                code, seconds, peak_rss, children = measure(
                    command, output, log_path, args.sample_ms / 1000, psutil,
                )
                files = []
                size = None
                if code == 0:
                    try:
                        files = hdf5_outputs(output)
                        size = sum(path.stat().st_size for path in files)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        print(f"{name}: {exc}", file=sys.stderr, flush=True)
                ok = bool(files) and size is not None and size > 0
                ratio = None
                if ok:
                    if compression.name == "none":
                        uncompressed_bytes = size
                    if uncompressed_bytes is not None:
                        ratio = uncompressed_bytes / size
                else:
                    failures += 1
                table.writerow({
                    "run": name, "repeat": repeat, "compression": compression.name,
                    "level": compression.level, "requested_workers": workers,
                    "peak_child_processes": children, "pixels_per_chunk": chunk_pixels,
                    "seconds": f"{seconds:.3f}",
                    "peak_tree_rss_mib": f"{peak_rss / MIB:.2f}" if peak_rss else None,
                    "hdf5_files": len(files) if ok else None, "hdf5_bytes": size,
                    "uncompressed_bytes": uncompressed_bytes,
                    "compression_ratio": f"{ratio:.6f}" if ratio is not None else None,
                    "status": "ok" if ok else "failed", "exit_code": code,
                    "log": str(log_path.relative_to(args.out)),
                })
                handle.flush()
                label = compression.name if compression.level is None else f"{compression.name}:{compression.level}"
                if ok:
                    print(f"[{number}/{n_runs}] {label}, {workers} workers, {chunk_pixels} pixels: "
                          f"{seconds:.2f} s, {peak_rss / MIB:.1f} MiB peak RSS, "
                          f"{size / MIB:.2f} MiB HDF5"
                          + (f", {ratio:.2f}x compression" if ratio is not None else ""), flush=True)
                    if not args.keep_outputs:
                        for path in files:
                            path.unlink()
                else:
                    print(f"[{number}/{n_runs}] Failed. See {log_path}", file=sys.stderr, flush=True)
    return 1 if failures else 0


def main(argv=None):
    args, converter_options = parse_arguments(list(sys.argv[1:] if argv is None else argv))
    try:
        import psutil
    except ImportError:
        print(f'Install psutil in the benchmark Python with "{sys.executable}" -m pip install psutil',
              file=sys.stderr)
        return 2
    try:
        return run_benchmark(args, converter_options, psutil)
    except FileExistsError as exc:
        print(f"Use a new output directory. {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Benchmark stopped. Completed rows and logs are saved.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
