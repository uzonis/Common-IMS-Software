"""Memory mapping and channel sums from the supplied compact BIF6 reader."""

from concurrent.futures import ThreadPoolExecutor
import operator
import os
from pathlib import Path
import struct

import numpy as np
from ..cpu_affinity import allowed_cpu_count


FILE_HEADER = struct.Struct("<6sHHH")
CHANNEL_HEADER = np.dtype([
    ("channel_id", "<u4"),
    ("mz", "<f4"),
    ("lower_mz", "<f4"),
    ("upper_mz", "<f4"),
])
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)


class BIF6FormatError(ValueError):
    """The file does not match the compact BIF6 layout."""


def _file_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class BIF6Reader:
    """Map the supplied reader's fixed-size [channel, y, x] records."""

    def __init__(self, path, *, workers=DEFAULT_WORKERS):
        workers = operator.index(workers)
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.path = Path(path).resolve()
        with self.path.open("rb") as stream:
            header = stream.read(FILE_HEADER.size)
            if len(header) != FILE_HEADER.size:
                raise BIF6FormatError("incomplete BIF6 file header")
            magic, channel_count, self.width, self.height = FILE_HEADER.unpack(header)
            if magic != b"\x00\x00BIF6":
                raise BIF6FormatError("unexpected BIF6 signature")
            if not (channel_count and self.width and self.height):
                raise BIF6FormatError("channel count, width, and height must be positive")

            record_dtype = np.dtype(CHANNEL_HEADER.descr + [
                ("counts", "<u4", (self.height, self.width)),
            ])
            stat = os.fstat(stream.fileno())
            expected_size = FILE_HEADER.size + channel_count * record_dtype.itemsize
            if stat.st_size != expected_size:
                raise BIF6FormatError(f"expected {expected_size:,} bytes from the header, found {stat.st_size:,} bytes")
            records = np.memmap(stream, dtype=record_dtype, mode="r", offset=FILE_HEADER.size,
                                shape=(channel_count,))

        self.file_signature = _file_signature(stat)
        self.workers = min(workers, channel_count, allowed_cpu_count())
        self._counts = records["counts"]
        self.channels = np.empty(channel_count, dtype=CHANNEL_HEADER)
        for field in CHANNEL_HEADER.names:
            self.channels[field] = records[field]
        self.channels.flags.writeable = False

    @property
    def flat_counts(self):
        """Return the mapped planes as [file channel, raster pixel] without copying."""
        return self._counts.reshape(len(self.channels), self.height * self.width)

    def sum_spectrum(self):
        totals = np.empty(len(self.channels), dtype=np.uint64)

        def sum_channels(channels):
            np.sum(self._counts[channels], axis=(1, 2), dtype=np.uint64, out=totals[channels])

        if self.workers == 1:
            sum_channels(slice(None))
        else:
            channel_count = len(self.channels)
            slices = [
                slice(i * channel_count // self.workers, (i + 1) * channel_count // self.workers)
                for i in range(self.workers)
            ]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for _ in pool.map(sum_channels, slices):
                    pass
        if self.file_signature != _file_signature(self.path.stat()):
            raise ValueError(f"BIF6 input changed while calculating the source sum: {self.path}")
        return totals

    def close(self):
        self._counts = None
