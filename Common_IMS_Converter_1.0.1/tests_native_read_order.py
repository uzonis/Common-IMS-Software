"""File-order batch reads in NativeExperiment.read_pixels.

Verifies that shuffled batch reads return input-order, bit-identical spectra,
merge byte-adjacent pixels into few sequential preads, and keep the
corrupt-index previous-pixel substitution policy.
"""
import os
import random
import tempfile

os.environ.setdefault("IMS_CONVERTER_NATIVE_READER", "1")

import numpy as np  # noqa: E402

import tests_staging_canonical_e2e as e2e  # noqa: E402
from converter.native_reader import NativeExperiment  # noqa: E402

W = H = 8


def main() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        meta_path = e2e.build_dataset(os.path.join(workdir, "ds"))
        exp = NativeExperiment(meta_path)
        try:
            coords = [(x, y) for y in range(H) for x in range(W)]
            idxs = [exp.pixel_index(x, y) for (x, y) in coords]
            truth = {p: np.asarray(exp.ReadSpectra(x, y)).copy() for p, (x, y) in zip(idxs, coords)}

            # 1) Shuffled order, serial and threaded: bit-identical, input order kept.
            rng = random.Random(1234)
            for threads in (1, 4):
                order = idxs.copy()
                rng.shuffle(order)
                order += order[:5]  # duplicates must also come back per request
                out = exp.read_pixels(order, threads=threads)
                assert len(out) == len(order)
                for got, p in zip(out, order):
                    assert got is not None, f"pixel {p} unexpectedly failed"
                    assert np.array_equal(got, truth[p]), f"pixel {p} mismatch (threads={threads})"

            # 2) Merged sequential preads: the synthetic layer is one chunk, so a
            # shuffled full read must collapse to a SINGLE pread covering the file.
            calls = []
            real_read = exp._read_block

            def spy(start, end):
                calls.append((start, end))
                return real_read(start, end)

            exp._read_block = spy
            order = idxs.copy()
            rng.shuffle(order)
            out = exp.read_pixels(order, threads=2)
            assert all(v is not None for v in out)
            assert len(calls) == 1, f"expected 1 merged pread, got {len(calls)}: {calls}"
            assert calls[0][0] == 0 and calls[0][1] == exp._spectra_size

            # Disjoint low/high pixel groups -> two ascending runs despite the
            # caller asking for the high group first.
            calls.clear()
            out = exp.read_pixels(idxs[48:] + idxs[:16], threads=1)
            assert all(v is not None for v in out)
            assert len(calls) == 2, f"expected 2 runs, got {calls}"
            assert calls[0][0] < calls[1][0]

            # read_spectra_batch honors input coordinate order.
            calls.clear()
            perm = coords.copy()
            rng.shuffle(perm)
            got = exp.read_spectra_batch([p[0] for p in perm], [p[1] for p in perm])
            for spec, (x, y) in zip(got, perm):
                assert np.array_equal(spec, truth[exp.pixel_index(x, y)])

            # 3) Corrupt trailing index entry (real acquisition bug): the last
            # pixel must still substitute the previous pixel through the batch path.
            exp._idx = exp._idx.copy()
            exp._idx[-1] = exp._idx[-2] - 5
            out = exp.read_pixels([idxs[-1], 0], threads=1)
            assert out[0] is not None, "corrupt last pixel was not substituted"
            assert np.array_equal(out[0], truth[idxs[-2]]), "substituted wrong pixel"
            assert np.array_equal(out[1], truth[0])
        finally:
            exp.Dispose()
    print("native file-order batch read tests passed")


if __name__ == "__main__":
    main()
