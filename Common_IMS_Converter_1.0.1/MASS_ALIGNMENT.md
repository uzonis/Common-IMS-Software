# Reference-based mass alignment

Choose a fixed reference and select its lock peaks. Candidates in each moving
summed spectrum are matched by local reference-shape correlation within the
chosen m/z tolerance. **Minimum correlation** and **Correlation margin**
control the score cutoff and the minimum separation from a competing peak.
Their defaults are 0.80 and 0.03.

Each accepted match uses a quadratic fit to the measured maximum bin and
its two immediate neighbors in both spectra. The fractional-bin difference
between the refined apices shifts the selected reference marker to its
corresponding location in the moving spectrum. The reference m/z stays
fixed. Recipes record both measured maximum bins and refined apex bins,
with `reference_relative_quadratic_apex` as the position method.

The default **Polynomial (quadratic)** option fits all accepted landmark pairs
equally with a global degree-two least-squares mapping. At least three distinct,
ordered pairs are required. With exactly three pairs the curve interpolates
them; more pairs generally have nonzero regression residuals. The **Linear**
option retains a single-lock offset or multi-lock affine least-squares fit.

For stable polynomial arithmetic the stored mapping uses

    u = (observed_mz - normalization_center) / normalization_scale
    corrected_mz = observed_mz + c0 + c1*u + c2*u*u

The center and scale come from the outer observed locks; [c0,c1,c2] are stored
under polynomial_coefficients. The same quadratic is evaluated outside the
lock range. Positive slope is checked analytically over the full processing
range, and the GUI retains its 20% maximum scale-deviation rejection and
fit-residual tolerance checks. Matching/fitting checks do not establish
absolute mass accuracy. Inspect known peaks excluded from the fit.

After correcting coordinates, intensities are linearly interpolated onto the
reference grid. The acquisition-level map is reused for every pixel; it is
not estimated independently per pixel. The selected reference remains fixed.
No initial cross-file resampling occurs when loading equal-length profile bins.
Explicit alignment can change peak shape and integrated intensity.

The working m/z axis uses float32. Counts use uint64 in the preview and exports.
Each interpolation rounds to the nearest integer with ties to even. The C
kernel preserves all input count bits when computing the result. Missing edge
bins have a separate validity mask. Older recipes replay on the float32 axis
using the same integer rounding policy.

Choose **Edit calibration coefficients** to edit the slope and intercept
of an existing linear calibration or the three normalized coefficients of
a quadratic. The aligner replays that spectrum from its original data with
the updated coefficients. Use **Undo** to restore the previous calibration.
**Use alignment and close** applies the edited operation to the converter.
Save the recipe for repeatable conversion. Polynomial recipes use format
V3_SUMSPECTRA_ALIGNMENT_RECIPE_POLYNOMIAL/version 4. Linear recipes retain
V3_SUMSPECTRA_ALIGNMENT_RECIPE/version 2. These are the supported recipe formats.
Versions 0.7.7 polynomial recipes remain compatible. CLI replay uses --alignment.

The degree is fixed at two. No high-degree control or robust/outlier-resistant
regression is introduced. A smooth quadratic cannot exactly reverse every
discrete insertion in an intentional inserted-bin test.
