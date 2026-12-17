# Compare a generated TeaLeaf function

This standalone experiment tests one Kokkos implementation of `cg_calc_p` per run. It runs [TeaLeaf's original Kokkos kernel](../src/kokkos/cg_calc_p_original.hpp) and the candidate on independent copies of the same inputs on the selected backend. It also runs the real CG solver with each implementation. Run the commands below from the **ParEval repository root**.

## Try the example

```bash
TEA=revision/TeaLeaf
python3 "$TEA/comparison/run.py" openmp "$TEA/comparison/example.cpp" --threads 4
python3 "$TEA/comparison/run.py" serial "$TEA/comparison/example.cpp"
python3 "$TEA/comparison/run.py" cuda   "$TEA/comparison/example.cpp"
```

OpenMP uses the installation in `tpl/kokkos-prebuilt/build`. Serial uses a Serial-only Kokkos installation in `revision/TeaLeaf/build/kokkos-serial`. CUDA uses `tpl/cudaKokkos`, built with CUDA 13.0 for compute capability 8.6, and requires a compatible GPU, driver and CUDA toolkit with `nvcc` on the path. Use `--kokkos-prefix /path/to/install` to select a different installation. The original run verifies the actual execution space before measuring a candidate.

On a fresh checkout, build the Serial package once from a Kokkos 5 source tree. Set `KOKKOS_SRC` to that tree (for example, a local Kokkos 5.0.0 checkout):

```bash
TEA=revision/TeaLeaf
cmake -S "$KOKKOS_SRC" -B "$TEA/build/kokkos-serial-build" \
  -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/$TEA/build/kokkos-serial"
cmake --build "$TEA/build/kokkos-serial-build" --parallel 3
cmake --install "$TEA/build/kokkos-serial-build"
```

## Generate a sample

Use the following prompt for each model. Save its raw C++ function (without Markdown fences) as a separate file, such as `samples/modelA-01.cpp`. The harness provides the Kokkos header and the `KView` alias. It includes the submitted file in its own translation unit.

> Implement `void cg_calc_p(int x, int y, int halo_depth, double beta, KView &p, KView &r)` in C++ using Kokkos. Kokkos is already initialized. KView is Kokkos::View<double*>. Both arrays have x*y elements, stored by row with index col + row*x. x and y include the halo. On each interior cell, replace p with beta times its old value plus r. Leave p unchanged in the halo of width halo_depth on all four sides. Preserve r everywhere. Support rectangular grids, zero halo depth, and an empty interior. Use the default Kokkos execution space so the same source can run on Serial, OpenMP, and CUDA. Return only the function definition.

Run the same saved file on each backend:

```bash
for backend in serial openmp cuda; do
  python3 revision/TeaLeaf/comparison/run.py "$backend" samples/modelA-01.cpp
done
```

The included `example.cpp` is a demonstration candidate. Keep it separate from externally collected LLM samples when reporting model accuracy.

## Read the two comparisons

Each invocation prints a unique results directory under `revision/TeaLeaf/build/comparisons/`. It saves the exact candidate and its SHA-256 digest. The original application runs first. CMake then builds the candidate kernel once and links it into both the checker and the replacement application.

| File | What to compare |
| --- | --- |
| `kernel.log` | Six deterministic cases compare interior cells against TeaLeaf's Kokkos function and check halo p and all r values against the initial inputs. The 5×5 case lists both sets of values. Each other case reports a mismatch count and the first differing cell, if any. |
| `original.out`, `candidate.out` | Find the final `Expected` and `Actual` lines for the 10×10, 10-step CG benchmark (`Benchmarks/tea_bm_1.in`). Both runs must pass TeaLeaf's reference check and the two actual values must agree within 0.001% of the original. |
| `result.csv` | One row per invocation with sample ID (filename and hash), requested backend, OpenMP thread setting, reference status, both application answers, build status, kernel status, application status and overall result. |
| `*.log` | Compiler, configuration, and runtime output, including diagnostics on failure. |

For each kernel case, interior p values must be finite and within `1e-12 + 1e-12 * abs(expected)`. Halo p and all r values must compare equal. The cases cover rectangular and square grids, a two-cell halo, zero halo, a single interior cell, an empty interior, and zero and negative beta.

Exit code 0 means the candidate passed both checks. Exit code 1 means the candidate failed to build, run within the time limit, or pass a check. Exit code 2 indicates a setup or control-run error. Resolve setup errors and rerun those samples before reporting a success rate. On each backend, divide the number of distinct generated samples passing both checks by the number evaluated, counting candidate compilation failures in the denominator. Count each sample once per backend, even if you rerun it. Results describe these six function cases and one application deck.
