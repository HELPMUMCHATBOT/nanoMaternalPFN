# Reassemble the exact complete statistical-review ZIP

The full package exceeds the connected GitHub upload size for a single Git blob, so it is stored byte-for-byte in two numbered parts. **All constituent files are also available individually** in the parent directories.

From this `packages/` directory, on macOS or Linux:

```bash
cat nmpfn_complete_statistical_review_figures.zip.part01 \
    nmpfn_complete_statistical_review_figures.zip.part02 \
    > nmpfn_complete_statistical_review_figures.zip
shasum -a 256 nmpfn_complete_statistical_review_figures.zip
```

Expected SHA256: `f4a5d2adb41719303e9e501aa7c2e0d0a3c742612153e49f202b19b2f910d99f`

This reassembly does not require AWS access or any additional experiment run. The source ZIP is unchanged; the parts are just byte ranges.
