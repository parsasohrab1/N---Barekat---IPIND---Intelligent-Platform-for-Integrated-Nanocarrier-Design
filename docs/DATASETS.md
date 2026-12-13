# Bundled public datasets

These are source datasets included to make the project's public-data work reproducible and to provide measured LNP formulation properties for future validation. The CSV files are kept as published; they are not synthetic training data.

| Dataset | File | Records | Measurements and role | Source and license |
|---|---|---:|---|---|
| LANTERN / AGILE HeLa | [`data/external/AGILE.csv`](../data/external/AGILE.csv) | 1,100 | Ionizable-lipid SMILES and experimental HeLa transfection-efficiency target. This is the data source used by the existing public benchmark. | [LANTERN repository at pinned commit](https://github.com/AsalMehradfar/LANTERN/tree/11240f29ef92323649ae60d177b21df77e2d428b), MIT License. |
| LNP Atlas | [`data/external/lnp_atlas/LNP_Atlas_DB_202509_v1.csv`](../data/external/lnp_atlas/LNP_Atlas_DB_202509_v1.csv) | 1,092 | Literature-curated multi-component formulations; measured particle size (1,049 rows), PDI (744), zeta potential (326), and encapsulation efficiency (639), among other fields. Useful for real-property analysis. | [Zenodo record](https://doi.org/10.5281/zenodo.17243733), [paper](https://doi.org/10.1038/s41597-025-06456-w), CC BY 4.0. Attribute Seo, Song, and Baek (2025). |

## Integrity and provenance

| File | Pinned source | Size | SHA-256 |
|---|---|---:|---|
| `data/external/AGILE.csv` | LANTERN commit `11240f29ef92323649ae60d177b21df77e2d428b`, `data/AGILE.csv` | 80,719 bytes | `d0ecfd94ec40a7f013af546113520175e70f78045af1798673c2680fe6f23c54` |
| `data/external/lnp_atlas/LNP_Atlas_DB_202509_v1.csv` | Zenodo record `17243733`, file `LNP_Atlas_DB_202509_v1.csv` | 1,785,032 bytes | `624ba8424cc89855251ff20d8a3edf81f36e87a89b0f8c789c375860bbe83cb0` |

The LNP Atlas source file's Zenodo MD5 is `f77ec01fe88e16f558c09c41bcc10610`. Its non-UTF-8 source bytes are preserved; when reading it with Python, use an encoding such as `cp1252` rather than silently dropping undecodable characters. The AGILE file has one header line plus 1,100 records.

## Use and limits

- The AGILE endpoint is transfection efficiency. It does not validate particle size, zeta potential, loading, or cytotoxicity.
- LNP Atlas rows describe whole formulations with multiple lipid components and literature-specific assay conditions. A formulation is not a single molecule. Do not flatten its component SMILES into one molecule or assign a fabricated `molecule_id`.
- LNP Atlas is imported as public experimental evidence and has now been evaluated under a frozen paper-grouped protocol; see [`r4_lnp_atlas_evaluation.json`](r4_lnp_atlas_evaluation.json). The first run found no DOI or exact-formulation overlap, but did **not** show robust improvement after the 10-result update. R4 remains unmet.
- The Atlas paper notes that measurements originate from different publications; protocols and reporting conventions can vary. Preserve source, publication, and assay metadata when deriving a model-ready table.

The files are intentionally raw. The registered AGILE benchmark remains reproducible with:

```bash
python -m ipind2.benchmarking.public --csv data/external/AGILE.csv
```
