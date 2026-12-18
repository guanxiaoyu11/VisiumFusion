# VisiumFusion

Spatial gene expression prediction from nanopore current, cDNA sequence and histology. The model predicts Mbp, Plp1 and Snap25 in 8 µm mouse brain bins. This repository includes the training pipeline, the data behind the manuscript figures and the plotting code.

## Reproduce all figures

Use Python 3.10 or newer in this directory. A CPU is sufficient for plotting.

    python -m venv .venv
    # Linux or macOS
    source .venv/bin/activate
    # Windows PowerShell users can instead run .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python reproduce.py

The script writes five main figures, fourteen supplementary figures and twelve supplementary tables to build/. PDF is the common figure format. The original tables are in data/ and the compact exports are in tables/. make_tables.py refreshes the selected GO and spatial tables. All figure inputs are local. The model weights and sequencing files are only needed for new inference or training.

## Figure index

| Figure | Code in figures/ | Input or exported table |
|---|---|---|
| 1 | architecture.py | data/architecture.csv documents the schematic, data/tissue_hires_image.png provides the tissue example |
| 2 | comparison.py | data/scores.csv and data/ablation.csv |
| 3 | regional.py and mapping.py | tables/regions.csv, tables/FigS14.csv, data/bin_data.csv |
| 4 | ontology.py | data/enrichment.csv, tables/Fig4.csv |
| 5 | ontology.py | data/enrichment.csv, tables/Fig5.csv |
| S1 | supplement.py | coverage.csv and bin_data.csv |
| S2 | supplement.py | bin_data.csv |
| S3 | supplement.py | scores.csv and ablation.csv |
| S4–S5 | supplement.py | bin_data.csv and archived predictions |
| S6 | supplement.py | archived coordinates and predictions |
| S7–S8 | supplement.py | archived gates and masking effects |
| S9–S10 | supplement.py | enrichment.csv |
| S11 | supplement.py | bin_data.csv and archived predictions |
| S12 | supplement.py | enrichment.csv, core_genes column |
| S13 | mapping.py | tables/FigS13.csv |
| S14 | mapping.py | tables/FigS14.csv |

The twelve TableS files correspond to sections S1–S12. S13 and S14 are the spatial maps formerly shown as Figures 3 and 4. The previous Figures 5–7 now appear as Figures 3–5. Running regional.py through reproduce.py also runs its comparison and mapping imports. The waveform and base letters in Fig. 1 are illustrations. The architecture drawing uses fixed labels. Update the drawing and architecture.csv together when the model changes.

## Data interpretation

The supplied summary benchmark has full-model test MSE 3.3269. Figure 2 and S3 read those aggregate scores. The repository contains the reported comparator values. Individual baseline training runs and their predictions are unavailable.

The archived checkpoint has test MSE 3.5269. data/train_lowmem_20261203_162039.csv contains 1,024 rows. The columns id, x and y are bin ID and high-resolution image pixel coordinates. Mbp, Plp1 and Snap25 are observed log-normalized expression. p1, p2 and p3 are predictions in the same order. S, Q and I are softmax gate weights for signal, sequence and histology. dS, dQ and dI give masked minus unmasked MSE after renormalizing the other weights. Positive values indicate that removing that modality increased error. The upper, middle and lower regions are coordinate bands. data/bin_data.csv contains train, validation and test rows in order, 1,024 per partition. Preserve row order. The gene-level diagnostics and the predicted GO associations use the archived run.

## Training and inference

The WSL pipeline expects samtools on PATH. Install GPU-compatible PyTorch and the optional dependencies in requirements-model.txt. Supply local DNABERT-2-117M and UNI2-h weights from their authors. Only enable --trust-local-code after reviewing the local DNABERT implementation. The original scripts expect a compatible transformers installation and a DuckDB version that can read the database.

    python model/prepare_pbc44593.py --root /path/to/visium_hd_2025.06 --out /path/to/dataset
    python model/train_visium.py --db /path/to/dataset/dataset.duckdb --lm-dir /path/to/DNABERT-2-117M --uni-checkpoint /path/to/UNI2-h/pytorch_model.bin --trust-local-code --device cuda --bins-per-split 1024 --batch-size 2 --epochs 100 --out /path/to/run
    python model/export.py /path/to/run

The input root should contain filtered_feature_bc_matrix.h5, barcode_mappings.parquet, tissue_positions.parquet, flowcells/calls.sup.bam, flowcells/bam/SAMPLE_S1_L001.tagged.bam and flowcells/PBC44593/pod5/. Use --image and --scale for local spatial assets. Export reads paths stored in the run and database and assumes a CUDA device with sufficient memory. Changing input file membership or partitions changes the estimates. The archived 50-file run and updated aggregate scores are separate experiments.

## GO workflow

The precomputed enrichment table is sufficient for plotting. For a new discovery analysis use the go/ folder as working directory. Set VISIUM_ROOT to the spatial matrix directory and VISIUM_DB to the database file. Run matrix.py, overlap.py, fetch.py, go.py, test.py and report.py in order. These steps use the study-specific 292,451 training bins, 1,024 test IDs, 731 blocks of 400 bins plus 51 fixed locations, seed 42 and 4,999 permutations. Recheck block counts for other datasets. The analysis is specific to mouse symbols. fetch.py uses the current GO release. The archived analysis used MGI annotations generated 21 May 2026 and GO basic dated 26 July 2026. To match those versions supply the corresponding mgi.gaf.gz and go.obo instead of running fetch.py. Preserve the archived CSV before replacing any inputs.

## Sources

- Oxford Nanopore Technologies, Visium HD 3' mouse brain, visium_hd_2025.06. https://epi2me.nanoporetech.com/visium_hd_2025.06/
- Gene Ontology Consortium and Mouse Genome Informatics. https://geneontology.org/
- DNABERT-2. https://huggingface.co/zhihan1996/DNABERT-2-117M
- UNI2-h. https://huggingface.co/MahmoodLab/UNI2-h

The original dataset, annotations and pretrained models retain their respective terms. Cite the original resources when reusing them.
