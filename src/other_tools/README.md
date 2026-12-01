# `src/other_tools`: classical phasing and imputation

Wrappers that run the phasers and imputers whose callsets GINC refines in the paper.

| File | Role |
|------|------|
| `launch_function.sh` | Shared helpers for phasing and imputation (source only) |
| `run_massive.sh` | Runs every phaser × imputer pair on one dataset |
| `bin/` | Tool binaries (not distributed; see below) |
| `genetic-map/` | Genetic maps in each tool's format (not distributed; see below) |

## Tools

The binaries are not included in this repository. Download the versions used in the paper and place them in `bin/` under these names, which `launch_function.sh` expects:

| Tool | Version | File in `bin/` | Source |
|------|---------|----------------|--------|
| Beagle | 5.5 (27Feb25.75f) | `beagle.27Feb25.75f.jar` | https://faculty.washington.edu/browning/beagle/beagle.html |
| Eagle | 2.4.1 | `eagle_v2.4.1` | https://alkesgroup.broadinstitute.org/Eagle/ |
| SHAPEIT5 | 5.1.1 | `shapeit_phase_common_staticv5.1.1` | https://github.com/odelaneau/shapeit5 |
| IMPUTE5 | 1.2.0 | `impute5_v1.2.0` | https://jmarchini.org/software/ |
| Minimac4 | 4.1.6 | `minimac4.1.6` | https://github.com/statgen/Minimac4 |

Beagle needs Java 8 or later. Put the GRCh38 genetic maps for the experiment's chromosome in `genetic-map/`: the PLINK-format maps from the Beagle site for Beagle (`beagle_chr{6,7,20}_b38.map`), the Eagle `genetic_map_hg38_withX` table split by chromosome (`eagle_chr{6,7,20}_b38.map`), and the SHAPEIT5 maps (`chr{6,7,20}.b38.gmap.gz`).

## Running

```bash
cd src/other_tools
chmod +x bin/*
export REF_PANEL=/path/to/panel.vcf.gz      # reference panel on the experiment window
export REF_GENOME=/path/to/GRCh38.fa
source launch_function.sh                   # defines the helpers only
bash run_massive.sh                         # see the script header for the dataset layout
```

Outputs follow the layout that `../evaluation.sh` and `../run_ginc.sh` read:

```text
{root}/{imputer}/{phaser}/{data_name}.vcf.gz
```
