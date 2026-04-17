# AViC-PhyGen-v1: Automated Virus Classification and Phylogenetic Generation

AViC-PhyGen-v1 is an automated end-to-end pipeline designed for rapid viral classification and phylogenetic analysis, using Newcastle Disease Virus (Orthoavulavirus 1) as a primary proof-of-concept. The system integrates a hybrid CNN-BiLSTM model for gene identification with a deterministic "Min-Max" tree simplification algorithm.

--------------------------------------------------------------------------------------------------------------------------------------------------------------------

# 📜 Citation & Licensing
## Research Use

If you use this software or the methodology described herein for your research, please cite our paper:

    Ansar Yousif, et al. "Automated Virus Classification and Phylogenetic Tree Generation" (2026).
    (Will be edited soon to have the correct citation)

## Commercial Use

For any commercial applications or licensing inquiries, please contact the lead developer:

    Name: Ansar Yousif

    Email: ansar.3a.yousif@gmail.com

--------------------------------------------------------------------------------------------------------------------------------------------------------------------

# 🚀 Getting Started
## Installation

To ensure the system functions correctly, you must download all files in this repository and maintain the original folder structure. The system relies on specific relative paths for models, precomputed tree files, and bioinformatics tools.

    Clone the repository:
    Bash

    git clone https://github.com/ansar0yousif/AViC-PhyGen-v1.git
    cd AViC-PhyGen-v1

    Install dependencies (Requires Python 3.11):
    Bash

    pip install -r requirements.txt

## Server Deployment

The API is built using FastAPI. For public or remote access, it is recommended to run it through a tunneling service like Ngrok.

    Run the FastAPI server:
    Bash

    uvicorn main:app --reload

    Expose the port via Ngrok:
    Bash

    ngrok http 8000

----------------------------------------------------------------------------------------------------------------------------------------------------------------------

# 🛠 API Endpoints & Usage

## The system operates through several key endpoints. You can access the interactive documentation at http://localhost:8000/docs.
### 1. Classification & Phylogeny Pipeline

    Endpoint: /classify_and_phylogeny/

    Method: POST

    Input Type: Form Data

    Parameters:

        sequence: The raw nucleotide sequence (String).

        metadata_1: User-defined name for the sequence.

    ⚠️ Note: Currently, the option for inputting a sequence via a FASTA file upload is undergoing maintenance and requires fixes. Please use the raw sequence string input for stable results. This endpoint is expected to take ~15 minutes to finish.

### 2. Tree Simplification (Phase 1)

    Endpoint: /simplify_1/

    Method: POST

    Description: Performs "Min-Max" diversity-preserving pruning to reduce the global tree while keeping ancestral and most-diverged representatives.

    Download Results: Use /download_simplify_1/ to get the .nwk and metadata files as a ZIP.

### 3. Metadata-Driven Refinement (Phase 2)

    Endpoint: /simplify_2/

    Method: POST

    Parameters:

        filter_type: "Latest" (Temporal) or "Country" (Spatial).

        value: The number of strains (N) or the specific Country name.

    Description: Refines the query's immediate neighborhood based on epidemiology.

    Download Results: Use /download_simplify_2/ for the final publication-quality outputs.

---------------------------------------------------------------------------------------------------------------------------------------------------------------------

# ⚠️ Known Issues

    FASTA Upload: The file-based sequence input is currently unstable. We recommend pasting the raw sequence into the text parameter.

    Hardware Requirements: While designed for standard hardware, phylogenetic placement (IQ-TREE) may take 10-15 minutes depending on CPU thread availability.

--------------------------------------------------------------------------------------------------------------------------------------------------------------------

# 📂 Repository Structure

    /model: Contains the trained CNN-BiLSTM .keras file and k-mer tokenizers.

    /tree files: Precomputed "Gold Standard" ML backbone and metadata CSVs.

    /tools: Binaries for MAFFT, IQ-TREE, and TrimAl.

    main.py: The FastAPI application core.
