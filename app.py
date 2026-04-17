from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Literal
import pickle
import numpy as np
import pandas as pd
from collections import defaultdict
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Bio import SeqIO, Phylo
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import subprocess
import os
import re
from datetime import datetime

app = FastAPI(title="AViC PhyGen")

# === Constants and Model Paths ===
MODEL_PATH = "model/best_model.keras"
KMER_INDEX_PATH = "model/kmer_to_index.pkl"
MAXLEN_PATH = "model/maxlen.txt"
LABELS = ["Random", "F", "P", "N", "M", "HN", "L"]
TOOLS_PATH = "tools"
TREE_FILES_PATH = "tree files"

METADATA_CSV = os.path.join(TREE_FILES_PATH, "f gene dataset no uncl.csv")

# === Load model and preprocessing objects on startup ===
model = load_model(MODEL_PATH)

with open(KMER_INDEX_PATH, "rb") as f:
    kmer_to_index = pickle.load(f)

with open(MAXLEN_PATH, "r") as f:
    maxlen = int(f.read().strip())

# === Helper Functions ===
RESULTS_DIR = "results"

def generate_run_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def validate_sequence(sequence: str, min_length: int = None):
    """
    Validate a nucleotide sequence for allowed characters and optional minimum length.
    
    Args:
        sequence (str): The nucleotide sequence to validate.
        min_length (int, optional): Minimum length requirement. If None, length is not checked.
    
    Returns:
        dict: A dictionary with 'status' ('success' or 'error') and 'message'.
    """
    sequence = sequence.strip().upper()

    # Check allowed characters
    if any(base not in {"A", "C", "T", "G", "N"} for base in sequence):
        return {
            "status": "error",
            "message": "Invalid characters in sequence. Allowed characters: A, C, T, G, N."
        }

    # Check length if required
    if min_length is not None and len(sequence) < min_length:
        return {
            "status": "error",
            "message": f"Sequence too short. Must be at least {min_length} bases."
        }

    return {"status": "success", "message": "Sequence is valid."}

def extract_f_gene_from_genome(genome_seq: str, runtime_id: str):
    genome_seq = genome_seq.upper().replace("\n", "").replace(" ", "")
    start_codon = "ATG"
    stop_codons = {"TAA", "TAG", "TGA"}

    # Prepare runtime folder
    results_dir = os.path.join("results", runtime_id)
    os.makedirs(results_dir, exist_ok=True)

    all_orfs_data = []
    f_gene_candidates = []

    for frame in range(3):
        i = frame
        while i < len(genome_seq) - 3:
            codon = genome_seq[i:i+3]
            if codon == start_codon:
                j = i + 3
                while j < len(genome_seq) - 3:
                    next_codon = genome_seq[j:j+3]
                    if next_codon in stop_codons:
                        orf_seq = genome_seq[i:j+3]

                        # Classify this ORF
                        result = classify_sequence(orf_seq)

                        # Prepare CSV row
                        row = {
                            "ORF start": i,
                            "ORF end": j + 3,
                            "Frame": frame,
                            "Length": len(orf_seq),
                            "Predicted label": result.get("predicted_label"),
                            "ORF sequence": orf_seq
                        }

                        # Add confidence values in the LABELS order
                        if "all_confidences" in result:
                            for label in LABELS:
                                row[f"{label} conf"] = result["all_confidences"].get(label)

                        all_orfs_data.append(row)

                        # Track F-gene candidates
                        if result.get("predicted_label") == "F":
                            f_gene_candidates.append({
                                "start": i,
                                "end": j+3,
                                "frame": frame,
                                "length": len(orf_seq),
                                "confidence": result["confidence"],
                                "sequence": orf_seq
                            })

                        break  # Stop scanning after first stop codon
                    j += 3
            i += 3

    # Save CSV
    df = pd.DataFrame(all_orfs_data)
    csv_path = os.path.join(results_dir, "orf_results.csv")
    df.to_csv(csv_path, index=False)

    if not f_gene_candidates:
        return {
            "status": "error",
            "message": "No ORF classified as F gene.",
            "csv_path": csv_path
        }

    # Pick highest-confidence F gene
    best_candidate = max(f_gene_candidates, key=lambda x: x["confidence"])

    return {
        "status": "success",
        "message": "F gene detected from genome.",
        "start": best_candidate["start"],
        "end": best_candidate["end"],
        "frame": best_candidate["frame"],
        "length": best_candidate["length"],
        "confidence": best_candidate["confidence"],
        "sequence": best_candidate["sequence"],
        "csv_path": csv_path
    }

def kmer_tokenizer(seq: str, k: int = 6):
    return [seq[i:i + k] for i in range(len(seq) - k + 1)]

def preprocess_sequence(sequence: str):
    tokens = kmer_tokenizer(sequence.upper())
    encoded = [kmer_to_index.get(kmer, 0) for kmer in tokens]
    padded = pad_sequences([encoded], maxlen=maxlen, padding='post')
    return padded

def classify_sequence(sequence: str):
    sequence = sequence.strip().upper()

    try:
        padded = preprocess_sequence(sequence)
        pred = model.predict(padded, verbose=0)[0]  # shape: (num_classes,)

        # Map each label to its probability
        confidences = {label: float(pred[idx]) for idx, label in enumerate(LABELS)}

        # Find the top prediction
        predicted_class = int(np.argmax(pred))
        label = LABELS[predicted_class]
        confidence = confidences[label]

        return {
            "status": "success",
            "predicted_label": label,
            "confidence": confidence,
            "all_confidences": confidences,
            "sequence": sequence
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Prediction failed: {str(e)}"
        }

def save_tree_visualization_html(tree_path, query_id, output_html_path):
    with open(tree_path, "r") as f:
        raw_newick = f.read().strip().replace("\n", "").replace('"', '\\"')
    newick_str = re.sub(r'\)(\d+):', r')[\\1]:', raw_newick)

    html_content = f"""
    <!DOCTYPE html>
    <html lang=\"en\">
    <head>
    <meta charset=\"UTF-8\" />
    <title>Phylogenetic Tree Viewer</title>
    <style>
        html, body {{ margin: 0; padding: 0; height: 100%; width: 100%; font-family: sans-serif; overflow: hidden; }}
        #tree-container {{ width: 100%; height: 100%; position: relative; }}
        #tree-container:empty::after {{ content: \"Loading tree...\"; position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); font-size: 1.2em; color: #666; }}
    </style>
    </head>
    <body>
    <div id=\"tree-container\"></div>
    <script src=\"https://unpkg.com/@phylocanvas/phylocanvas.gl@latest/dist/bundle.min.js\"></script>
    <script>
        const newickStr = `{newick_str}`;
        const queryId = "{query_id}";

        const tree = new phylocanvas.PhylocanvasGL(
        document.getElementById("tree-container"),
        {{
            interactive: true,
            showLabels: true,
            showLeafLabels: true,
            showInternalLabels: true,
            showShapes: false,
            autoSize: true,
            padding: 50,
            source: newickStr,
            selectedIds: [queryId]
        }},
        [phylocanvas.plugins.scalebar]
        );

        tree.ready().then(() => {{
            const styles = {{}};
            styles[queryId] = {{ shape: phylocanvas.Shapes.Dot, fillColour: "orange", strokeColour: "orange", size: 5, label: queryId }};
            tree.setStyles(styles);
        }});

        tree.nodeStyler = function(node) {{
            if (!node.isLeaf && node.name && /^\\d+$/.test(node.name)) {{
                node.label = "BS: " + node.name;
                node.fontSize = 12;
                node.labelYOffset = -5;
                node.labelAlign = "center";
            }}
        }};

        window.addEventListener("resize", () => {{
            tree.setSize({{ width: window.innerWidth, height: window.innerHeight }});
        }});
    </script>
    </body>
    </html>
    """

    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
def construct_metadata_table(tree, query_subgenotype, output_csv):
    print("\nConstructing metadata table...")
    
    df = pd.read_csv(METADATA_CSV)
    accession_metadata = df.set_index("Accession Number")

    metadata_records = []
    leaf_names = [term.name for term in tree.get_terminals()]
    
    print("Columns in metadata CSV:", df.columns.tolist())

    for tip_name in leaf_names:
        full_id = tip_name
        acc = full_id.split("_")[0]

        if acc.upper() == "NEW":
            metadata_records.append({
                "SortKey": full_id,
                "Accession Number": acc + "_QUERY",
                "Genotype": query_subgenotype,
                "Host": "N/A",
                "Country": "N/A",
                "Isolate": "N/A",
                "Year": "N/A"
            })
            continue

        if acc not in accession_metadata.index:
            print(f"Warning: Accession '{acc}' not found in metadata CSV.")
            continue

        row = accession_metadata.loc[acc]
        metadata_records.append({
            "SortKey": full_id,
            "Accession Number": acc,
            "Genotype": row["Genotype"],
            "Host": row["Host"],
            "Country": row["Country"],
            "Isolate": row["Isolate"],
            "Year": row["Year"]
        })

    metadata_df = pd.DataFrame(metadata_records)
    metadata_df["Year"] = pd.to_numeric(metadata_df["Year"], errors="coerce").astype("Int64")
    metadata_df["SortKey"] = pd.Categorical(metadata_df["SortKey"], categories=leaf_names, ordered=True)
    metadata_df = metadata_df.sort_values("SortKey").drop(columns="SortKey")
    metadata_df.to_csv(output_csv, index=False)

    return metadata_df

def save_table_to_html(csv_path, html_output_path):
    df = pd.read_csv(csv_path)
    html = df.to_html(index=False, border=0, classes='metadata-table', escape=False)

    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Simplified Tree Metadata</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .metadata-table {{
                border-collapse: collapse;
                width: 100%;
                font-size: 14px;
            }}
            .metadata-table th, .metadata-table td {{
                border: 1px solid #ccc;
                padding: 8px;
                text-align: left;
            }}
            .metadata-table th {{
                background-color: #f2f2f2;
            }}
            h1 {{ margin-bottom: 20px; }}
        </style>
    </head>
    <body>
        <h1>Simplified Tree Metadata Table</h1>
        {html}
    </body>
    </html>
    """
    with open(html_output_path, "w", encoding="utf-8") as f:
        f.write(html_template)
        
def simplify_tree_with_query(run_dir):
    rooted_output_tree = os.path.join(run_dir, f"rooted_full_tree.nwk")
    simplified_tree_path = os.path.join(run_dir, f"simplified_v1_.nwk")
    fasta_with_genotypes = os.path.join(TREE_FILES_PATH, "f_gene_sequences_with_genotypes.fasta")

    query_name = "NEW_QUERY"

    genotype_map = {}
    subgenotype_map = {}

    for record in SeqIO.parse(fasta_with_genotypes, "fasta"):
        parts = record.id.split("_")
        if len(parts) < 3:
            continue
        acc = parts[0]
        geno = parts[1]
        acc_full = record.id
        main_geno_match = re.match(r"[IVXLCDM]+", geno)
        main_geno = main_geno_match.group() if main_geno_match else None
        genotype_map[acc_full] = main_geno
        subgenotype_map[acc_full] = geno

    tree = Phylo.read(rooted_output_tree, "newick")
    query_tip = next((tip for tip in tree.get_terminals() if query_name in tip.name), None)
    if not query_tip:
        raise ValueError("Query tip not found.")
    query_name_actual = query_tip.name

    valid_tips = [tip for tip in tree.get_terminals() if tip != query_tip and tip.name in genotype_map]
    nearest_tip = min(valid_tips, key=lambda t: tree.distance(query_tip, t))
    query_genotype = genotype_map[nearest_tip.name]
    query_subgenotype = subgenotype_map[nearest_tip.name]

    tips_by_subgenotype = defaultdict(list)
    tips_by_main_genotype = defaultdict(list)

    for tip in tree.get_terminals():
        acc = tip.name
        if acc in subgenotype_map:
            subgeno = subgenotype_map[acc]
            main_geno = genotype_map[acc]
            tips_by_subgenotype[subgeno].append(tip)
            tips_by_main_genotype[main_geno].append(tip)
    tips_by_subgenotype[query_subgenotype].append(query_tip)
    tips_by_main_genotype[query_genotype].append(query_tip)

    tips_to_keep = set()
    for subgeno, tips in tips_by_subgenotype.items():
        if subgeno == query_subgenotype:
            tips_to_keep.update(tips)
    for subgeno, tips in tips_by_subgenotype.items():
        if subgeno.startswith(query_subgenotype + "."):
            if len(tips) > 2:
                tips = sorted(tips, key=lambda t: tree.distance(t))
                tips_to_keep.add(tips[0])
                tips_to_keep.add(tips[-1])
            else:
                tips_to_keep.update(tips)

    processed_prefixes = set()
    for subgeno in tips_by_subgenotype:
        if not subgeno.startswith(query_subgenotype):
            if subgeno.startswith(query_genotype + "."):
                parts = subgeno.split(".")
                top_level = ".".join(parts[:2]) if len(parts) > 1 else subgeno
                if top_level not in processed_prefixes:
                    merged = [ts for sg, ts in tips_by_subgenotype.items() if sg.startswith(top_level)]
                    flat = [i for sub in merged for i in sub]
                    if len(flat) > 2:
                        flat = sorted(flat, key=lambda t: tree.distance(t))
                        tips_to_keep.add(flat[0])
                        tips_to_keep.add(flat[-1])
                    else:
                        tips_to_keep.update(flat)
                    processed_prefixes.add(top_level)

    for geno, tips in tips_by_main_genotype.items():
        if geno != query_genotype:
            if len(tips) > 2:
                tips = sorted(tips, key=lambda t: tree.distance(t))
                tips_to_keep.add(tips[0])
                tips_to_keep.add(tips[-1])
            else:
                tips_to_keep.update(tips)

    for tip in tree.get_terminals():
        if tip not in tips_to_keep:
            tree.prune(tip)

    tree.root_at_midpoint()
    Phylo.write(tree, simplified_tree_path, "newick")

    return tree, query_subgenotype, simplified_tree_path

@app.get("/")
def health_check():
    return {"status": "OK", "message": "API is running."}

@app.post("/extract_f/")
async def extract_f_gene_api(
    sequence: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None)
):
    # Step 1: Generate runtime ID for the whole pipeline
    runtime_id = generate_run_id()

    # Step 2: Handle input (sequence or file)
    if file:
        try:
            contents = await file.read()
            contents = contents.decode("utf-8", errors="ignore")
            records = list(SeqIO.parse(contents.splitlines(), "fasta"))
            if not records:
                return {
                    "status": "error",
                    "message": "No sequence found in uploaded FASTA file.",
                    "runtime_id": runtime_id
                }
            sequence = str(records[0].seq)
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to parse FASTA file: {str(e)}",
                "runtime_id": runtime_id
            }
    elif sequence:
        sequence = sequence.strip()
    else:
        return {
            "status": "error",
            "message": "No input provided. Please supply either a raw sequence or a FASTA file.",
            "runtime_id": runtime_id
        }

    # Step 3: Validate sequence
    validation = validate_sequence(sequence, min_length=1500)
    if validation["status"] == "error":
        return {**validation, "confidence": None, "predicted_label": None, "runtime_id": runtime_id}

    # Step 4: Extract F gene
    result = extract_f_gene_from_genome(sequence, runtime_id)
    result["runtime_id"] = runtime_id
    return result

@app.post("/add_query/")
def add_query_to_tree(run_id: str, sequence: str, query_name: str = "NEW_QUERY"):
    run_dir = os.path.join(RESULTS_DIR, run_id)
    if not os.path.exists(run_dir):
        raise HTTPException(status_code=400, detail=f"Run ID '{run_id}' not found.")

    query_fasta = os.path.join(run_dir, f"query_{run_id}.fa")
    alignment_with_query = os.path.join(run_dir, f"alignment_with_query.fasta")
    trimmed_with_query = os.path.join(run_dir, f"trimmed_with_query.fasta")
    rooted_output_tree = os.path.join(run_dir, f"rooted_full_tree.nwk")
    final_tree_html = os.path.join(run_dir, f"full_tree_visualization.html")
    prefix = os.path.join(run_dir, f"full_tree")

    # Save query
    query_record = SeqRecord(Seq(sequence), id=query_name, description="")
    SeqIO.write([query_record], query_fasta, "fasta")

    # MAFFT
    mafft_path = os.path.join(TOOLS_PATH, "mafft", "mafft.bat")
    existing_alignment = os.path.join(TREE_FILES_PATH, "f_gene_sequences_with_genotypes.fasta")
    with open(alignment_with_query, "w") as outfile:
        subprocess.run([mafft_path, "--add", query_fasta, "--reorder", existing_alignment], stdout=outfile, stderr=subprocess.PIPE, check=True)

    # TrimAl
    trimal_path = os.path.join(TOOLS_PATH, "trimal", "trimal.exe")
    subprocess.run([trimal_path, "-in", alignment_with_query, "-out", trimmed_with_query, "-nogaps"], check=True)

    # IQ-TREE
    iqtree_path = os.path.join(TOOLS_PATH, "iqtree", "bin", "iqtree3.exe")
    guide_tree = os.path.join(TREE_FILES_PATH, "RAxML_bipartitions.raxml_full_tree_with_genotypes_years.nwk")
    subprocess.run([
        iqtree_path, "-s", trimmed_with_query, "-g", guide_tree,
        "-m", "GTR+G+I", "-pre", prefix, "-nt", "10", "-blmin", "1e-6",
        "-keep-ident", "-safe", "-redo", "-v"
    ], check=True)

    # Root and visualize
    final_tree_path = f"{prefix}.treefile"
    tree = Phylo.read(final_tree_path, "newick")
    tree.root_at_midpoint()
    Phylo.write(tree, rooted_output_tree, "newick")
    save_tree_visualization_html(rooted_output_tree, query_name, final_tree_html)

    return {
        "status": "success",
        "run_id": run_id,
        "tree_visualization": final_tree_html
    }

@app.post("/simplify_tree/")
def simplify_tree_v1(run_id: str):
    run_dir = os.path.join(RESULTS_DIR, run_id)
    if not os.path.exists(run_dir):
        raise HTTPException(status_code=404, detail=f"Run ID {run_id} not found.")

    simplified_tree, query_subgenotype, simplified_tree_path = simplify_tree_with_query(run_dir)

    metadata_output_csv = os.path.join(run_dir, "simplified_v1_metadata_table.csv")
    metadata_html = os.path.join(run_dir, "simplified_v1_metadata_table.html")
    simplified_tree_html = os.path.join(run_dir, "simplified_v1_visualization.html")

    construct_metadata_table(simplified_tree, query_subgenotype, metadata_output_csv)
    save_table_to_html(metadata_output_csv, metadata_html)
    save_tree_visualization_html(simplified_tree_path, "NEW_QUERY", simplified_tree_html)

    return {
        "status": "success",
        "run_id": run_id,
        "tree_visualization": simplified_tree_html,
        "metadata_table": metadata_html
    }
    
@app.post("/simplify2/")
def simplify_tree_v2(
    run_id: str = Form(...),
    method: Literal["latest", "country"] = Form(...),
    country: Optional[str] = Form(None),
    latest_n: Optional[int] = Form(15)
):
    run_dir = os.path.join(RESULTS_DIR, run_id)
    simplified_tree_path = os.path.join(run_dir, "simplified_v1_.nwk")
    metadata_csv = os.path.join(TREE_FILES_PATH, "simplified_v1_metadata_table.csv")

    metadata_df = pd.read_csv(metadata_csv)
    tree = Phylo.read(simplified_tree_path, "newick")

    # === Get query's subgenotype
    query_subgenotype = metadata_df[metadata_df["Accession Number"] == "NEW_QUERY"]["Genotype"].values[0]
    subgeno_df = metadata_df[metadata_df["Genotype"] == query_subgenotype]
    other_geno_df = metadata_df[metadata_df["Genotype"] != query_subgenotype]

    def extract_year(name):
        try:
            return int(name.split("_")[-1])
        except:
            return 0

    def format_tip_name(row):
        return f"{row['Accession Number']}_{row['Genotype']}_{int(row['Year'])}"

    # === Filter tips based on user selection
    subgeno_tips_to_keep = []

    if method == "country":
        if not country:
            return {"status": "error", "message": "Country is required for country-based simplification."}

        filtered_df = subgeno_df[subgeno_df["Country"].str.lower() == country.lower()]
        if filtered_df.empty:
            method = "latest"
        else:
            subgeno_tips_to_keep = filtered_df.apply(format_tip_name, axis=1).tolist()

    if method == "latest":
        subgeno_df = subgeno_df[pd.to_numeric(subgeno_df["Year"], errors="coerce").notnull()]
        subgeno_df["Year"] = subgeno_df["Year"].astype(int)
        sorted_df = subgeno_df.sort_values(by="Year", ascending=False).head(latest_n or 15)
        subgeno_tips_to_keep = sorted_df.apply(format_tip_name, axis=1).tolist()

    # === Always keep query tip
    if "NEW_QUERY" not in subgeno_tips_to_keep:
        subgeno_tips_to_keep.append("NEW_QUERY")

    other_geno_tips_to_keep = other_geno_df.apply(format_tip_name, axis=1).tolist()
    tip_names_to_keep = other_geno_tips_to_keep + subgeno_tips_to_keep

    # === Prune tree
    tips_to_remove = [tip for tip in tree.get_terminals() if tip.name not in tip_names_to_keep]
    for tip in tips_to_remove:
        tree.prune(tip)# [Keep the rest of the logic same]

    output_tree_path = os.path.join(run_dir, "simplified_v2.nwk")
    output_tree_html = os.path.join(run_dir, "simplified_v2.html")
    updated_metadata_csv = os.path.join(run_dir, "simplified_v2_metadata_table.csv")
    updated_metadata_html = os.path.join(run_dir, "simplified_v2_metadata_table.html")

    Phylo.write(tree, output_tree_path, "newick")
    save_tree_visualization_html(output_tree_path, "NEW_QUERY", output_tree_html)
    construct_metadata_table(tree, query_subgenotype, updated_metadata_csv)
    save_table_to_html(updated_metadata_csv, updated_metadata_html)

    return {
        "status": "success",
        "run_id": run_id,
        "tree_visualization": output_tree_html,
        "metadata_table": updated_metadata_html
    }

@app.get("/download/")
def download_file(run_id: str, filename: str):
    file_path = os.path.join(RESULTS_DIR, run_id, filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        path=file_path,
        filename=filename,
        media_type="application/octet-stream"
    )
