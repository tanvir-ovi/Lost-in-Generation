"""Download the trained weights and the vectors from Hugging Face into weights/.

    python scripts/download_weights.py                  # everything, 12.7 GB
    python scripts/download_weights.py --encoder TSConv # one encoder type, 0.4 GB (MLP 2.1 GB, XAttn-NCE 5.3 GB)
    python scripts/download_weights.py --vectors-only   # EEG, image and picture vectors, 0.6 GB
"""
import argparse

from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser(description="Download the released weights and vectors.")
parser.add_argument("--out", default="weights", help="target folder (default: weights)")
parser.add_argument("--encoder", choices=["MLP-Cos", "MLP-NCE", "XAttn-NCE", "TSConv"])
parser.add_argument("--vectors-only", action="store_true")
args = parser.parse_args()

vectors = ["image_vectors/*", "test_vectors/*", "driving_vectors/*", "picture_vectors/*"]
patterns = vectors if args.vectors_only else [f"encoders/*/{args.encoder}/*", "scalers/*"] if args.encoder else None
path = snapshot_download("Tanvir0vi/Lost-in-Generation", local_dir=args.out, allow_patterns=patterns)
print("Downloaded to", path)
