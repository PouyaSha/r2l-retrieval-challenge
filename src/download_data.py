import logging
import argparse
from pathlib import Path
from beir import util

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def download_scifact(output_dir: Path) -> Path:
    dataset_name = "scifact"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    
    logger.info(f"Initiating download for dataset: {dataset_name}")
    logger.info(f"Target directory: {output_dir.resolve()}")
    
    data_path = util.download_and_unzip(url, str(output_dir))
    
    logger.info(f"Successfully downloaded and extracted to: {data_path}")
    return Path(data_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the BEIR SciFact dataset.")
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./datasets",
        help="Directory to store the downloaded data."
    )
    
    args = parser.parse_args()
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    download_scifact(out_path)
