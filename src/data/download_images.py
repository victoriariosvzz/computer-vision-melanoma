"""
Download Kaggle images for melanoma classification project.
Supports both SIIM-ISIC Melanoma Competition and HAM10000 dataset.
"""
import os
import time
import pandas as pd
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi


def download_siim_isic_images(csv_path="data/processed/train.csv", output_dir="data/raw/jpeg/train", use_image_name=False):
    """
    Download only the SIIM-ISIC images listed in CSV from Kaggle competition.
    
    Args:
        csv_path: Path to CSV file (train.csv or ISIC_2020_to_download.csv)
        output_dir: Directory to save downloaded images
        use_image_name: If True, use 'image_name' column; otherwise use 'image_id'
    """
    competition_name = "siim-isic-melanoma-classification"
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read image IDs from CSV
    print(f"Reading image IDs from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Determine which column to use for image IDs
    id_column = 'image_name' if use_image_name else 'image_id'
    if id_column not in df.columns:
        # Fallback to the other column if specified one doesn't exist
        id_column = 'image_id' if id_column == 'image_name' else 'image_name'
        if id_column not in df.columns:
            raise ValueError(f"CSV must contain 'image_id' or 'image_name' column")
    
    image_ids = df[id_column].unique()
    print(f"Found {len(image_ids)} unique images to download")
    
    # Authenticate with Kaggle API
    print("Authenticating with Kaggle...")
    api = KaggleApi()
    api.authenticate()
    
    # Download each image individually to avoid retrieving the entire archive
    downloaded_count = 0
    for image_id in image_ids:
        file_name = f"jpeg/train/{image_id}.jpg"
        target_path = output_path / f"{image_id}.jpg"
        if target_path.exists():
            # skip existing
            downloaded_count += 1
            continue
        try:
            print(f"Downloading {file_name}...")
            api.competition_download_file(competition_name, file_name, path=str(output_path))
            downloaded_count += 1
            if downloaded_count % 100 == 0:
                print(f"  Downloaded {downloaded_count}/{len(image_ids)} images...")
        except Exception as e:
            print(f"Warning: failed to download {file_name}: {e}")
    print(f"\nSIIM-ISIC download complete! {downloaded_count} images saved to {output_path}")


def download_ham10000_images(csv_path="data/processed/train.csv", output_dir="data/raw/HAM10000_images"):
    """
    Download only the HAM10000 images listed in CSV from Kaggle dataset.
    
    Args:
        csv_path: Path to CSV file (train.csv or HAM10000_to_download.csv)
        output_dir: Directory to save downloaded images
    """
    dataset_name = "kmader/skin-cancer-mnist-ham10000"
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read image IDs from CSV
    print(f"Reading image IDs from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # For HAM10000_to_download.csv, all rows are HAM10000
    # For train.csv, filter only HAM10000 images
    if 'source' in df.columns:
        ham_df = df[df['source'] == 'ham10000']
    else:
        ham_df = df
    
    # Determine which column to use for image IDs
    id_column = 'image_id' if 'image_id' in ham_df.columns else 'image_name'
    image_ids = ham_df[id_column].unique()
    print(f"Found {len(image_ids)} HAM10000 images to download")
    
    if len(image_ids) == 0:
        print("No HAM10000 images found in train.csv")
        return
    
    # Authenticate with Kaggle API
    print("Authenticating with Kaggle...")
    api = KaggleApi()
    api.authenticate()
    
    # Try downloading directly from known folder names instead of listing all files
    downloaded_count = 0
    for image_id in image_ids:
        target_path = output_path / f"{image_id}.jpg"
        if target_path.exists():
            downloaded_count += 1
            continue

        found = False
        for folder in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
            file_name = f"{folder}/{image_id}.jpg"
            try:
                print(f"Downloading {file_name}...")
                api.dataset_download_file(dataset_name, file_name, path=str(output_path))
                downloaded_count += 1
                found = True
                break
            except Exception as e:
                last_exc = e
                # if it's a 404 or not found error, try next
                continue
        if not found:
            print(f"Warning: could not retrieve {image_id} ({last_exc})")
        if downloaded_count % 100 == 0 and downloaded_count > 0:
            print(f"  Downloaded {downloaded_count}/{len(image_ids)} images...")
    print(f"\nHAM10000 download complete! {downloaded_count} images saved to {output_path}")
    print(f"\nHAM10000 download complete! {downloaded_count} images saved to {output_path}")


def download_all_images(siim_csv_path="data/processed/train.csv", ham_csv_path="data/processed/train.csv"):
    """Download both SIIM-ISIC and HAM10000 images."""
    print("\nDownloading SIIM-ISIC images...")
    print("=" * 60)
    download_siim_isic_images(siim_csv_path)
    
    print("\n" + "=" * 60)
    print("\nDownloading HAM10000 images...")
    print("=" * 60)
    download_ham10000_images(ham_csv_path)


def main():
    """Interactive menu for downloading images."""
    print("=" * 60)
    print("KAGGLE IMAGE DOWNLOADER")
    print("=" * 60)
    print()
    
    # Dataset selection
    print("Which dataset would you like to use?")
    print("1. Full training set (data/processed/train.csv)")
    print("2. Dev subset (ISIC_2020_to_download.csv and HAM10000_to_download.csv)")
    dataset_choice = input("\nEnter your choice (1-2): ").strip()
    
    if dataset_choice == "1":
        csv_path = "data/processed/train.csv"
        print(f"\nUsing: {csv_path}")
    elif dataset_choice == "2":
        print("\nUsing dev subset files")
    else:
        print("Invalid choice. Please try again.")
        return
    
    print()
    
    # Download options
    print("What would you like to download?")
    print("1. SIIM-ISIC Melanoma Competition images only")
    print("2. HAM10000 dataset images only")
    print("3. Both SIIM-ISIC and HAM10000 images")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    print()
    if choice == "1":
        if dataset_choice == "2":
            csv_path = "data/dev/isic2020/ISIC_2020_to_download.csv"
            print(f"Using: {csv_path}")
        download_siim_isic_images(csv_path, use_image_name=(dataset_choice == "2"))
    elif choice == "2":
        if dataset_choice == "2":
            csv_path = "data/dev/ham10000/HAM10000_to_download.csv"
            print(f"Using: {csv_path}")
        download_ham10000_images(csv_path)
    elif choice == "3":
        if dataset_choice == "2":
            print("[1/2] Downloading SIIM-ISIC images...")
            csv_path_siim = "data/dev/isic2020/ISIC_2020_to_download.csv"
            download_siim_isic_images(csv_path_siim, use_image_name=True)
            print("\n[2/2] Downloading HAM10000 images...")
            csv_path_ham = "data/dev/ham10000/HAM10000_to_download.csv"
            download_ham10000_images(csv_path_ham)
        else:
            download_all_images("data/processed/train.csv")
    else:
        print("Invalid choice. Please try again.")
        return

    print("\n" + "=" * 60)
    print("All downloads complete!")
    print("=" * 60)


if __name__ == "__main__":
    # use main() for interactive menu, or call specific functions for scripted downloads
    #main()

    # Other options for scripted downloads without interaction:
    #
    # dev subset with custom CSVs
    download_siim_isic_images("data/raw/dev/isic2020/ISIC_2020_to_download.csv",
                            use_image_name=True, output_dir="data/raw/dev/isic2020/images")
    download_ham10000_images("data/raw/dev/ham10000/HAM10000_to_download.csv", output_dir="data/raw/dev/ham10000/images")

    # or full training set
    # download_siim_isic_images("data/processed/train.csv")
    # download_ham10000_images("data/processed/train.csv")
