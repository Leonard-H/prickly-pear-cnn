import os
import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm

def s(*args):
  return os.path.join(os.getcwd(), "serengeti", *args)

def download_training_images():
    """
    Download images for training_66gt.csv from Snapshot Serengeti S3 bucket.
    Creates a 'training' folder inside serengeti directory if it doesn't exist.
    """
    # Load the dataframes
    training_df = pd.read_csv(s("dataframes", "training_90gt.csv"))
    images_df = pd.read_csv(s("dataframes", "all_images.csv"))

    # Create training folder if it doesn't exist
    training_folder = Path(s("training"))
    training_folder.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(training_df)} capture events from training_90gt.csv")
    print(f"Loaded {len(images_df)} images from all_images.csv")

    # Merge dataframes to get URLs for training capture events
    merged = training_df.merge(images_df, on='CaptureEventID', how='left')

    # Track statistics
    downloaded = 0
    skipped = 0
    failed = 0

    for capture_id, group in tqdm(merged.groupby('CaptureEventID'), total=len(training_df), desc="Downloading events"):
            for _, row in group.iterrows():
                url_path = row['URL_Info']

                if pd.isna(url_path):
                    failed += 1
                    print(f"No URL found for {capture_id}")
                    continue

                # Construct full URL
                full_url = f"https://snapshotserengeti.s3.msi.umn.edu/{url_path}"

                filename = url_path.split('/')[-1]
                local_filename = f"{capture_id}_{filename}"
                local_path = training_folder / local_filename

                if local_path.exists():
                    skipped += 1
                    continue

                try:
                    response = requests.get(full_url, timeout=30)
                    response.raise_for_status()
                    
                    with open(local_path, 'wb') as f:
                        f.write(response.content)
                    downloaded += 1
                except Exception as e:
                    print(f"\nFailed to download {capture_id} from {full_url}: {e}")
                    failed += 1

    print(f"\nDownload complete!")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped (already exists): {skipped}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(merged)}")

def download_testing_images():
    """
    Download images for allowed_gold_captures.csv from Snapshot Serengeti S3 bucket.
    Creates a 'testing' folder inside serengeti directory if it doesn't exist.
    """
    # Load the dataframes
    testing_df = pd.read_csv(s("dataframes", "allowed_gold_captures_new.csv"))
    images_df = pd.read_csv(s("dataframes", "all_images.csv"))

    # Create testing folder if it doesn't exist
    testing_folder = Path(s("testing"))
    testing_folder.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(testing_df)} capture events from allowed_gold_captures_new.csv")
    print(f"Loaded {len(images_df)} images from all_images.csv")

    # Merge dataframes to get URLs for testing capture events
    merged = testing_df.merge(images_df, on='CaptureEventID', how='left')

    # Track statistics
    downloaded = 0
    skipped = 0
    failed = 0

    # Download each image
    for idx, row in tqdm(merged.iterrows(), total=len(merged), desc="Downloading images"):
        capture_id = row['CaptureEventID']
        url_path = row['URL_Info']

        if pd.isna(url_path):
            print(f"No URL found for {capture_id}")
            failed += 1
            continue

        # Construct full URL
        full_url = f"https://snapshotserengeti.s3.msi.umn.edu/{url_path}"

        # Extract filename from URL_Info
        filename = url_path.split('/')[-1]

        # Save with capture event ID prefix to avoid collisions
        local_filename = f"{capture_id}_{filename}"
        local_path = testing_folder / local_filename

        # Skip if already downloaded
        if local_path.exists():
            skipped += 1
            continue

        try:
            # Download the image
            response = requests.get(full_url, timeout=30)
            response.raise_for_status()

            # Save to file
            with open(local_path, 'wb') as f:
                f.write(response.content)

            downloaded += 1

        except Exception as e:
            print(f"\nFailed to download {capture_id} from {full_url}: {e}")
            failed += 1

    print(f"\nDownload complete!")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped (already exists): {skipped}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(merged)}")

if __name__ == "__main__":
    download_training_images() 
