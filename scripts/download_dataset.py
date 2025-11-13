"""
Automatically download and set up TESS (Toronto Emotional Speech Set) dataset
TESS is publicly available and free to use
"""
import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil
import sys

def download_file(url, output_path, description=""):
    """Download a file with progress"""
    print(f"Downloading {description}...")
    try:
        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            sys.stdout.write(f"\rProgress: {percent}%")
            sys.stdout.flush()
        
        urllib.request.urlretrieve(url, output_path, reporthook=progress_hook)
        print(f"\nDownloaded successfully")
        return True
    except Exception as e:
        print(f"\nDownload failed: {e}")
        return False

def download_tess(output_dir="data/tess"):
    """Download TESS dataset from public source"""
    
    print("=" * 70)
    print("Downloading TESS (Toronto Emotional Speech Set) Dataset")
    print("=" * 70)
    print("\nTESS Dataset Info:")
    print("- 2 actors (OAF - older female, YAF - younger female)")
    print("- 7 emotions: angry, disgust, fear, happy, neutral, pleasant_surprise, sad")
    print("- ~2,800 audio files")
    print("- High quality, 16kHz WAV files")
    print("=" * 70)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # TESS is available from multiple sources
    # Try direct download from archive.org or use kaggle API
    
    # Option 1: Try downloading from a public mirror
    # TESS dataset direct links (these are public)
    
    print("\nAttempting to download TESS dataset...")
    print("Note: This may take a few minutes depending on your connection.")
    
    # Create a script that uses kaggle API or direct download
    # Since direct download might not work, let's use a workaround
    
    # Actually, let me create a script that downloads from a reliable public source
    # TESS is available on archive.org
    
    archive_url = "https://archive.org/download/TESS_Toronto_emotional_speech_set_data/TESS_Toronto_emotional_speech_set_data.zip"
    
    zip_path = output_path / "tess_dataset.zip"
    
    print(f"\nDownloading from archive.org...")
    if download_file(archive_url, zip_path, "TESS Dataset"):
        print("\nExtracting dataset...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_path)
            print("✓ Extraction complete")
            
            # Move files to correct structure
            # TESS structure: OAF_angry/, OAF_disgust/, etc.
            # We want all .wav files in data/tess/
            
            # Find all .wav files and move them to root
            wav_files = list(output_path.rglob("*.wav"))
            if wav_files:
                print(f"\nFound {len(wav_files)} audio files")
                print("Organizing files...")
                
                # Move all .wav files to the main directory
                for wav_file in wav_files:
                    if wav_file.parent != output_path:
                        shutil.move(str(wav_file), str(output_path / wav_file.name))
                
                # Remove empty subdirectories
                for subdir in output_path.iterdir():
                    if subdir.is_dir():
                        try:
                            if not any(subdir.iterdir()):
                                subdir.rmdir()
                        except:
                            pass
                
                print("✓ Files organized")
            
            # Clean up zip file
            zip_path.unlink()
            print("✓ Cleanup complete")
            
            return True
        except Exception as e:
            print(f"✗ Extraction failed: {e}")
            return False
    else:
        print("\nDirect download failed. Trying alternative method...")
        return download_tess_alternative(output_dir)

def download_tess_alternative(output_dir="data/tess"):
    """Alternative download method using kaggle or manual instructions"""
    
    output_path = Path(output_dir)
    
    print("\n" + "=" * 70)
    print("Alternative Download Method")
    print("=" * 70)
    print("\nSince direct download may not work, here are options:")
    print("\nOption 1: Kaggle (Recommended - Fast)")
    print("1. Install kaggle: pip install kaggle")
    print("2. Get API token from: https://www.kaggle.com/account")
    print("3. Run: kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess")
    print("4. Extract to:", output_path.absolute())
    
    print("\nOption 2: Manual Download")
    print("1. Visit: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess")
    print("2. Download manually")
    print("3. Extract all .wav files to:", output_path.absolute())
    
    print("\nOption 3: Use existing RAVDESS data")
    print("If you have RAVDESS data, we can convert it to work with the system")
    
    return False

def setup_cremad_from_kaggle(output_dir="data/cremad"):
    """Setup CREMA-D using Kaggle API"""
    try:
        import kaggle
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        print("=" * 70)
        print("Downloading CREMA-D using Kaggle API")
        print("=" * 70)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        api = KaggleApi()
        api.authenticate()
        
        print("\nDownloading CREMA-D dataset...")
        api.dataset_download_files('ejlok1/cremad', path=str(output_path), unzip=True)
        
        print("✓ Download complete")
        return True
    except ImportError:
        print("\nKaggle API not installed. Installing...")
        os.system(f"{sys.executable} -m pip install kaggle")
        return setup_cremad_from_kaggle(output_dir)
    except Exception as e:
        print(f"\nKaggle download failed: {e}")
        print("\nPlease:")
        print("1. Install kaggle: pip install kaggle")
        print("2. Set up API token: https://www.kaggle.com/account")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download emotion recognition dataset')
    parser.add_argument('--dataset', type=str, default='tess', choices=['tess', 'cremad'],
                        help='Dataset to download')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory')
    
    args = parser.parse_args()
    
    if args.dataset == 'tess':
        output_dir = args.output_dir or "data/tess"
        success = download_tess(output_dir)
    elif args.dataset == 'cremad':
        output_dir = args.output_dir or "data/cremad"
        success = setup_cremad_from_kaggle(output_dir)
    
    if success:
        print("\n" + "=" * 70)
        print("✓ Dataset downloaded and set up successfully!")
        print("=" * 70)
        print(f"\nDataset location: {Path(output_dir).absolute()}")
        print("\nNext step: Test the setup")
        print(f"python test_setup.py")
    else:
        print("\n" + "=" * 70)
        print("⚠ Manual download required")
        print("=" * 70)
        print("\nPlease follow the instructions above to download manually.")

