"""
Quick test script to verify CREMA-D dataset setup
"""
import sys
import io
from pathlib import Path

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.preprocessing import SERDataset

def test_dataset():
    """Test if dataset is loaded correctly"""
    
    # Try CREMA-D first (converted from RAVDESS)
    data_path = "data/cremad"
    dataset_name = "cremad"
    
    if not Path(data_path).exists() or len(list(Path(data_path).glob("*.wav"))) == 0:
        # Try TESS
        data_path = "data/tess"
        dataset_name = "tess"
    
    print("=" * 60)
    print(f"Testing {dataset_name.upper()} Dataset Setup")
    print("=" * 60)
    
    # Check if directory exists
    if not Path(data_path).exists():
        print(f"\nERROR: Directory '{data_path}' does not exist!")
        print("\nPlease run the download script first:")
        print("python scripts/download_hf.py")
        return False
    
    # Try to load dataset
    try:
        print(f"\nLoading dataset from: {data_path}")
        dataset = SERDataset(
            data_path=data_path,
            dataset_name=dataset_name,
            augment=False,
            add_noise=False
        )
        
        num_samples = len(dataset)
        
        if num_samples == 0:
            print("\nERROR: No samples found!")
            print("\nPossible issues:")
            print("1. No .wav files in the directory")
            print("2. Files don't follow CREMA-D naming convention")
            print("3. Files are in subdirectories (should be directly in data/cremad/)")
            print("\nExpected filename format: ActorID_Emotion_Statement_Intensity.wav")
            print("Example: 1001_ANG_HAP_XX.wav")
            return False
        
        print(f"\nSUCCESS: Loaded {num_samples} samples")
        print(f"Emotions: {list(dataset.emotion_mapping.keys())}")
        print(f"Number of classes: {dataset.num_classes}")
        
        # Show sample distribution
        from collections import Counter
        emotion_counts = Counter()
        for i in range(min(100, num_samples)):  # Check first 100 samples
            sample = dataset[i]
            emotion = sample['emotion_label']
            emotion_counts[emotion] += 1
        
        print(f"\nSample distribution (first 100 samples):")
        for emotion, count in sorted(emotion_counts.items()):
            print(f"  {emotion:12s}: {count:3d} samples")
        
        print("\n" + "=" * 60)
        print("Dataset is ready for training!")
        print("=" * 60)
        print("\nNext step: Train the model")
        if dataset_name == "cremad":
            print("python src/training/train.py --dataset cremad --data_path data/cremad --emotions 6 --epochs 50")
        else:
            print("python src/training/train.py --dataset tess --data_path data/tess --emotions 7 --epochs 50")
        
        return True
        
    except Exception as e:
        print(f"\nERROR: {e}")
        print("\nPlease check:")
        print("1. Dataset path is correct")
        print("2. Files are in correct format")
        print("3. See SETUP_CREMA.md for help")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_dataset()
    sys.exit(0 if success else 1)

