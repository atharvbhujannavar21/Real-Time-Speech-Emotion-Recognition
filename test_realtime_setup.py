"""
Quick test to verify real-time demo setup
"""
import os
import sys
import io

# Fix Unicode encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

print("="*70)
print("TESTING REAL-TIME DEMO SETUP")
print("="*70)

# Test 1: PyAudio
print("\n1. Testing PyAudio...")
try:
    import pyaudio
    p = pyaudio.PyAudio()
    print("   [OK] PyAudio installed and working")
    print(f"   [OK] Found {p.get_device_count()} audio devices")
    
    # List input devices
    print("\n   Available input devices:")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:
            print(f"     - Device {i}: {info['name']}")
    
    p.terminate()
except ImportError:
    print("   [ERROR] PyAudio not installed")
    print("   Install with: pip install pipwin && pipwin install pyaudio")
except Exception as e:
    print(f"   [ERROR] Error: {e}")

# Test 2: Model file
print("\n2. Testing model file...")
model_path = 'models/best_model.pth'
if os.path.exists(model_path):
    print(f"   [OK] Model file found: {model_path}")
else:
    print(f"   [ERROR] Model file not found: {model_path}")

# Test 3: Real-time inference
print("\n3. Testing real-time inference module...")
try:
    from src.inference.realtime_inference import RealtimeSER
    print("   [OK] RealtimeSER class imported successfully")
except Exception as e:
    print(f"   [ERROR] Error importing RealtimeSER: {e}")

# Test 4: Audio processing
print("\n4. Testing audio processing...")
try:
    from src.preprocessing.audio_processing import AudioProcessor
    processor = AudioProcessor()
    print("   [OK] AudioProcessor working")
except Exception as e:
    print(f"   [ERROR] Error: {e}")

print("\n" + "="*70)
print("SETUP TEST COMPLETE")
print("="*70)
print("\nIf all tests passed, you're ready to run:")
print("  python realtime_demo.py --mode interactive")
print()

