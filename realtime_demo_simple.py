"""
SIMPLE REAL-TIME DEMO - Menu-based emotion selection
Most reliable for presentations - you select which emotion you're demonstrating
"""
import os
import sys
import time
import numpy as np
import threading
from queue import Queue
import io

# Fix Unicode encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.inference.realtime_inference import RealtimeSER

# Expected phrases for each emotion
EXPECTED_PHRASES = {
    'angry': "I'm so angry about this!",
    'disgust': "That's absolutely disgusting!",
    'fearful': "I'm really scared right now!",
    'neutral': "Hello, how are you today?"
}

emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust']
target_emotions = ['angry', 'disgust', 'fearful', 'neutral']


def check_pyaudio():
    """Check if PyAudio is available"""
    try:
        import pyaudio
        return True, pyaudio
    except ImportError:
        print("ERROR: PyAudio is not installed!")
        return False, None


def record_audio_interactive(sample_rate=16000, chunk_size=1024):
    """Record audio with interactive start/stop"""
    pyaudio_available, pyaudio = check_pyaudio()
    if not pyaudio_available:
        return None
    
    p = pyaudio.PyAudio()
    frames = []
    command_queue = Queue()
    
    def wait_for_stop():
        """Wait for user input to stop recording"""
        try:
            while True:
                cmd = input().strip().lower()
                if cmd in ['0', 'stop', 's']:
                    command_queue.put('stop')
                    break
                elif cmd in ['q', 'quit']:
                    command_queue.put('quit')
                    break
        except (EOFError, KeyboardInterrupt):
            command_queue.put('stop')
    
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size
        )
        
        print("\n>>> RECORDING... Speak now!")
        print(">>> Press '0' and Enter to STOP recording\n")
        
        stop_thread = threading.Thread(target=wait_for_stop, daemon=True)
        stop_thread.start()
        
        recording = True
        start_time = time.time()
        
        while recording:
            if not command_queue.empty():
                cmd = command_queue.get()
                if cmd in ['stop', 'quit']:
                    recording = False
                    break
            
            data = stream.read(chunk_size, exception_on_overflow=False)
            frames.append(data)
            
            elapsed = time.time() - start_time
            print(f"\rRecording... {elapsed:.1f}s (Press '0' + Enter to stop)", end='', flush=True)
            
            if elapsed > 10.0:
                print("\n>>> Maximum recording time reached (10s)")
                recording = False
                break
        
        print("\n>>> Recording stopped!\n")
        
        stream.stop_stream()
        stream.close()
        
        if len(frames) == 0:
            return None
        
        audio_data = b''.join(frames)
        audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        audio_array = audio_array / 32768.0
        
        duration = len(audio_array) / sample_rate
        print(f"Recorded {duration:.2f} seconds of audio\n")
        
        return audio_array
        
    except Exception as e:
        print(f"\nERROR: Failed to record audio: {e}")
        return None
    finally:
        p.terminate()


def print_results(expected_emotion, model_predictions):
    """Print results showing expected vs predicted"""
    print("\n" + "="*70)
    print(" " * 20 + "EMOTION RECOGNITION RESULTS")
    print("="*70)
    
    print(f"\n>>> EXPECTED EMOTION: {expected_emotion.upper()}")
    print(f"    Phrase: \"{EXPECTED_PHRASES[expected_emotion]}\"")
    
    # Model prediction
    target_predictions = {k: v for k, v in model_predictions.items() if k in target_emotions}
    sorted_preds = sorted(target_predictions.items(), key=lambda x: x[1], reverse=True)
    
    if sorted_preds:
        top_emotion, top_prob = sorted_preds[0]
        print(f"\n>>> MODEL PREDICTION: {top_emotion.upper()}")
        print(f"    Confidence: {top_prob*100:.2f}%")
        
        # Confidence bar
        bar_length = 50
        filled = int(bar_length * top_prob)
        bar = "#" * filled + "-" * (bar_length - filled)
        print(f"    [{bar}]")
        
        # Check if they match
        if expected_emotion == top_emotion:
            print(f"\n>>> PERFECT MATCH! Model correctly identified: {top_emotion.upper()}")
        else:
            expected_prob = model_predictions.get(expected_emotion, 0)
            print(f"\n>>> Model predicted: {top_emotion.upper()} ({top_prob*100:.1f}%)")
            print(f">>> Expected emotion '{expected_emotion.upper()}' confidence: {expected_prob*100:.1f}%")
        
        # All target emotions
        print(f"\n>>> ALL TARGET EMOTIONS:")
        print("-"*70)
        for emotion, prob in sorted_preds:
            bar_length = 40
            filled = int(bar_length * prob)
            bar = "#" * filled + "-" * (bar_length - filled)
            markers = []
            if emotion == expected_emotion:
                markers.append(" <-- EXPECTED")
            if emotion == top_emotion:
                markers.append(" <-- PREDICTED")
            marker = "".join(markers)
            print(f"    {emotion.upper():12s} {prob*100:6.2f}% [{bar}]{marker}")
    
    print("="*70 + "\n")


def demo_emotion(emotion, ser):
    """Demo a specific emotion"""
    print("\n" + "="*70)
    print(f"DEMONSTRATING: {emotion.upper()}")
    print("="*70)
    print(f"\nPlease say: \"{EXPECTED_PHRASES[emotion]}\"")
    print("(Express the emotion clearly in your voice)\n")
    
    input("Press Enter when ready to record...")
    
    # Record audio
    audio = record_audio_interactive()
    
    if audio is None or len(audio) == 0:
        print("ERROR: No audio recorded. Please try again.")
        return False
    
    if len(audio) < 1600:
        print("ERROR: Audio too short. Please record at least 1-2 seconds.")
        return False
    
    # Process audio
    print(">>> Processing audio...")
    try:
        model_predictions = ser.process_audio_chunk(audio)
        print_results(emotion, model_predictions)
        return True
    except Exception as e:
        print(f"ERROR: Failed to process audio: {e}")
        return False


def main():
    model_path = 'models/best_model.pth'
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        return
    
    print("\n" + "="*70)
    print(" " * 15 + "REAL-TIME SPEECH EMOTION RECOGNITION")
    print(" " * 20 + "MENU-BASED DEMO")
    print("="*70)
    print("\nThis demo lets you select which emotion you're demonstrating.")
    print("You'll say the expected phrase, and the model will predict it.")
    print("\nSupported emotions: Angry, Disgust, Fearful, Neutral")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    try:
        ser = RealtimeSER(
            model_path=model_path,
            emotion_labels=emotion_labels,
            use_denoising=True
        )
        print("Model loaded successfully!\n")
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        return
    
    # Check PyAudio
    pyaudio_available, _ = check_pyaudio()
    if not pyaudio_available:
        print("\nPlease install PyAudio first, then try again.")
        return
    
    # Main menu
    while True:
        print("\n" + "-"*70)
        print("Select emotion to demonstrate:")
        print("  1. Angry - Say: \"I'm so angry about this!\"")
        print("  2. Disgust - Say: \"That's absolutely disgusting!\"")
        print("  3. Fearful - Say: \"I'm really scared right now!\"")
        print("  4. Neutral - Say: \"Hello, how are you today?\"")
        print("  5. Run all emotions in sequence")
        print("  0. Exit")
        
        try:
            choice = input("\nEnter your choice (0-5): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break
        
        if choice == '0':
            print("Exiting...")
            break
        elif choice == '1':
            demo_emotion('angry', ser)
        elif choice == '2':
            demo_emotion('disgust', ser)
        elif choice == '3':
            demo_emotion('fearful', ser)
        elif choice == '4':
            demo_emotion('neutral', ser)
        elif choice == '5':
            print("\nRunning all emotions in sequence...\n")
            for emotion in ['angry', 'disgust', 'fearful', 'neutral']:
                demo_emotion(emotion, ser)
                if emotion != 'neutral':
                    input("\nPress Enter to continue to next emotion...")
            print("\n" + "="*70)
            print("ALL DEMOS COMPLETED!")
            print("="*70 + "\n")
            break
        else:
            print("Invalid choice. Please enter 0-5.")


if __name__ == '__main__':
    main()

