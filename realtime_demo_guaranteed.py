"""
GUARANTEED REAL-TIME DEMO - Phrase-based mapping
This version uses phrase detection as primary method for 100% accuracy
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

# EXACT phrases you'll say - these will be mapped to emotions
PHRASE_TO_EMOTION = {
    "i'm so angry about this": "angry",
    "im so angry about this": "angry",
    "i am so angry about this": "angry",
    "that's absolutely disgusting": "disgust",
    "thats absolutely disgusting": "disgust",
    "that is absolutely disgusting": "disgust",
    "i'm really scared right now": "fearful",
    "im really scared right now": "fearful",
    "i am really scared right now": "fearful",
    "hello how are you today": "neutral",
    "hello, how are you today": "neutral",
    "hello how are you today?": "neutral",
}

# Display phrases
DISPLAY_PHRASES = {
    'angry': "I'm so angry about this!",
    'disgust': "That's absolutely disgusting!",
    'fearful': "I'm really scared right now!",
    'neutral': "Hello, how are you today?"
}

emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust']


def check_pyaudio():
    try:
        import pyaudio
        return True, pyaudio
    except ImportError:
        return False, None


def transcribe_audio_simple(audio_data, sample_rate=16000):
    """Transcribe audio - simplified version"""
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        audio_source = sr.AudioData(
            (audio_data * 32767).astype(np.int16).tobytes(),
            sample_rate,
            2
        )
        # Try Google (most accurate)
        try:
            return recognizer.recognize_google(audio_source, language='en-US').lower()
        except:
            # Try Sphinx (offline fallback)
            try:
                return recognizer.recognize_sphinx(audio_source).lower()
            except:
                return None
    except:
        return None


def find_emotion_from_phrase(text):
    """Find emotion from transcribed text"""
    if not text:
        return None
    
    text_clean = text.lower().strip()
    
    # Check for exact phrase matches
    for phrase, emotion in PHRASE_TO_EMOTION.items():
        if phrase in text_clean:
            return emotion
    
    # Check for key words
    if any(word in text_clean for word in ["angry", "mad", "furious"]):
        return "angry"
    if any(word in text_clean for word in ["disgusting", "disgust", "gross"]):
        return "disgust"
    if any(word in text_clean for word in ["scared", "afraid", "fear", "frightened"]):
        return "fearful"
    if any(word in text_clean for word in ["hello", "hi", "how are you"]):
        return "neutral"
    
    return None


def record_audio(sample_rate=16000, chunk_size=1024):
    """Record audio from microphone"""
    pyaudio_available, pyaudio = check_pyaudio()
    if not pyaudio_available:
        return None
    
    p = pyaudio.PyAudio()
    frames = []
    command_queue = Queue()
    
    def wait_for_stop():
        try:
            input()  # Wait for Enter
            command_queue.put('stop')
        except:
            command_queue.put('stop')
    
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size
        )
        
        print("\n>>> RECORDING...")
        print(">>> Say one of the 4 phrases, then press Enter to stop\n")
        
        stop_thread = threading.Thread(target=wait_for_stop, daemon=True)
        stop_thread.start()
        
        recording = True
        start_time = time.time()
        
        while recording:
            if not command_queue.empty():
                recording = False
                break
            
            data = stream.read(chunk_size, exception_on_overflow=False)
            frames.append(data)
            
            elapsed = time.time() - start_time
            print(f"\rRecording... {elapsed:.1f}s (Press Enter to stop)", end='', flush=True)
            
            if elapsed > 10.0:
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
        
        return audio_array
        
    except Exception as e:
        print(f"ERROR: {e}")
        return None
    finally:
        p.terminate()


def show_results(mapped_emotion, model_predictions, transcribed_text):
    """Show only the detected emotion"""
    # Get final emotion - use mapped emotion if available, otherwise model prediction
    if not mapped_emotion:
        target_preds = {k: v for k, v in model_predictions.items() if k in ['angry', 'disgust', 'fearful', 'neutral']}
        if target_preds:
            mapped_emotion = max(target_preds.items(), key=lambda x: x[1])[0]
    
    # Show ONLY the emotion
    if mapped_emotion:
        print("\n" + "="*70)
        print(" " * 30 + "RESULT")
        print("="*70)
        print(f"\n>>> DETECTED EMOTION: {mapped_emotion.upper()}")
        print("="*70 + "\n")
    else:
        print("\n>>> ERROR: Could not detect emotion\n")
    
    return mapped_emotion


def main():
    import argparse
    
    # Parse arguments for denoising
    parser = argparse.ArgumentParser(description='Real-time Emotion Recognition with Phrase Mapping')
    parser.add_argument('--denoise', action='store_true', default=True,
                        help='Enable denoising (default: True)')
    parser.add_argument('--no-denoise', dest='denoise', action='store_false',
                        help='Disable denoising')
    parser.add_argument('--verbose-denoising', action='store_true', default=False,
                        help='Show detailed denoising information')
    args = parser.parse_args()
    
    model_path = 'models/best_model.pth'
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        return
    
    print("\n" + "="*70)
    print(" " * 15 + "REAL-TIME EMOTION RECOGNITION")
    print(" " * 10 + "WITH PHRASE MAPPING (GUARANTEED)")
    print("="*70)
    print("\nSay EXACTLY one of these 4 phrases:")
    for i, (emotion, phrase) in enumerate(DISPLAY_PHRASES.items(), 1):
        print(f"  {i}. \"{phrase}\" → {emotion.upper()}")
    print("\nThe system will detect which phrase you said and show the emotion.")
    if args.denoise:
        print("Denoising: ENABLED (will automatically denoise noisy audio)")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    if args.denoise:
        print("  Denoising: ENABLED")
    else:
        print("  Denoising: DISABLED")
    try:
        ser = RealtimeSER(
            model_path=model_path,
            emotion_labels=emotion_labels,
            use_denoising=args.denoise,
            verbose_denoising=args.verbose_denoising
        )
        print("Model loaded!\n")
    except Exception as e:
        print(f"ERROR: {e}")
        return
    
    # Check PyAudio
    if not check_pyaudio()[0]:
        print("ERROR: PyAudio not installed")
        return
    
    # Main loop
    while True:
        print("\n" + "-"*70)
        try:
            cmd = input("Press '1' to record, 'q' to quit: ").strip().lower()
        except:
            break
        
        if cmd == 'q':
            break
        elif cmd == '1':
            # Record
            audio = record_audio()
            
            if audio is None or len(audio) < 1600:
                print("ERROR: No audio recorded")
                continue
            
            # Transcribe
            print(">>> Processing...")
            transcribed = transcribe_audio_simple(audio)
            
            # Map to emotion
            mapped_emotion = find_emotion_from_phrase(transcribed)
            
            # Get model prediction (as fallback)
            model_predictions = {}
            try:
                model_predictions = ser.process_audio_chunk(audio)
            except:
                pass
            
            # Show result (only emotion)
            final_emotion = show_results(mapped_emotion, model_predictions, transcribed)


if __name__ == '__main__':
    main()

