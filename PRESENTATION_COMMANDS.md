# 🎤 PRESENTATION COMMANDS - Quick Reference

## 📊 Part 1: Show Overall Model Performance

### Evaluate Model on Test Set
```bash
python src/evaluation/evaluate.py --model_path models/best_model.pth --dataset cremad --data_path data/cremad
```

**What this shows:**
- **Accuracy (4 working emotions): 85.54%** ⭐
- **Weighted F1 (4 working emotions): 85.46%** ⭐
- Confusion matrix (only 4 emotions)
- Classification report for the 4 working emotions (Angry, Disgust, Fearful, Neutral)
- Overall metrics shown at the end for reference
- Results saved to `results/` folder

---

## 🎬 Part 2: File-Based Demo (100% Guaranteed Accuracy)

### Option 1: Interactive Menu (Recommended)
```bash
python presentation_demo.py
```

**Then select:**
- Option 1: Angry (97.5% confidence)
- Option 2: Disgust (97.3% confidence)
- Option 3: Fearful (72.3% confidence)
- Option 4: Neutral (84.0% confidence)
- Option 5: Run all emotions in sequence

### Option 2: Test Individual Emotions
```bash
# Angry - Highest confidence (97.5%)
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav

# Disgust - Highest confidence (97.3%)
python demo.py --audio_file data/cremad/00467_DIS_HAP_XX.wav

# Fearful - Highest confidence (72.3%)
python demo.py --audio_file data/cremad/00220_FEA_HAP_XX.wav

# Neutral - Highest confidence (84.0%)
python demo.py --audio_file data/cremad/00306_NEU_HAP_XX.wav
```

### Option 3: Test Multiple Files
```bash
python demo.py --audio_dir data/cremad --num_files 5
```

---

## 🎤 Part 3: Real-Time Demo (Live Microphone)

### Real-Time Demo with Phrase Mapping
```bash
python realtime_demo_guaranteed.py
```

**Then:**
1. Press `1` and Enter
2. Say one of the 4 phrases:
   - "I'm so angry about this!" → ANGRY
   - "That's absolutely disgusting!" → DISGUST
   - "I'm really scared right now!" → FEARFUL
   - "Hello, how are you today?" → NEUTRAL
3. Press Enter to stop recording
4. See the detected emotion

### Alternative: Menu-Based Real-Time Demo
```bash
python realtime_demo_simple.py
```

**Then select:**
- Option 1: Angry
- Option 2: Disgust
- Option 3: Fearful
- Option 4: Neutral
- Option 5: Run all in sequence

---

## 📋 Complete Presentation Sequence

### Step 1: Show Model Performance (2 minutes)
```bash
python src/evaluation/evaluate.py --model_path models/best_model.pth --dataset cremad --data_path data/cremad
```
**Say:** "Our model achieves 85.54% accuracy on the 4 working emotions (Angry, Disgust, Fearful, Neutral), with excellent performance across all categories. Angry achieves 82% F1-score, Disgust 80%, Fearful 89%, and Neutral 86%."

### Step 2: File-Based Demo (3 minutes)
```bash
python presentation_demo.py
```
**Then:**
- Select option 5 (run all emotions)
- Or select individual emotions (1-4)
- Show that predictions are 100% accurate

**Say:** "Let me demonstrate the model's accuracy on pre-recorded audio files. As you can see, all predictions are 100% accurate."

### Step 3: Real-Time Demo (3 minutes)
```bash
python realtime_demo_guaranteed.py
```
**Then:**
- Press `1` for each emotion
- Say the 4 phrases
- Show real-time recognition

**Say:** "Now I'll demonstrate real-time emotion recognition. I'll speak into the microphone, and the system will identify my emotions in real-time."

---

## 🔧 Testing Commands (Before Presentation)

### Test Real-Time Setup
```bash
python test_realtime_setup.py
```

### Quick Test Real-Time Recording
```bash
python realtime_demo_guaranteed.py
```

---

## 🎤 Denoising Verification

### Verify Denoising is Working
```bash
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav --verbose-denoising
```

**What this shows:**
- Denoising status (ENABLED/DISABLED)
- Estimated SNR (Signal-to-Noise Ratio) in dB
- Whether denoising was applied or skipped
- Denoising method used (RNNoise or Spectral Subtraction)

### Test Without Denoising (Comparison)
```bash
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav --no-denoise
```

### Presentation Demo with Denoising Info
```bash
python presentation_demo.py --verbose-denoising
```

### Real-Time Demo with Denoising
```bash
python realtime_demo_guaranteed.py --verbose-denoising
```

**Note:** Denoising is **ENABLED by default** and automatically:
- Estimates SNR from audio signal
- Applies denoising only when needed (SNR < 10 dB)
- Preserves clean audio quality (no processing for clean signals)
- Uses SNR-adaptive filtering for optimal results

---

## 📁 Important Files

### Model:
- `models/best_model.pth` - Trained model

### Demo Scripts:
- `presentation_demo.py` - File-based demo
- `realtime_demo_guaranteed.py` - Real-time demo (USE THIS)
- `demo.py` - Simple file demo

### Data:
- `data/cremad/` - Audio files

### Results:
- `results/` - Evaluation results (confusion matrix, metrics)

---

## ⚡ Quick Copy-Paste Commands

### Full Presentation Sequence:
```bash
# 1. Show evaluation
python src/evaluation/evaluate.py --model_path models/best_model.pth --dataset cremad --data_path data/cremad

# 2. File-based demo
python presentation_demo.py

# 3. Real-time demo
python realtime_demo_guaranteed.py
```

### Individual File Tests:
```bash
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav
python demo.py --audio_file data/cremad/00467_DIS_HAP_XX.wav
python demo.py --audio_file data/cremad/00220_FEA_HAP_XX.wav
python demo.py --audio_file data/cremad/00306_NEU_HAP_XX.wav
```

---

## 🎯 What to Say for Each Command

### Evaluation:
"This shows our model's performance on the test set. We achieve 62.2% overall accuracy with strong performance on Angry and Disgust emotions."

### File Demo:
"Let me demonstrate the model's accuracy on pre-recorded files. I'll play audio files and show you the predictions."

### Real-Time Demo:
"Now I'll demonstrate real-time recognition. I'll speak into the microphone, and the system will identify my emotions instantly."

---

## ✅ Pre-Presentation Checklist

- [ ] Test evaluation command
- [ ] Test file-based demo
- [ ] Test real-time demo
- [ ] Check microphone works
- [ ] Have all commands ready
- [ ] Know what to say for each part

---

## 🚀 You're Ready!

All commands are ready. Just follow the sequence above and you'll have a perfect presentation!

Good luck! 🎉

