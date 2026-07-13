import glob
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

# 1. Get all .mat files from your folder
files = glob.glob(r"D:\C Drive Backup\Desktop\Prod NITT\7th sem\Internships\Internship - N&V\*.mat")

Fs = 200  # Sampling frequency (200 Hz)

for f in files:
    file_name = os.path.basename(f)
    mat = sio.loadmat(f)
    
    if 'tdata' not in mat:
        print(f"Skipping {file_name}: 'tdata' not found.")
        continue
        
    signal = mat['tdata'].flatten().astype(float)
    N = len(signal)
    time = np.arange(N) / Fs  # Time axis for the raw force plot
    
    # -------------------------------------------------------------
    # STEP A: Apply 20 Hz Brickwall Low-Pass Filter via FFT
    # -------------------------------------------------------------
    # 1. Transform signal to frequency domain
    fft_raw = np.fft.fft(signal)
    freqs_full = np.fft.fftfreq(N, d=1/Fs)
    
    # 2. Zero out any frequencies above 20 Hz (and below -20 Hz for symmetry)
    cutoff = 20
    fft_filtered = fft_raw.copy()
    fft_filtered[np.abs(freqs_full) > cutoff] = 0
    
    # 3. Transform back to the time domain to get the clean signal (FIXED LINE)
    signal_filtered = np.real(np.fft.ifft(fft_filtered))
    
    # -------------------------------------------------------------
    # PLOT 1: Show Simple Force Plot (Raw vs. Filtered Waviness)
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 4))
    plt.plot(time, signal, color='lightgray', alpha=0.7, label='Raw Signal (With Noise)')
    plt.plot(time, signal_filtered, color='blue', linewidth=1.2, label='Filtered Signal (Waviness, <20Hz)')
    plt.title(f"Time Domain Force History: {file_name}", fontweight='bold')
    plt.xlabel("Time (seconds)")
    plt.ylabel("Lateral Force Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # -------------------------------------------------------------
    # PLOT 2: Calculate and Plot Expanded FFT (Up to 12 Hz)
    # -------------------------------------------------------------
    # Remove mean from the filtered signal for clean FFT baseline
    signal_detrended = signal_filtered - np.mean(signal_filtered)
    
    fft_values = np.fft.fft(signal_detrended)
    freqs_half = np.fft.fftfreq(N, d=1/Fs)[:N//2]
    amp_half = np.abs(fft_values)[:N//2] * (2 / N)
    
    plt.figure(figsize=(10, 4))
    plt.plot(freqs_half, amp_half, color='darkcyan', linewidth=1.5)
    plt.title(f"FFT Spectrum (Top 5 Peaks Window): {file_name}", fontweight='bold')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Lateral Force Amplitude")
    
    # Updated window to 12 Hz to capture 5 dominating peaks as requested by Prakash Sir
    plt.xlim(0, 12)  
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

print("All files processed successfully with filtering and expanded spectrums!")