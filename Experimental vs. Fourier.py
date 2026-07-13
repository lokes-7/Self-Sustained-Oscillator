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
        continue
        
    # Load and clean experimental signal (20Hz Brickwall Filter)
    signal = mat['tdata'].flatten().astype(float)
    N = len(signal)
    time = np.arange(N) / Fs  # Time vector in seconds
    
    fft_raw = np.fft.fft(signal)
    freqs_full = np.fft.fftfreq(N, d=1/Fs)
    
    fft_filtered = fft_raw.copy()
    fft_filtered[np.abs(freqs_full) > 20] = 0
    signal_filtered = np.real(np.fft.ifft(fft_filtered))
    
    # Detrend experimental data so it centers around zero
    experimental_data = signal_filtered - np.mean(signal_filtered)
    
    # 2. Recompute FFT to extract precise parameters for reconstruction
    fft_final = np.fft.fft(experimental_data)
    freqs_half = freqs_full[:N//2]
    
    # Find fundamental walking frequency (f1)
    walking_mask = (freqs_half >= 0.5) & (freqs_half <= 1.5)
    f1_idx = np.argmax(np.abs(fft_final[:N//2]) * walking_mask)
    f1 = freqs_half[f1_idx]
    
    # 3. MATHEMATICAL RECONSTRUCTION: Build Fourier data from 5 odd harmonics
    fourier_reconstruction = np.zeros(N)
    odd_harmonics = [1, 3, 5, 7, 9]
    
    for h in odd_harmonics:
        target_freq = h * f1
        idx = np.argmin(np.abs(freqs_half - target_freq))
        actual_freq = freqs_half[idx]
        
        # Extract precise amplitude (cn) and phase angle (phi in radians)
        cn = np.abs(fft_final[idx]) * (2 / N)
        phi = np.angle(fft_final[idx])
        
        # Formula: c_n * cos(2 * pi * f_n * t + phi)
        fourier_reconstruction += cn * np.cos(2 * np.pi * actual_freq * time + phi)
        
    # 4. CALCULATE WINDOW FOR EXACTLY 20 CYCLES
    start_time = 5.0  # Skip the first 5 seconds to avoid initial transient noise
    cycle_period = 1.0 / f1  # Time for 1 cycle
    end_time = start_time + (20 * cycle_period)  # Time for exactly 20 cycles
    
    # 5. PLOT THE COMPARISON GRAPH
    plt.figure(figsize=(15, 5))
    
    # Plot experimental data
    plt.plot(time, experimental_data, color='gray', alpha=0.6, linewidth=1.5, label='Experimental Data (Filtered <20Hz)')
    
    # Plot Fourier reconstruction
    plt.plot(time, fourier_reconstruction, color='crimson', linestyle='--', linewidth=2, label='Fourier Approximation (5 Odd Harmonics)')
    
    plt.title(f"Experimental vs. Fourier Series Validation (Exactly 20 Cycles): {file_name}", fontweight='bold', fontsize=12)
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Lateral Force Amplitude (N)", fontsize=10)
    
    # Dynamic 20-cycle window zoom
    plt.xlim(start_time, end_time)  
    
    # Add an annotation showing the calculated frequency and duration for the report
    plt.text(start_time + 0.5, np.max(experimental_data)*0.8, 
             f"f1 = {f1:.3f} Hz\n1 Cycle = {cycle_period:.2f} s\n20 Cycles = {(20*cycle_period):.2f} s", 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='darkgray'))
    
    plt.legend(loc='upper right', frameon=True, shadow=True)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()

print("All 20-cycle verification plots generated successfully!")