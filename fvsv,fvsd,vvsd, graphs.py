import glob
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

# 1. Locate all .mat files
files = glob.glob(r"D:\C Drive Backup\Desktop\Prod NITT\7th sem\Internships\Internship - N&V\*.mat")

Fs = 200  # Sampling frequency
dt = 1 / Fs  # Time step

# Data structure to hold calculated mathematical arrays for the plotting step
processed_plots = []
global_max_f = 0
global_max_v = 0
global_max_x = 0

# =============================================================================
# STEP 1: CALCULATE PURE FOURIER KINEMATICS & FIND GLOBAL MAX LIMITS
# =============================================================================
for f in files:
    file_name = os.path.basename(f)
    mat = sio.loadmat(f)
    
    if 'tdata' not in mat:
        continue
        
    mass = mat['mass'].item() if 'mass' in mat else 70.0  
    walking_speed = mat['speed'].item() if 'speed' in mat else 0.0
    
    # Process raw data to extract local parameters from a clean window
    signal = mat['tdata'].flatten().astype(float)
    N_full = len(signal)
    time_full = np.arange(N_full) * dt
    
    # Filter and detrend to locate true f1 cadence
    fft_raw = np.fft.fft(signal)
    freqs_full = np.fft.fftfreq(N_full, d=dt)
    fft_filtered = fft_raw.copy()
    fft_filtered[np.abs(freqs_full) > 20] = 0
    experimental_data = np.real(np.fft.ifft(fft_filtered)) - np.mean(np.real(np.fft.ifft(fft_filtered)))
    
    fft_temp = np.fft.fft(experimental_data)
    freqs_half = freqs_full[:N_full//2]
    walking_mask = (freqs_half >= 0.5) & (freqs_half <= 1.5)
    f1 = freqs_half[np.argmax(np.abs(fft_temp[:N_full//2]) * walking_mask)]
    
    # Isolate 20-cycle window to extract clean localized parameters
    start_time = 5.0
    cycle_period = 1.0 / f1
    end_time = start_time + (20 * cycle_period)
    window_mask = (time_full >= start_time) & (time_full <= end_time)
    
    exp_win = experimental_data[window_mask]
    time_win = time_full[window_mask]
    N_win = len(exp_win)
    
    # Extract synchronized phase and amplitude parameters
    fft_win = np.fft.fft(exp_win)
    freqs_win_half = np.fft.fftfreq(N_win, d=dt)[:N_win//2]
    
    # Initialize pure mathematical Fourier arrays
    time_relative = time_win - start_time
    fourier_force = np.zeros(N_win)
    fourier_velocity = np.zeros(N_win)
    fourier_displacement = np.zeros(N_win)
    
    odd_harmonics = [1, 3, 5, 7, 9]
    
    # Apply analytical calculus definitions directly
    for h in odd_harmonics:
        idx = np.argmin(np.abs(freqs_win_half - (h * f1)))
        actual_freq = freqs_win_half[idx]
        omega = 2 * np.pi * actual_freq
        
        cn = np.abs(fft_win[idx]) * (2 / N_win)
        phi = np.angle(fft_win[idx])
        
        # 1. Force Equation: sum( cn * cos(omega*t + phi) )
        fourier_force += cn * np.cos(omega * time_relative + phi)
        
        # 2. Analytical Velocity Equation: sum( -cn / (m*omega) * sin(omega*t + phi) )
        fourier_velocity += (-cn / (mass * omega)) * np.sin(omega * time_relative + phi)
        
        # 3. Analytical Displacement Equation: sum( -cn / (m*omega^2) * cos(omega*t + phi) )
        fourier_displacement += (-cn / (mass * (omega**2))) * np.cos(omega * time_relative + phi)

    # Convert displacement to mm
    fourier_displacement_mm = fourier_displacement * 1000
    
    # Track metrics for global uniform scale boundary caps
    global_max_f = max(global_max_f, np.max(np.abs(fourier_force)))
    global_max_v = max(global_max_v, np.max(np.abs(fourier_velocity)))
    global_max_x = max(global_max_x, np.max(np.abs(fourier_displacement_mm)))
    
    processed_plots.append({
        'file_name': file_name, 'mass': mass, 'speed': walking_speed, 'f1': f1,
        'f_fourier': fourier_force, 'v_fourier': fourier_velocity, 'x_fourier': fourier_displacement_mm
    })

# Define final boundary caps with a 10% structural padding
lim_f = global_max_f * 1.1
lim_v = global_max_v * 1.1
lim_x = global_max_x * 1.1

# =============================================================================
# STEP 2: GENERATE STATE-SPACE GRAPHS WITH UNIFORM SCALING
# =============================================================================
for data in processed_plots:
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{data['file_name']}\n"
                 f"Mass: {data['mass']:.1f} kg | Speed: {data['speed']:.2f} m/s | Cadence: {data['f1']:.3f} Hz", 
                 fontweight='bold', fontsize=12, y=1.05)
    
    # Plot 1: Velocity vs. Displacement (Phase Orbit)
    axs[0].plot(data['x_fourier'], data['v_fourier'], color='darkviolet', linewidth=2)
    axs[0].set_title("Fourier Velocity vs. Displacement", fontweight='bold', fontsize=10)
    axs[0].set_xlabel("Mathematical Displacement (mm)")
    axs[0].set_ylabel("Mathematical Velocity (m/s)")
    axs[0].set_xlim(-lim_x, lim_x)  # Uniform Scale Applied
    axs[0].set_ylim(-lim_v, lim_v)  # Uniform Scale Applied
    axs[0].grid(True, linestyle=':', alpha=0.6)
    
    # Plot 2: Force vs. Displacement (Work Loop)
    axs[1].plot(data['x_fourier'], data['f_fourier'], color='crimson', linewidth=2)
    axs[1].set_title("Fourier Force vs. Displacement", fontweight='bold', fontsize=10)
    axs[1].set_xlabel("Mathematical Displacement (mm)")
    axs[1].set_ylabel("Fourier Force (N)")
    axs[1].set_xlim(-lim_x, lim_x)  # Uniform Scale Applied
    axs[1].set_ylim(-lim_f, lim_f)  # Uniform Scale Applied
    axs[1].grid(True, linestyle=':', alpha=0.6)
    
    # Plot 3: Force vs. Velocity (Damping Loop)
    axs[2].plot(data['v_fourier'], data['f_fourier'], color='teal', linewidth=2)
    axs[2].set_title("Fourier Force vs. Velocity", fontweight='bold', fontsize=10)
    axs[2].set_xlabel("Mathematical Velocity (m/s)")
    axs[2].set_ylabel("Fourier Force (N)")
    axs[2].set_xlim(-lim_v, lim_v)  # Uniform Scale Applied
    axs[2].set_ylim(-lim_f, lim_f)  # Uniform Scale Applied
    axs[2].grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.show()

print("All uniform pure Fourier state-space loops generated successfully!")