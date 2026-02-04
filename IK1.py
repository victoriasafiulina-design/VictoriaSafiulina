import numpy as np
import matplotlib.pyplot as plt

# Model parameters from Pandit et al. (2001)
E_K = -85.0  # mV, potassium reversal potential (typical value)
g_K1 = 0.024  # µS, maximum I_K1 conductance (from Table 5)
K_o = 5.4     # mM, external K+ concentration (from Table 4)

# Physical constants
R = 8314.0    # mJ/mol·K (ideal gas constant)
F = 96487.0   # C/mol (Faraday constant)
T = 295.0     # K (22°C - experimental temperature in the paper)

# Exact I_K1 equation from the paper's Appendix
def I_K1(V, g_K1):
    # First term of the equation
    term1 = 48.0 / (np.exp((V + 37.0)/25.0) + np.exp(-(V + 37.0)/25.0)) + 10.0

    # Second term of the equation
    term2 = 0.0001 / (1.0 + np.exp((V - E_K - 76.77)/17.0))

    # Third term of the equation
    term3_numerator = g_K1 * (V - E_K - 1.73)
    term3_denominator = 1.0 + np.exp(1.613 * F * (V - E_K - 1.73) / (R * T))
    term3 = term3_numerator / term3_denominator

    # Fourth term of the equation
    term4 = 1.0 / (1.0 + np.exp((K_o - 0.9988)/(-0.124)))

    # Complete I_K1 equation
    I = term1 * term2 + term3 * term4

    return I

# Voltage range
V = np.linspace(-120, 60, 200)

# Current calculation for original and modified conductances
I_original = I_K1(V, g_K1)
I_plus_20 = I_K1(V, g_K1 * 1.20)  # +20% (melatonin)
I_minus_50 = I_K1(V, g_K1 * 0.50)  # -50% (luzindole) - CHANGED FROM -20% TO -50%

# Plotting in black-and-white style with high resolution
plt.figure(figsize=(8, 6), dpi=300)
plt.plot(V, I_original, 'k-', linewidth=3.0, label='Original $I_{K1}$')
plt.plot(V, I_plus_20, 'k--', linewidth=3.0, label='+20% conductance (melatonin)')
plt.plot(V, I_minus_50, 'k:', linewidth=3.0, label='–50% conductance (luzindole)')

plt.xlabel('Membrane Potential (mV)', fontsize=14)
plt.ylabel('$I_{K1}$ (nA)', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=12)
plt.xlim(-120, 60)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)

# Increase axis label size
plt.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()
plt.savefig('IK1_plot.png', dpi=300, bbox_inches='tight')  # Save with high resolution
plt.show()

# Print numerical values at key points
print("I_K1 current at key points (nA):")
print("V (mV)\tOriginal\t+20%\t-50%")
print("-" * 40)
for v in [-100, -80, -60, -40, -20, 0, 20, 40]:
    idx = np.argmin(np.abs(V - v))
    print(f"{v}\t{I_original[idx]:.3f}\t\t{I_plus_20[idx]:.3f}\t{I_minus_50[idx]:.3f}")
