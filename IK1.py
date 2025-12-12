import numpy as np
import matplotlib.pyplot as plt

# Параметры модели из статьи Pandit et al. (2001)
E_K = -85.0  # мВ, калиевый равновесный потенциал (типичное значение)
g_K1 = 0.024  # мкСм, максимальная проводимость I_K1 (из Table 5)
K_o = 5.4     # мМ, внешняя концентрация K+ (из Table 4)

# Физические константы
R = 8314.0    # мДж/моль·K (идеальная газовая постоянная)
F = 96487.0   # Кл/моль (постоянная Фарадея)
T = 295.0     # K (22°C - температура экспериментов в статье)

# Точное уравнение I_K1 из Appendix статьи
def I_K1(V, g_K1):
    # Первая часть уравнения
    term1 = 48.0 / (np.exp((V + 37.0)/25.0) + np.exp(-(V + 37.0)/25.0)) + 10.0

    # Вторая часть уравнения
    term2 = 0.0001 / (1.0 + np.exp((V - E_K - 76.77)/17.0))

    # Третья часть уравнения
    term3_numerator = g_K1 * (V - E_K - 1.73)
    term3_denominator = 1.0 + np.exp(1.613 * F * (V - E_K - 1.73) / (R * T))
    term3 = term3_numerator / term3_denominator

    # Четвертая часть уравнения
    term4 = 1.0 / (1.0 + np.exp((K_o - 0.9988)/(-0.124)))

    # Полное уравнение I_K1
    I = term1 * term2 + term3 * term4

    return I

# Диапазон напряжений
V = np.linspace(-120, 60, 200)

# Расчет тока для исходной и измененных проводимостей
I_original = I_K1(V, g_K1)
I_plus_20 = I_K1(V, g_K1 * 1.20)  # +20% (мелатонин)
I_minus_50 = I_K1(V, g_K1 * 0.50)  # -50% (лузиндол) - ИЗМЕНЕНО С -20% НА -50%

# Построение графика в черно-белом стиле с высоким разрешением
plt.figure(figsize=(8, 6), dpi=300)
plt.plot(V, I_original, 'k-', linewidth=3.0, label='Исходный $I_{K1}$')
plt.plot(V, I_plus_20, 'k--', linewidth=3.0, label='+20% проводимости (мелатонин)')
plt.plot(V, I_minus_50, 'k:', linewidth=3.0, label='–50% проводимости (лузиндол)')

plt.xlabel('Мембранный потенциал (мВ)', fontsize=14)
plt.ylabel('$I_{K1}$ (нА)', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=12)
plt.xlim(-120, 60)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)

# Увеличиваем размер шкал
plt.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()
plt.savefig('IK1_plot.png', dpi=300, bbox_inches='tight')  # Сохраняем с высоким разрешением
plt.show()

# Выведем численные значения в ключевых точках
print("Ток I_K1 в ключевых точках (нА):")
print("V (mV)\tИсходный\t+20%\t-50%")
print("-" * 40)
for v in [-100, -80, -60, -40, -20, 0, 20, 40]:
    idx = np.argmin(np.abs(V - v))
    print(f"{v}\t{I_original[idx]:.3f}\t\t{I_plus_20[idx]:.3f}\t{I_minus_50[idx]:.3f}")
