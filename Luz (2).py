import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Параметры модели из статьи Pandit et al. (2001)
E_K = -85.0  # мВ, калиевый равновесный потенциал
g_K1 = 0.024  # мкСм, максимальная проводимость I_K1
K_o = 5.4     # мМ, внешняя концентрация K+

# Физические константы
R = 8314.0    # мДж/моль·K
F = 96487.0   # Кл/моль
T = 295.0     # K (22°C)

# Точное уравнение I_K1 из Appendix статьи
def I_K1(V, g_K1):
    term1 = 48.0 / (np.exp((V + 37.0)/25.0) + np.exp(-(V + 37.0)/25.0)) + 10.0
    term2 = 0.0001 / (1.0 + np.exp((V - E_K - 76.77)/17.0))
    
    term3_numerator = g_K1 * (V - E_K - 1.73)
    term3_denominator = 1.0 + np.exp(1.613 * F * (V - E_K - 1.73) / (R * T))
    term3 = term3_numerator / term3_denominator
    
    term4 = 1.0 / (1.0 + np.exp((K_o - 0.9988)/(-0.124)))
    
    I = term1 * term2 + term3 * term4
    return I

# Экспериментальные данные Control
v_control = np.array([60, 50, 40, 30, 20, 10, 0, -10, -20, -30, -40, -50, -60, -70, -80, -90, -100, -110, -120])
I_control_mean = np.array([
    0.4433333333333333, 0.3815, 0.24166666666666667, 0.35833333333333334,
    0.22766666666666666, 0.24883333333333332, 0.30966666666666665, 0.345,
    0.45166666666666666, 0.6233333333333334, 1.0350000000000001, 1.43,
    1.6266666666666667, 0.9849999999999999, -0.10166666666666664, -3.08,
    -7.003333333333333, -10.646666666666667, -13.943333333333333
])
I_control_std = np.array([
    0.34168211347196203, 0.34855917718516605, 0.21830406928563348,
    0.2872049210349062, 0.18043576881169288, 0.2207880582519505,
    0.2656506477813798, 0.21977351978798548, 0.3134617467358125,
    0.35319494145112923, 0.3487549282805903, 0.31610124960208585,
    0.28717010057919773, 0.26120872879748896, 0.3121805033416832,
    0.6094259594077035, 1.5767646199311622, 2.3549069337590915,
    2.7242515791803625
])

# Luzindol данные
v_luz = v_control.copy()
I_luz_mean = np.array([
    0.12166666666666666, 0.11833333333333333, 0.10666666666666667,
    0.15666666666666665, 0.14666666666666667, 0.17500000000000002,
    0.14833333333333334, 0.31, 0.48666666666666664, 0.6083333333333334,
    0.7516666666666666, 0.7616666666666667, 0.6933333333333334,
    0.44500000000000006, -0.15999999999999998, -1.4349999999999998,
    -3.276666666666667, -5.04, -6.41
])
I_luz_std = np.array([
    0.09174239296348594, 0.0722264956000682, 0.06531972647421813,
    0.11809600614189572, 0.10856641592438555, 0.10193134944657607,
    0.060138728508895734, 0.36807607909235285, 0.4608542792105404,
    0.5562882945619714, 0.5838293129559929, 0.5170847770594941,
    0.38728112097889134, 0.32297058689608243, 0.3160379724020517,
    0.57569957443097, 1.245771514631261, 1.8270303774157688, 2.2438092610558495
])

# Диапазон напряжений для модели
V_model = np.linspace(-120, 60, 200)

# Функция для калибровки модели
def calibrate_model(v_exp, I_exp, I_err=None):
    """Калибрует модель под экспериментальные данные"""
    
    def error_function(params):
        g, scale = params
        I_model = I_K1(v_exp, g) * scale
        if I_err is not None:
            weights = 1.0 / (I_err ** 2 + 1e-6)
            error = np.sum(weights * (I_model - I_exp) ** 2)
        else:
            error = np.sum((I_model - I_exp) ** 2)
        return error
    
    initial_guess = [0.024, 1.0]
    bounds = [(0.001, 0.1), (0.1, 10.0)]
    
    result = minimize(error_function, x0=initial_guess, bounds=bounds, method='L-BFGS-B')
    return result.x

# Калибровка моделей
g_control, scale_control = calibrate_model(v_control, I_control_mean, I_control_std)
g_luz, scale_luz = calibrate_model(v_luz, I_luz_mean, I_luz_std)

# Рассчитаем моделированные кривые
I_model_control = I_K1(V_model, g_control) * scale_control
I_model_luz = I_K1(V_model, g_luz) * scale_luz

# ВАРИАНТ 1: Отдельные графики
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

# График 1: Control
ax1 = axes1[0]
ax1.errorbar(v_control, I_control_mean, yerr=I_control_std,
             fmt='o', color='black', markersize=5, capsize=3,
             linewidth=1.2, alpha=0.8)
ax1.plot(V_model, I_model_control, 'k-', linewidth=2)
ax1.set_xlabel('Мембранный потенциал (мВ)', fontsize=12)
ax1.set_ylabel('Ток I_K1 (нА)', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.axhline(0, color='black', linewidth=0.8)
ax1.axvline(0, color='black', linewidth=0.8)
ax1.set_xlim(-125, 65)

# График 2: Luzindol
ax2 = axes1[1]
ax2.errorbar(v_luz, I_luz_mean, yerr=I_luz_std,
             fmt='s', color='black', markersize=5, capsize=3,
             linewidth=1.2, alpha=0.8)
ax2.plot(V_model, I_model_luz, 'k-', linewidth=2)
ax2.set_xlabel('Мембранный потенциал (мВ)', fontsize=12)
ax2.set_ylabel('Ток I_K1 (нА)', fontsize=12)
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.axhline(0, color='black', linewidth=0.8)
ax2.axvline(0, color='black', linewidth=0.8)
ax2.set_xlim(-125, 65)

# Настроим одинаковые пределы по y
y_min = min(np.min(I_control_mean - I_control_std), np.min(I_luz_mean - I_luz_std), -15)
y_max = max(np.max(I_control_mean + I_control_std), np.max(I_luz_mean + I_luz_std), 3)
for ax in axes1:
    ax.set_ylim(y_min, y_max)

plt.tight_layout()
plt.savefig('IK1_separate_plots.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# ВАРИАНТ 2: Совмещенный график
fig2, ax = plt.subplots(figsize=(10, 7), dpi=300)

# Control - эксперимент и модель
ax.errorbar(v_control, I_control_mean, yerr=I_control_std,
            fmt='o', color='black', markersize=6, capsize=4,
            linewidth=1.5, alpha=0.8, label='Control (эксп.)')
ax.plot(V_model, I_model_control, 'k-', linewidth=2.5, label='Control (модель)')

# Luzindol - эксперимент и модель
ax.errorbar(v_luz, I_luz_mean, yerr=I_luz_std,
            fmt='s', color='gray', markersize=6, capsize=4,
            linewidth=1.5, alpha=0.8, label='Luzindol 1 µM (эксп.)')
ax.plot(V_model, I_model_luz, 'k--', linewidth=2.5, label='Luzindol (модель)')

ax.set_xlabel('Мембранный потенциал (мВ)', fontsize=12)
ax.set_ylabel('Ток I_K1 (нА)', fontsize=12)
ax.grid(True, linestyle=':', alpha=0.5)
ax.axhline(0, color='black', linewidth=0.8)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlim(-125, 65)
ax.set_ylim(y_min, y_max)
ax.legend(fontsize=10, loc='upper left')

plt.tight_layout()
plt.savefig('IK1_combined_plot.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# ВАРИАНТ 3: Совмещенный без легенды (только данные)
fig3, ax = plt.subplots(figsize=(10, 7), dpi=300)

# Control
ax.errorbar(v_control, I_control_mean, yerr=I_control_std,
            fmt='o', color='black', markersize=5, capsize=3,
            linewidth=1.2, alpha=0.8)
ax.plot(V_model, I_model_control, 'k-', linewidth=2)

# Luzindol
ax.errorbar(v_luz, I_luz_mean, yerr=I_luz_std,
            fmt='s', color='gray', markersize=5, capsize=3,
            linewidth=1.2, alpha=0.8)
ax.plot(V_model, I_model_luz, 'k--', linewidth=2)

ax.set_xlabel('Мембранный потенциал (мВ)', fontsize=12)
ax.set_ylabel('Ток I_K1 (нА)', fontsize=12)
ax.grid(True, linestyle=':', alpha=0.5)
ax.axhline(0, color='black', linewidth=0.8)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlim(-125, 65)
ax.set_ylim(y_min, y_max)

plt.tight_layout()
plt.savefig('IK1_combined_no_legend.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# Вывод результатов калибровки
print("РЕЗУЛЬТАТЫ КАЛИБРОВКИ МОДЕЛЕЙ:")
print("=" * 60)
print(f"\nControl (эксперимент):")
print(f"  g_K1 = {g_control:.6f}")
print(f"  Масштабный коэффициент = {scale_control:.3f}")
print(f"  Эффективная проводимость = {g_control*scale_control:.6f}")

print(f"\nLuzindol 1 µM (эксперимент):")
print(f"  g_K1 = {g_luz:.6f}")
print(f"  Масштабный коэффициент = {scale_luz:.3f}")
print(f"  Эффективная проводимость = {g_luz*scale_luz:.6f}")

print(f"\nИЗМЕНЕНИЕ ПОД ВЛИЯНИЕМ LUZINDOL:")
print(f"  Отношение проводимостей (Luzindol/Control) = {g_luz*scale_luz/(g_control*scale_control):.3f}")
print(f"  Процентное изменение = {(g_luz*scale_luz/(g_control*scale_control) - 1)*100:.1f}%")
