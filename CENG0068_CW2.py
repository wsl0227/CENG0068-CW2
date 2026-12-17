import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.graphics.api as smg
from statsmodels.formula.api import ols

OUT = Path(__file__).resolve().parent / 'outputs'
OUT.mkdir(exist_ok=True)

# Q1.1 Full factorial design
factor_levels = {
    'Template': [5, 30],
    'T7': [0.1, 0.3],
    'MgCl2': [10, 25],
    'Temperature': [32, 35, 38]
}
factor_names = list(factor_levels.keys())
full_factorial = list(itertools.product(*factor_levels.values()))
q11 = pd.DataFrame(full_factorial, columns=factor_names)

q11 = pd.concat([q11, q11.iloc[[0, 5, 10, 23]]], ignore_index=True)
q11.index = range(1, len(q11) + 1)
q11['mRNA Yield'] = '*' 
q11['dsRNA Yield'] = '*'
print(q11.to_string())

q11.to_csv(OUT / 'Q1_1.csv', index_label='Run')

# Q1.2 Central composite design
low, high, center = -1, 1, 0
alpha = 1  
factorial_points = list(itertools.product([low, high], repeat=4))
center_points = [(center, center, center, center)] * 3
axial_points = [
    (-alpha, 0, 0, 0), (alpha, 0, 0, 0),
    (0, -alpha, 0, 0), (0, alpha, 0, 0),
    (0, 0, -alpha, 0), (0, 0, alpha, 0),
    (0, 0, 0, -alpha), (0, 0, 0, alpha)
]
all_points = factorial_points + center_points + axial_points
q12 = pd.DataFrame(all_points, columns=['RH', 'Temperature', 'SOx', 'NOx'])
q12['Point Type'] = ['Factorial']*16 + ['Centre']*3 + ['Axial']*8
q12['CO2 Capture Rate'] = '*'
q12.index = range(1, len(q12) + 1)
print(q12.to_string())
q12.to_csv(OUT / 'Q1_2.csv', index_label='Run')

with pd.ExcelWriter(OUT / 'Q1_Experimental_Design.xlsx') as writer:
    q11.to_excel(writer, sheet_name='Q1.1', index_label='Run')
    q12.to_excel(writer, sheet_name='Q1.2', index_label='Run')

# Q2 Experimental data
df = pd.DataFrame({
    'Template': [5, 5, 30, 30, 5, 17.5, 30, 17.5, 17.5, 17.5, 17.5],
    'T7': [0.1, 0.3, 0.1, 0.3, 0.2, 0.2, 0.2, 0.1, 0.2, 0.3, 0.2],
    'mRNA': [0.136, 0.212, 0.441, 0.638, 0.153, 0.319, 0.604, 0.216, 0.405, 0.316, 0.355],
    'dsRNA': [0.0035, 0.0046, 0.0095, 0.0158, 0.0044, 0.0081, 0.0123, 0.0044, 0.0114, 0.0077, 0.0085]
})
df['X1'] = ((df['Template'] - 17.5) / 12.5).round(8)
df['X2'] = ((df['T7'] - 0.2) / 0.1).round(8)
df['X1_Squared'] = df['X1']**2
df['X2_Squared'] = df['X2']**2
df['X1X2'] = df['X1'] * df['X2']

centre = (df['X1'] == 0) & (df['X2'] == 0)

settings = list(df.groupby(['X1', 'X2']).groups.values())
folds = np.array_split(np.random.default_rng(66).permutation(len(settings)), 5)

def cv_mse(formula, response):
    errors = []
    for fold in folds:
        test_index = [i for j in fold for i in settings[j]]
        test = df.loc[test_index]
        train = df.drop(test_index)
        fit = ols(formula, data=train).fit()
        errors.extend(test[response] - fit.predict(test))
    return np.mean(np.square(errors))

def calculate_Y(model, T, E):
    X1 = (T - 17.5) / 12.5
    X2 = (E - 0.2) / 0.1
    p = model.params
    return (p['Intercept'] + p['X1']*X1 + p['X2']*X2
            + p.get('X1_Squared', 0)*X1**2
            + p.get('X2_Squared', 0)*X2**2
            + p.get('X1X2', 0)*X1*X2)

models = {}
comparisons = []
for response in ['mRNA', 'dsRNA']:
    # Q2.1a / Q2.2a
    formula1 = response + ' ~ X1 + X2'
    formula2 = response + ' ~ X1 + X2 + X1_Squared + X2_Squared + X1X2'
    first_order_model = ols(formula1, data=df).fit()
    second_order_model = ols(formula2, data=df).fit()
    print('\nRegression models ' + response)
    for order, model in [(1, first_order_model), (2, second_order_model)]:
        print('\nOrder', order)
        print('Coefficients and p-values:')
        coefficients = pd.DataFrame({'Coefficient': model.params,
                                     'p-value': model.pvalues})
        print(coefficients.to_string(formatters={'Coefficient': '{:.5f}'.format,
                                                'p-value': '{:.5g}'.format}))

    comparison = pd.DataFrame({
        'Response': [response, response],
        'Model': ['First-order', 'Second-order'],
        'R-squared': [first_order_model.rsquared, second_order_model.rsquared],
        'RMSE': [np.sqrt(np.mean(first_order_model.resid**2)),
                 np.sqrt(np.mean(second_order_model.resid**2))],
        '5-fold CV MSE': [cv_mse(formula1, response), cv_mse(formula2, response)]
    })
    comparisons.append(comparison)
    print('\nModel comparison ' + response)
    print(comparison.to_string(index=False, float_format='%.5f',
                               formatters={'5-fold CV MSE': '{:.8e}'.format}))

    # Q2.1c / Q2.2c
    model = second_order_model
    models[response] = model


    centre_values = df.loc[centre, response]
    centre_mean = centre_values.mean()
    centre_std = centre_values.std()
    centre_prediction = model.params['Intercept']

    print(f'Centre point mean: {centre_mean:.5f}')
    print(f'Centre point standard deviation: {centre_std:.5f}')
    print(f'Centre point prediction: {centre_prediction:.5f}')

    fig, ax = plt.subplots(figsize=(6, 4))
    smg.interaction_plot(
        df['Template'], df['T7'], df[response],
        ax=ax, colors=['red', 'blue', 'green'], markers=['D', '^', 'o']
    )
    ax.set_title('Interaction Plot - ' + response)
    ax.set_xlabel('Template (ug/mL)')
    ax.set_ylabel(response + ' (mg/mL)')
    plt.tight_layout()
    fig.savefig(OUT / (response + '_interaction.png'), dpi=180)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(df[response], model.fittedvalues, c='blue', marker='x')
    ax.plot([df[response].min(), df[response].max()],
            [df[response].min(), df[response].max()], 'r--')
    ax.set_xlabel('Actual ' + response + ' (mg/mL)')
    ax.set_ylabel('Predicted ' + response + ' (mg/mL)')
    ax.set_title('Actual vs Predicted ' + response)
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(OUT / (response + '_actual_vs_predicted.png'), dpi=180)
    plt.show()
    plt.close(fig)

    T_vals = np.linspace(5, 30, 201)
    E_vals = np.linspace(0.1, 0.3, 201)
    T_grid, E_grid = np.meshgrid(T_vals, E_vals)
    Y_vals = calculate_Y(model, T_grid, E_grid)
    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(121)
    for E in [0.1, 0.2, 0.3]:
        ax1.plot(T_vals, calculate_Y(model, T_vals, E), label=f'T7={E:.1f}')
    ax1.set(xlabel='Template (ug/mL)', ylabel=response + ' (mg/mL)', title='Prediction profiles')
    ax1.legend()
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(T_grid, E_grid, Y_vals, cmap='viridis', alpha=0.8)
    ax2.scatter(df['Template'], df['T7'], df[response], color='black', s=15)
    ax2.set(xlabel='Template', ylabel='T7', zlabel=response, title='Response surface')
    fig.tight_layout()
    fig.savefig(OUT / (response + '_surface.png'), dpi=180)
    plt.show()
    plt.close(fig)

pd.concat(comparisons, ignore_index=True).to_csv(OUT / 'model_comparison.csv', index=False)

def search_grid(objective):
    T_low, T_high, E_low, E_high = 5., 30., 0.1, 0.3
    for step in range(3):
        T_vals = np.linspace(T_low, T_high, 501)
        E_vals = np.linspace(E_low, E_high, 501)
        T_grid, E_grid = np.meshgrid(T_vals, E_vals)
        score = objective(T_grid, E_grid)
        i, j = np.unravel_index(np.argmax(score), score.shape)

        T, E = T_grid[i, j], E_grid[i, j]
        dt, de = T_vals[1]-T_vals[0], E_vals[1]-E_vals[0]
        T_low, T_high = max(5., T-2*dt), min(30., T+2*dt)
        E_low, E_high = max(0.1, E-2*de), min(0.3, E+2*de)

    return T, E

mRNA_model, dsRNA_model = models['mRNA'], models['dsRNA']
T_m, E_m = search_grid(lambda T, E: calculate_Y(mRNA_model, T, E))
T_d, E_d = search_grid(lambda T, E: -calculate_Y(dsRNA_model, T, E))
print('\nQ2.1c Individual mRNA maximum (Template, T7, response):')
print(f'{T_m:.5f}, {E_m:.5f}, {calculate_Y(mRNA_model, T_m, E_m):.5f}')
print('Q2.2c Individual dsRNA minimum (Template, T7, response):')
print(f'{T_d:.5f}, {E_d:.5f}, {calculate_Y(dsRNA_model, T_d, E_d):.5f}')

# Q2.3 maximise mRNA subject to dsRNA/mRNA < 0.023.
def feasible_mRNA(T, E):
    m = calculate_Y(mRNA_model, T, E)
    d = calculate_Y(dsRNA_model, T, E)
    feasible = (m > 0) & (d/m < 0.023)
    return np.where(feasible, m, -np.inf)

T_best, E_best = search_grid(feasible_mRNA)

T_local = np.clip(np.round(T_best, 5) + np.arange(-5, 6)*1e-5, 5, 30)
E_local = np.clip(np.round(E_best, 5) + np.arange(-5, 6)*1e-5, 0.1, 0.3)
T_local, E_local = np.meshgrid(np.round(T_local, 5), np.round(E_local, 5))
score = feasible_mRNA(T_local, E_local)
i, j = np.unravel_index(np.argmax(score), score.shape)
T_best, E_best = T_local[i, j], E_local[i, j]
m_best = calculate_Y(mRNA_model, T_best, E_best)
d_best = calculate_Y(dsRNA_model, T_best, E_best)
ratio = d_best/m_best
print('\nQ2.3 Numerical optimum at five decimal places')
print(f'Template: {T_best:.5f} ug/mL')
print(f'T7:       {E_best:.5f} uM')
print(f'mRNA:     {m_best:.5f} mg/mL')
print(f'dsRNA:    {d_best:.5f} mg/mL')
print(f'Ratio: {ratio:.12f}')

T_vals = np.linspace(5, 30, 1001)
E_vals = np.linspace(0.1, 0.3, 1001)
T_grid, E_grid = np.meshgrid(T_vals, E_vals)
m_grid = calculate_Y(mRNA_model, T_grid, E_grid)
d_grid = calculate_Y(dsRNA_model, T_grid, E_grid)
ratio_grid = d_grid/m_grid
feasible = (m_grid > 0) & (ratio_grid < 0.023)
fig, ax = plt.subplots(figsize=(8, 5.6), layout='constrained')
cf = ax.contourf(T_grid, E_grid, np.where(feasible, m_grid, np.nan), levels=20, cmap='viridis')
ax.contour(T_grid, E_grid, ratio_grid, levels=[0.023], colors='black')
ax.scatter(df['Template'], df['T7'], marker='o', facecolors='none', edgecolors='black',
           label='Experiment', clip_on=False)
ax.scatter(T_best, E_best, color='red', marker='*', s=120,
           label='Numerical optimum', clip_on=False)
ax.set(xlabel='Template (ug/mL)', ylabel='T7 (uM)',
       title='Feasible mRNA response (blank = infeasible)', xlim=(5, 30), ylim=(0.1, 0.3))
fig.colorbar(cf, ax=ax, label='Predicted mRNA (mg/mL)')
ax.legend(loc='lower left', fontsize=8)

axins = ax.inset_axes([0.18, 0.54, 0.38, 0.34])
TZ, EZ = np.meshgrid(np.linspace(5, 5.22, 251), np.linspace(0.297, 0.3, 251))
MZ = calculate_Y(mRNA_model, TZ, EZ)
DZ = calculate_Y(dsRNA_model, TZ, EZ)
axins.contourf(TZ, EZ, np.where((MZ > 0) & (DZ/MZ < 0.023), MZ, np.nan),
               levels=cf.levels, cmap='viridis')
axins.contour(TZ, EZ, DZ/MZ, levels=[0.023], colors='black')
axins.set(title='Upper-left detail', xlim=(5, 5.22), ylim=(0.297, 0.3),
          xticks=[5, 5.1, 5.2], yticks=[0.297, 0.298, 0.299, 0.3])
axins.tick_params(labelsize=8)
axins.title.set_fontsize(9)
ax.annotate('Small feasible region', xy=(5.06, 0.2993), xytext=(7, 0.289), fontsize=8,
            arrowprops={'arrowstyle': '->', 'color': '0.4'})
fig.savefig(OUT / 'Q2_3_feasible_region.png', dpi=200)
plt.show()
plt.close(fig)
print('Upper left corner: mRNA = {:.5f}, dsRNA/mRNA = {:.5f}'.format(
    calculate_Y(mRNA_model, 5, 0.3),
    calculate_Y(dsRNA_model, 5, 0.3)/calculate_Y(mRNA_model, 5, 0.3)))
print('Trial 7 measured ratio:', df.loc[6, 'dsRNA']/df.loc[6, 'mRNA'])

#Q2.3 Supplementary results
print(f'mRNA maximum ratio: {calculate_Y(dsRNA_model, T_m, E_m)/calculate_Y(mRNA_model, T_m, E_m):.5f}')
print(f'dsRNA minimum ratio: {calculate_Y(dsRNA_model, T_d, E_d)/calculate_Y(mRNA_model, T_d, E_d):.5f}')
print(f'Trial 7 predicted mRNA: {calculate_Y(mRNA_model, 30, 0.2):.5f}')