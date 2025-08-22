import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# Define the SIR model ODEs
def sir_model(t, y, beta, gamma, N):
    S, I, R = y
    dSdt = -beta * S * I / N             # change in susceptibles
    dIdt = beta * S * I / N - gamma * I  # change in infecteds
    dRdt = gamma * I                     # change in recovereds
    return [dSdt, dIdt, dRdt]

# Solve the SIR model over time
def solve_sir(beta, gamma, S0, I0, R0, t_eval, N):
    # Integrate the SIR ODEs from t=0 to t=T using RK45
    sol = solve_ivp(
        sir_model,                 
        [t_eval[0], t_eval[-1]],   # time range
        [S0, I0, R0],              # initial conditions
        args=(beta, gamma, N),     # parameters to pass to sir_model
        t_eval=t_eval,             # time points at which to store solution
        method='RK45'
    )
    return sol.y[1]  # return only the infected trajectory I(t)

# Poisson negative log-likelihood to minimise
def poisson_nll(params, t_eval, I_obs, S0, I0, R0, N):
    beta, gamma = params
    if beta <= 0 or gamma <= 0:
        return np.inf  # invalid parameter values

    I_model = solve_sir(beta, gamma, S0, I0, R0, t_eval, N)  # predicted I(t)
    I_model = np.maximum(I_model, 1e-6)  # avoid log(0)

    # Compute the Poisson negative log-likelihood
    return np.sum(I_model - I_obs * np.log(I_model))

# Generate synthetic epidemic data from known parameters 
N = 763                 # total population
beta_true = 1.5         # true transmission rate
gamma_true = 0.5        # true recovery rate
I0 = 1                  # initial number of infected individuals
R0 = 0                  # initial number of recovered individuals
S0 = N - I0 - R0        # initial number of susceptibles

days = np.arange(0, 14)  # 14 days of epidemic data
I_clean = solve_sir(beta_true, gamma_true, S0, I0, R0, days, N)  # true I(t)
I_obs = np.random.poisson(I_clean)  # Add Poisson observation noise

# Perform MLE by minimising the Poisson NLL 
result = minimize(
    poisson_nll,                    # objective function
    x0=[0.5, 0.1],                  # initial guess for [beta, gamma]
    args=(days, I_obs, S0, I0, R0, N),  # additional args passed to poisson_nll
    bounds=[(1e-6, 5), (1e-6, 5)]   # parameter bounds (must be positive)
)
beta_mle, gamma_mle = result.x

# Evaluate fitted model at MLE estimates
I_pred = solve_sir(beta_mle, gamma_mle, S0, I0, R0, days, N)

# Plot observed data, true trajectory and MLE fit 
plt.figure(figsize=(10,6))
plt.plot(days, I_clean, label='True trajectory', linestyle='--', alpha=0.7)
plt.scatter(days, I_obs, label='Observed (Poisson)', color='black')
plt.plot(days, I_pred, label=f'MLE fit β={beta_mle:.3f}, γ={gamma_mle:.3f}', color='green')
plt.xlabel('Day')
plt.ylabel('Infected count')
plt.title('MLE fit using Poisson likelihood')
plt.legend()
plt.grid(True)
plt.show()







