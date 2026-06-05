import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp   # ODE solver
from scipy.optimize import least_squares  # parameter fitting

import numpy as np
import matplotlib.pyplot as plt

url = "http://people.whitman.edu/~hundledr/courses/M250F03/LynxHare.txt"
data = np.loadtxt(url)

year = data[:, 0]
hare = data[:, 1]   # prey
lynx = data[:, 2]   # predator

def lv_ode(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]

def simulate_lv(t_span, t_eval, x0, y0, params):
    alpha, beta, delta, gamma = params
    sol = solve_ivp(
        lv_ode, t_span, [x0, y0],
        t_eval=t_eval,
        args=(alpha, beta, delta, gamma),
        dense_output=False
    )
    return sol.y[0], sol.y[1]   # x(t), y(t)

def residuals(params, t_eval, x0, y0, hare_data, lynx_data):
    x_sim, y_sim = simulate_lv((t_eval[0], t_eval[-1]), t_eval, x0, y0, params)
    res_x = x_sim - hare_data      # error for hare
    res_y = y_sim - lynx_data      # error for lynx
    return np.concatenate([res_x, res_y])

t_eval = np.arange(len(year))          # 0,1,2,... same length as data
t_span = (t_eval[0], t_eval[-1])

x0 = hare[0]
y0 = lynx[0]
guess = np.array([0.5, 0.02, 0.01, 0.5])

result = least_squares(
    residuals,
    guess,
    args=(t_eval, x0, y0, hare, lynx),
    bounds=(0, np.inf)   # parameters >= 0
)
best_params = result.x
print("Best-fit parameters:", best_params)

x_sim, y_sim = simulate_lv(t_span, t_eval, x0, y0, guess)


plt.figure()
plt.plot(year, hare, 'o-',color='black', label="Hare (prey)")
plt.plot(year, x_sim, '-', color='blue', label="Hare model (guess)")
plt.xlabel("Year")
plt.ylabel("Population index")
plt.legend()
plt.tight_layout()

plt.figure()
plt.plot(year, lynx, 'o-',color='orange', label="Lynx (predator)")
plt.plot(year, y_sim, '-',color='green', label="Lynx model (guess)")
plt.xlabel("Year")
plt.ylabel("Population index")
plt.legend()
plt.tight_layout()



plt.show()
