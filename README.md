# Modeling_-Ecological_Dynamics
Implemented Lotka-Volterra model on the given data set with analysis

### Project Overview Breakdown Included inside the README:
* **Mathematical Framework**: Clearly outlines the Lotka-Volterra differential equations ($\frac{dx}{dt}$ and $\frac{dy}{dt}$) alongside definitions for the biological coefficients ($\alpha, \beta, \delta, \gamma$).
* **Optimization Formulation**: Explains how the nonlinear least-squares residual function connects the `scipy.integrate.solve_ivp` simulator to the `scipy.optimize.least_squares` optimizer.
* **Usage & Requirements**: Documented dependencies (`numpy`, `scipy`, `matplotlib`) and terminal instructions for easy replication.
* **Code Implementation Walkthrough**: Succinct descriptions of every function block (`lv_ode`, `simulate_lv`, `residuals`) ensuring clean code maintainability.
* **Developer Note**: A tip pointing out that the plotting block currently showcases the `guess` parameter array, prompting the user to swap it with `best_params` to view the fitted optimization output.
