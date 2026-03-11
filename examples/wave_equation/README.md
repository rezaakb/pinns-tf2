## 1D Wave Equation
Given the wave equation:

$$ u_{tt} = c^2 u_{xx}, $$

with wave speed $c = 1$, domain $x \in [0, 1]$ and $t \in [0, 1]$, and the initial and boundary conditions:
$$u(0, x) = \sin(\pi x), $$
$$u_t(0, x) = 0, $$
$$u(t, 0) = 0,$$
$$u(t, 1) = 0.$$

The exact solution is $u(x, t) = \sin(\pi x) \cos(\pi t)$.

### Problem Setup

| 1D Wave Equation | |
|------------------------------|---|
| PDE equation | $f = u_{tt} - c^2 u_{xx}$ |
| Initial condition (displacement) | $u(0, x) = \sin(\pi x)$ |
| Initial condition (velocity) | $u_t(0, x) = 0$ |
| Dirichlet boundary conditions | $u(t, 0) = u(t, 1) = 0$ |
| The output of net | $[u(t, x)]$ |
| Layers of net | $[2] + 5 \times [50] + [1]$ |
| Sample count from collection points | $10000$ |
| Sample count from initial conditions | $100$ |
| Sample count from boundary conditions | $100$ |
| Loss function | $\text{MSE}_0 + \text{MSE}_b + \text{MSE}_c$ |
