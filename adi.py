#!/usr/bin/env python
# coding: utf-8

# #2. Incorporate the boundary data in the Peaceman–Rachford scheme to solve the following problem:
# 8><
# >:
# @tu(t; x; y) = (@xx + @yy)u(t; x; y) (x; y) 2 
#  = (0; 2)  (0; 4); t 2 (0; 1)
# u(0; x; y) = sin x cos y (x; y) 2 
# 
# u(t; x; y) = e􀀀2t  sin x cos y (x; y) 2 @
# ; t 2 (0; T)
# Using that the analytic solution is given by u(t; x; y) = e􀀀2t sin x cos y, perform an experimental
# error analysis.

# In[20]:


import numpy as np
import matplotlib.pyplot as plt

# Exact solution
def u_exact(t, x, y):
    return np.exp(-2*t) * np.sin(x) * np.cos(y)


# Thomas algorithm (tridiagonal solver)

def thomas(a, b, c, d):
    n = len(d)

    c_star = np.zeros(n-1)
    d_star = np.zeros(n)

    c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]

    for i in range(1, n-1):
        denom = b[i] - a[i-1] * c_star[i-1]
        c_star[i] = c[i] / denom
        d_star[i] = (d[i] - a[i-1] * d_star[i-1]) / denom

    d_star[-1] = (
        d[-1] - a[-1] * d_star[-2]
    ) / (b[-1] - a[-1] * c_star[-2])

    x = np.zeros(n)
    x[-1] = d_star[-1]

    for i in reversed(range(n-1)):
        x[i] = d_star[i] - c_star[i] * x[i+1]

    return x



# Peaceman–Rachford solver
def solve_PR(N):

    Nx = Ny = N

    hx = 2 / Nx
    hy = 4 / Ny

    # choose dt proportional to h^2
    dt = 0.2 * min(hx, hy)**2

    T = 1.0
    Nt = int(T / dt)
    dt = T / Nt  # adjust for exact final time

    x = np.linspace(0, 2, Nx + 1)
    y = np.linspace(0, 4, Ny + 1)

    # Initial condition
    U = np.sin(x[:, None]) * np.cos(y[None, :])

    mux = dt / (2 * hx**2)
    muy = dt / (2 * hy**2)

    # Tridiagonal coefficients
    ax = -mux * np.ones(Nx - 2)
    bx = (1 + 2 * mux) * np.ones(Nx - 1)
    cx = -mux * np.ones(Nx - 2)

    ay = -muy * np.ones(Ny - 2)
    by = (1 + 2 * muy) * np.ones(Ny - 1)
    cy = -muy * np.ones(Ny - 2)


    # Time stepping

    for n in range(Nt):

        t_half = (n + 0.5) * dt
        t_new = (n + 1) * dt


        # Step 1: x-implicit
        U_half = U.copy()

        for j in range(1, Ny):

            uyy = (
                U[1:Nx, j+1]
                - 2 * U[1:Nx, j]
                + U[1:Nx, j-1]
            ) / hy**2

            rhs = U[1:Nx, j] + (dt / 2) * uyy

            rhs[0] += mux * u_exact(
                t_half, x[0], y[j]
            )

            rhs[-1] += mux * u_exact(
                t_half, x[-1], y[j]
            )

            U_half[1:Nx, j] = thomas(
                ax, bx, cx, rhs
            )

        # Half-step boundary
        for i in range(Nx + 1):
            U_half[i, 0] = u_exact(
                t_half, x[i], y[0]
            )
            U_half[i, -1] = u_exact(
                t_half, x[i], y[-1]
            )

        for j in range(Ny + 1):
            U_half[0, j] = u_exact(
                t_half, x[0], y[j]
            )
            U_half[-1, j] = u_exact(
                t_half, x[-1], y[j]
            )


        # Step 2: y-implicit
        U_new = U_half.copy()

        for i in range(1, Nx):

            uxx = (
                U_half[i+1, 1:Ny]
                - 2 * U_half[i, 1:Ny]
                + U_half[i-1, 1:Ny]
            ) / hx**2

            rhs = U_half[i, 1:Ny] + (dt / 2) * uxx

            rhs[0] += muy * u_exact(
                t_new, x[i], y[0]
            )

            rhs[-1] += muy * u_exact(
                t_new, x[i], y[-1]
            )

            U_new[i, 1:Ny] = thomas(
                ay, by, cy, rhs
            )

        # Full-step boundary
        for i in range(Nx + 1):
            U_new[i, 0] = u_exact(
                t_new, x[i], y[0]
            )
            U_new[i, -1] = u_exact(
                t_new, x[i], y[-1]
            )

        for j in range(Ny + 1):
            U_new[0, j] = u_exact(
                t_new, x[0], y[j]
            )
            U_new[-1, j] = u_exact(
                t_new, x[-1], y[j])

        U = U_new 


# In[70]:


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Exact solution at final time

U_exact = u_exact(
    T,
    x[:, None],
    y[None, :])

# Maximum error
error = np.max(np.abs(U - U_exact))

print(f"Maximum error at t={T}: {error:.6e}")


# Meshgrid for plotting
X, Y = np.meshgrid(y, x)

# Plotting
fig = plt.figure(figsize=(18,5))

# Numerical solution
ax1 = fig.add_subplot(131, projection='3d')

surf1 = ax1.plot_surface(
    X, Y, U,
    cmap='viridis')

ax1.set_title('Numerical Solution')
ax1.set_xlabel('y')
ax1.set_ylabel('x')
ax1.set_zlabel('u(x,y,1)')

# Exact solution
ax2 = fig.add_subplot(132, projection='3d')

surf2 = ax2.plot_surface(
    X, Y, U_exact,
    cmap='viridis')

ax2.set_title('Analytical Solution')
ax2.set_xlabel('y')
ax2.set_ylabel('x')
ax2.set_zlabel('u(x,y,1)')

plt.tight_layout()
plt.savefig("numerical_solution.pdf", bbox_inches="tight")
plt.show()


# In[68]:


import os
print(os.getcwd())


# In[22]:


# Print table
print("\nExperimental Error Analysis")
print("-" * 60)
print(f"{'N':<10}{'h':<15}{'Error':<20}{'Order'}")
print("-" * 60)

for i, N in enumerate(Ns):

    h, err = results[i]
    p = orders[i]

    if p is None:
        print(
            f"{N:<10}"
            f"{h:<15.6f}"
            f"{err:<20.6e}"
            f"{'-'}")
    else:
        print(
            f"{N:<10}"
            f"{h:<15.6f}"
            f"{err:<20.6e}"
            f"{p:.4f}")


# In[ ]:





# In[71]:


import numpy as np
import matplotlib.pyplot as plt

# ======================================================
# Exact solution
# ======================================================
def u_exact(t, x, y):
    return np.exp(-2*t) * np.sin(x) * np.cos(y)

# ======================================================
# Thomas algorithm (tridiagonal solver)
# ======================================================
def thomas(a, b, c, d):
    n = len(d)

    c_star = np.zeros(n-1)
    d_star = np.zeros(n)

    c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]

    for i in range(1, n-1):
        denom = b[i] - a[i-1] * c_star[i-1]
        c_star[i] = c[i] / denom
        d_star[i] = (d[i] - a[i-1] * d_star[i-1]) / denom

    d_star[-1] = (
        d[-1] - a[-1] * d_star[-2]
    ) / (b[-1] - a[-1] * c_star[-2])

    x = np.zeros(n)
    x[-1] = d_star[-1]

    for i in reversed(range(n-1)):
        x[i] = d_star[i] - c_star[i] * x[i+1]

    return x


# ======================================================
# Peaceman–Rachford solver
# ======================================================
def solve_PR(N):

    Nx = Ny = N

    hx = 2 / Nx
    hy = 4 / Ny

    # choose dt proportional to h^2
    dt = 0.2 * min(hx, hy)**2

    T = 1.0
    Nt = int(T / dt)
    dt = T / Nt  # adjust for exact final time

    x = np.linspace(0, 2, Nx + 1)
    y = np.linspace(0, 4, Ny + 1)

    # Initial condition
    U = np.sin(x[:, None]) * np.cos(y[None, :])

    mux = dt / (2 * hx**2)
    muy = dt / (2 * hy**2)

    # Tridiagonal coefficients
    ax = -mux * np.ones(Nx - 2)
    bx = (1 + 2 * mux) * np.ones(Nx - 1)
    cx = -mux * np.ones(Nx - 2)

    ay = -muy * np.ones(Ny - 2)
    by = (1 + 2 * muy) * np.ones(Ny - 1)
    cy = -muy * np.ones(Ny - 2)

    # ==================================================
    # Time stepping
    # ==================================================
    for n in range(Nt):

        t_half = (n + 0.5) * dt
        t_new = (n + 1) * dt

        # ----------------------------------------------
        # Step 1: x-implicit
        # ----------------------------------------------
        U_half = U.copy()

        for j in range(1, Ny):

            uyy = (
                U[1:Nx, j+1]
                - 2 * U[1:Nx, j]
                + U[1:Nx, j-1]
            ) / hy**2

            rhs = U[1:Nx, j] + (dt / 2) * uyy

            rhs[0] += mux * u_exact(
                t_half, x[0], y[j]
            )

            rhs[-1] += mux * u_exact(
                t_half, x[-1], y[j]
            )

            U_half[1:Nx, j] = thomas(
                ax, bx, cx, rhs
            )

        # Half-step boundary
        for i in range(Nx + 1):
            U_half[i, 0] = u_exact(
                t_half, x[i], y[0]
            )
            U_half[i, -1] = u_exact(
                t_half, x[i], y[-1]
            )

        for j in range(Ny + 1):
            U_half[0, j] = u_exact(
                t_half, x[0], y[j]
            )
            U_half[-1, j] = u_exact(
                t_half, x[-1], y[j]
            )

        # ----------------------------------------------
        # Step 2: y-implicit
        # ----------------------------------------------
        U_new = U_half.copy()

        for i in range(1, Nx):

            uxx = (
                U_half[i+1, 1:Ny]
                - 2 * U_half[i, 1:Ny]
                + U_half[i-1, 1:Ny]
            ) / hx**2

            rhs = U_half[i, 1:Ny] + (dt / 2) * uxx

            rhs[0] += muy * u_exact(
                t_new, x[i], y[0]
            )

            rhs[-1] += muy * u_exact(
                t_new, x[i], y[-1]
            )

            U_new[i, 1:Ny] = thomas(
                ay, by, cy, rhs
            )

        # Full-step boundary
        for i in range(Nx + 1):
            U_new[i, 0] = u_exact(
                t_new, x[i], y[0]
            )
            U_new[i, -1] = u_exact(
                t_new, x[i], y[-1]
            )

        for j in range(Ny + 1):
            U_new[0, j] = u_exact(
                t_new, x[0], y[j]
            )
            U_new[-1, j] = u_exact(
                t_new, x[-1], y[j]
            )

        U = U_new

    # ==================================================
    # Error
    # ==================================================
    U_exact = u_exact(
        T, x[:, None], y[None, :]
    )

    error = np.max(np.abs(U - U_exact))

    return hx, error


# ======================================================
# Experimental error analysis
# ======================================================
Ns = [10, 20, 40, 80]

results = []

for N in Ns:
    h, err = solve_PR(N)
    results.append((h, err))

# Compute orders
orders = [None]

for i in range(1, len(results)):
    p = np.log2(
        results[i-1][1] /
        results[i][1]
    )
    orders.append(p)

# ======================================================
# Print table
# ======================================================
#print("\nExperimental Error Analysis")
#print("-" * 60)
#print(f"{'N':<10}{'h':<15}{'Error':<20}{'Order'}")
#print("-" * 60)

for i, N in enumerate(Ns):

    h, err = results[i]
    p = orders[i]

    if p is None:
        print(
            f"{N:<10}"
            f"{h:<15.6f}"
            f"{err:<20.6e}"
            f"{'-'}"
        )
    else:
        print(
            f"{N:<10}"
            f"{h:<15.6f}"
            f"{err:<20.6e}"
            f"{p:.4f}"
        )

# ======================================================
# Log-log convergence plot
# ======================================================
hs = [r[0] for r in results]
errs = [r[1] for r in results]

plt.figure(figsize=(6,5))
plt.loglog(hs, errs, 'o-', label='Error')
plt.loglog(
    hs,
    [errs[0]*(h/hs[0])**2 for h in hs],
    '--',
    label=r'$\mathcal{O}(h^2)$'
)

plt.xlabel("h")
plt.ylabel("Maximum Error")
plt.title("Experimental Convergence")
plt.legend()
plt.grid(True)
plt.savefig("Experimental Convergence.pdf", bbox_inches="tight")
plt.show()


# In[ ]:




