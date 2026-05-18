import numpy as np
import matplotlib.pyplot as plt
# Exact solution
def u_exact(t, x, y):
    return np.exp(-2*t) * np.sin(x) * np.cos(y)
# Thomas algorithm
def thomas(a, b, c, d):

    n = len(d)

    c_star = np.zeros(n-1)
    d_star = np.zeros(n)

    c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]

    for i in range(1, n-1):

        denom = b[i] - a[i-1]*c_star[i-1]

        c_star[i] = c[i] / denom
        d_star[i] = (d[i] - a[i-1]*d_star[i-1]) / denom

    d_star[-1] = (d[-1] - a[-1]*d_star[-2]) / (b[-1] - a[-1]*c_star[-2])

    x = np.zeros(n)
    x[-1] = d_star[-1]

    for i in reversed(range(n-1)):
        x[i] = d_star[i] - c_star[i]*x[i+1]

    return x
# Peaceman–Rachford solver

def solve_PR(N):

    T = 1.0

    Nx = Ny = N

    hx = 2 / Nx
    hy = 4 / Ny

    dt = 0.2 * min(hx, hy)**2

    Nt = int(T / dt)
    dt = T / Nt

    x = np.linspace(0, 2, Nx+1)
    y = np.linspace(0, 4, Ny+1)

    U = np.sin(x[:, None]) * np.cos(y[None, :])

    mux = dt / (2*hx**2)
    muy = dt / (2*hy**2)

    ax = -mux * np.ones(Nx-2)
    bx = (1 + 2*mux) * np.ones(Nx-1)
    cx = -mux * np.ones(Nx-2)

    ay = -muy * np.ones(Ny-2)
    by = (1 + 2*muy) * np.ones(Ny-1)
    cy = -muy * np.ones(Ny-2)

    # Time stepping

    for n in range(Nt):

        t_half = (n + 0.5)*dt
        t_new  = (n + 1)*dt
        # Step 1: x-implicit
        
        U_half = U.copy()

        for j in range(1, Ny):

            uyy = (U[1:Nx, j+1]
                - 2*U[1:Nx, j]
                + U[1:Nx, j-1]) / hy**2

            rhs = U[1:Nx, j] + (dt/2)*uyy

            rhs[0]  += mux * u_exact(t_half, x[0],  y[j])
            rhs[-1] += mux * u_exact(t_half, x[-1], y[j])

            U_half[1:Nx, j] = thomas(ax, bx, cx, rhs)

        # boundaries
        U_half[:, 0]  = u_exact(t_half, x, y[0])
        U_half[:, -1] = u_exact(t_half, x, y[-1])

        U_half[0, :]  = u_exact(t_half, x[0],  y)
        U_half[-1, :] = u_exact(t_half, x[-1], y)

        # Step 2: y-implicit

        U_new = U_half.copy()

        for i in range(1, Nx):

            uxx = (U_half[i+1, 1:Ny]
                - 2*U_half[i, 1:Ny]
                + U_half[i-1, 1:Ny]) / hx**2

            rhs = U_half[i, 1:Ny] + (dt/2)*uxx

            rhs[0]  += muy * u_exact(t_new, x[i], y[0])
            rhs[-1] += muy * u_exact(t_new, x[i], y[-1])

            U_new[i, 1:Ny] = thomas(ay, by, cy, rhs)

        # boundaries
        U_new[:, 0]  = u_exact(t_new, x, y[0])
        U_new[:, -1] = u_exact(t_new, x, y[-1])

        U_new[0, :]  = u_exact(t_new, x[0],  y)
        U_new[-1, :] = u_exact(t_new, x[-1], y)

        U = U_new

    U_exact = u_exact(T, x[:, None], y[None, :])

    error = np.max(np.abs(U - U_exact))

    return x, y, U, U_exact, hx, error

# Experimental convergence analysis

Ns = [10, 20, 40, 80]

results = []

for N in Ns:

    x, y, U, U_exact, h, err = solve_PR(N)

    results.append((h, err))

# orders
orders = [None]

for i in range(1, len(results)):

    p = np.log2(results[i-1][1] / results[i][1])

    orders.append(p)



# Final solution plot

X, Y = np.meshgrid(y, x)

fig = plt.figure(figsize=(14,5))

ax1 = fig.add_subplot(121, projection='3d')

ax1.plot_surface(X, Y, U, cmap='viridis')

ax1.set_title("Numerical Solution")
ax1.set_xlabel("y")
ax1.set_ylabel("x")

ax2 = fig.add_subplot(122, projection='3d')

ax2.plot_surface(X, Y, U_exact, cmap='viridis')

ax2.set_title("Exact Solution")
ax2.set_xlabel("y")
ax2.set_ylabel("x")

plt.tight_layout()
plt.show()


# Print table

print("\nExperimental Error Analysis")
print("-"*55)
print(f"{'N':<10}{'h':<15}{'Error':<20}{'Order'}")
print("-"*55)

for i, N in enumerate(Ns):

    h, err = results[i]
    p = orders[i]

    if p is None:

        print(f"{N:<10}{h:<15.6f}{err:<20.6e}-")

    else:

        print(f"{N:<10}{h:<15.6f}{err:<20.6e}{p:.4f}")



# Convergence plot

hs   = [r[0] for r in results]
errs = [r[1] for r in results]

plt.figure(figsize=(6,5))

plt.loglog(hs, errs, 'o-', label='Error')

plt.loglog(hs,[errs[0]*(h/hs[0])**2 for h in hs],'--',label=r'$O(h^2)$')

plt.xlabel("h")
plt.ylabel("Maximum Error")
plt.title("Experimental Convergence")
plt.legend()
plt.grid(True)

plt.show()
