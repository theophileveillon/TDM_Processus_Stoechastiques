#TDM Processus stoechastiques (part1)
from random import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit
import os

os.makedirs("img_1D", exist_ok=True)

# ----------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------
beta = 1 
kappa = 0.6

S0 = 990
R0 = 0
Z0 = 10
N = 1000

# ----------------------------------------------------------------------------
# Question 2
# ----------------------------------------------------------------------------

T_Q2= np.linspace(0, 50, 100)

def modele_deterministe(y, t, kappa_param, beta_param):
    S, R, Z = y

    dSdt = -beta_param * S * Z / N
    dRdt = kappa_param * S * Z / N
    dZdt = (beta_param-kappa_param) * S * Z / N

    return [dSdt, dRdt, dZdt]

Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q2, args=(kappa, beta))
S = Solve[:, 0]
R = Solve[:, 1]
Z = Solve[:, 2]
plt.figure(figsize=(10, 6))
plt.plot(T_Q2, S, label="S(t)")
plt.plot(T_Q2, R, label="R(t)")
plt.plot(T_Q2, Z, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("img_1D/question2.png")
plt.close()

# ----------------------------------------------------------------------------
# Question 4
# ----------------------------------------------------------------------------

chi = Z / S

def exponentielle(t, A, lamb):
    return A * np.exp(lamb * t)

parametres, covariance = curve_fit(
    exponentielle,
    T_Q2,
    chi,
    p0=[chi[0], 0.1]
)

A, lamb = parametres

chi_interpole = exponentielle(T_Q2, A, lamb)
plt.figure(figsize=(10, 6))
plt.plot(T_Q2, chi, label=rf"$\chi(t)$")
plt.plot(T_Q2, chi_interpole, "--", label=rf"$\chi_{{interpolé}}(t) = {A:.4f} \times e^{{{lamb:.4f}t}}$")
plt.xlabel("Temps")
plt.ylabel("Rapport Population")
plt.legend()
plt.grid()
plt.savefig("img_1D/question4.png")
plt.close()


# ----------------------------------------------------------------------------
# Question 5
# ----------------------------------------------------------------------------

kappa_list = [0.9, 1.0, 1.1]
T_Q5 = np.linspace(0, 50, 100)

Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q5, args=(kappa_list[2], beta))
S_1_1 = Solve[:, 0]
R_1_1 = Solve[:, 1]
Z_1_1 = Solve[:, 2]

plt.figure(figsize=(10, 6))
plt.plot(T_Q5, S_1_1, label="S(t)")
plt.plot(T_Q5, R_1_1, label="R(t)")
plt.plot(T_Q5, Z_1_1, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("img_1D/question5_kappa1,1.png")
plt.close()

T_Q5 = np.linspace(0, 1000, 100)
Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q5, args=(kappa_list[1], beta))
S_1_0 = Solve[:, 0]
R_1_0 = Solve[:, 1]
Z_1_0 = Solve[:, 2]

plt.figure(figsize=(10, 6))

plt.plot(T_Q5, S_1_0, label="S(t)")
plt.plot(T_Q5, R_1_0, label="R(t)")
plt.plot(T_Q5, Z_1_0, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("img_1D/question5_kappa1.png")
plt.close()

T_Q5 = np.linspace(0, 100, 100)

Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q5, args=(kappa_list[0], beta))
S_0_9 = Solve[:, 0]
R_0_9 = Solve[:, 1]
Z_0_9 = Solve[:, 2]

plt.figure(figsize=(10, 6))

plt.plot(T_Q5, S_0_9, label="S(t)")
plt.plot(T_Q5, R_0_9, label="R(t)")
plt.plot(T_Q5, Z_0_9, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("img_1D/question5_kappa0,9.png")
plt.close()

# ----------------------------------------------------------------------------
# Question 8
# ----------------------------------------------------------------------------

def evenement(t, S, R, Z, N, beta, kappa):
    lambdaTau = (beta + kappa) * S * Z / N
    u1 = np.random.uniform(0, 1)
    u2 = np.random.uniform(0, 1)
    delta_t = -np.log(u1)/lambdaTau
    Pz = beta  / (beta + kappa)
    Pr = kappa / (beta + kappa)
    if u2 < Pz:
        return [t+delta_t, S-1, R, Z+1]
    else:
        return [t+delta_t, S, R+1, Z-1]

def modele_stochastique(S0, R0, Z0, N, beta, kappa, Tmax):
    t = 0
    S = S0
    R = R0
    Z = Z0
    T = [t]
    S_list = [S]
    R_list = [R]
    Z_list = [Z]

    while S > 0 and Z > 0:
        event = evenement(t, S, R, Z, N, beta, kappa)
        t = event[0]
        S = event[1]
        R = event[2]
        Z = event[3]

        if t > Tmax:
            break

        T.append(t)
        S_list.append(S)
        R_list.append(R)
        Z_list.append(Z)

    return np.array(T), np.array(S_list), np.array(R_list), np.array(Z_list)

# ----------------------------------------------------------------------------
# Question 9
# ----------------------------------------------------------------------------

kappa_q9 = 0.8
Tmax_q9 = np.inf

S0_q9 = 990
Z0_q9 = 10

T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0_q9, R0, Z0_q9, N, beta, kappa_q9, Tmax_q9)

plt.figure(figsize=(10, 6))

plt.step(T_Sto_q9, S_Sto_q9, color="blue", label=rf"$S_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, R_Sto_q9, color="green", label=rf"$R_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, Z_Sto_q9, color="red", label=rf"$Z_{{stoechastique}}(t)$", where = "post")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_1D/question9_def_modele_S0_{S0_q9}_Z0_{Z0_q9}.png")
plt.close()

Z_zoom_q9 = Z0_q9 + 5
idx = np.argmax(Z_Sto_q9 >= Z_zoom_q9) if (Z_Sto_q9 >= Z_zoom_q9).any() else len(Z_Sto_q9) - 1
T_zoom = T_Sto_q9[:idx + 1]

plt.figure(figsize=(10, 6))

plt.step(T_zoom, S_Sto_q9[:idx + 1] - S_Sto_q9[0], color="blue", linewidth = 1.5, label=r"$S_{stochastique}(t)-S_0$", where = "post")
plt.step(T_zoom, R_Sto_q9[:idx + 1] - R_Sto_q9[0], color="green", linewidth = 1.5, label=r"$R_{stochastique}(t)-R_0$", where = "post")
plt.step(T_zoom, Z_Sto_q9[:idx + 1] - Z_Sto_q9[0], color="red", linewidth = 1.5, label=r"$Z_{stochastique}(t)-Z_0$", where = "post")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_1D/question9_def_modele_zoom_S0_{S0_q9}_Z0_{Z0_q9}.png")
plt.close()



T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Det_q9, args=(kappa_q9, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]

plt.figure(figsize=(10, 6))

plt.step(T_Sto_q9, S_Sto_q9, color="blue", alpha=0.30, label=rf"$S_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, R_Sto_q9, color="green", alpha=0.30, label=rf"$R_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, Z_Sto_q9, color="red", alpha=0.30, label=rf"$Z_{{stoechastique}}(t)$", where = "post")
plt.plot(T_Det_q9, S_Det_q9, color="blue", label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, color="green", label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, color="red", label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_1D/question9_S0_{S0_q9}_Z0_{Z0_q9}.png")
plt.close()


S0_q9 = 900
Z0_q9 = 100
T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0_q9, R0, Z0_q9, N, beta, kappa_q9, Tmax_q9)
T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0_q9, R0, Z0_q9], T_Det_q9, args=(kappa_q9, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]

plt.figure(figsize=(10, 6))

plt.step(T_Sto_q9, S_Sto_q9, color="blue", alpha=0.30, label=rf"$S_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, R_Sto_q9, color="green", alpha=0.30, label=rf"$R_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, Z_Sto_q9, color="red", alpha=0.30, label=rf"$Z_{{stoechastique}}(t)$", where = "post")
plt.plot(T_Det_q9, S_Det_q9, color="blue", label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, color="green", label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, color="red", label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_1D/question9_S0_{S0_q9}_Z0_{Z0_q9}.png")
plt.close()


S0_q9 = 800
Z0_q9 = 200
T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0_q9, R0, Z0_q9, N, beta, kappa_q9, Tmax_q9)
T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0_q9, R0, Z0_q9], T_Det_q9, args=(kappa_q9, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]

plt.figure(figsize=(10, 6))

plt.step(T_Sto_q9, S_Sto_q9, color="blue", alpha=0.30, label=rf"$S_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, R_Sto_q9, color="green", alpha=0.30, label=rf"$R_{{stoechastique}}(t)$", where = "post")
plt.step(T_Sto_q9, Z_Sto_q9, color="red", alpha=0.30, label=rf"$Z_{{stoechastique}}(t)$", where = "post")
plt.plot(T_Det_q9, S_Det_q9, color="blue", label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, color="green", label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, color="red", label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_1D/question9_S0_{S0_q9}_Z0_{Z0_q9}.png")
plt.close()


# ----------------------------------------------------------------------------
# Question 10
# ----------------------------------------------------------------------------

Tmax_q10 = np.inf
n = 20
N_q10 = 10000
kappa_q10 = 0.8
Z0_liste_q10 = np.array([1, 10, 100])
S0_liste_q10 = N_q10 - Z0_liste_q10

for j in range(len(Z0_liste_q10)):

    S0_q10 = S0_liste_q10[j]
    Z0_q10 = Z0_liste_q10[j]
    T_zoom_max = 0
    Z_zoom_q10 = Z0_q10 + 4

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    T_Sto_max = 0

    for i in range(n):

        T_Sto_q10, S_Sto_q10, R_Sto_q10, Z_Sto_q10 = modele_stochastique(S0_q10, R0, Z0_q10, N, beta, kappa_q10, Tmax_q10)
        
        T_Sto_max = max(T_Sto_max, T_Sto_q10[-1])

        ax1.step(T_Sto_q10, S_Sto_q10, color="blue", alpha=0.30, linewidth = 1.5, label=r"$S_{stochastique}(t)$" if i == 0 else None, where ="post")
        ax1.step(T_Sto_q10, R_Sto_q10, color="green", alpha=0.30, linewidth = 1.5, label=r"$R_{stochastique}(t)$" if i == 0 else None, where ="post")
        ax1.step(T_Sto_q10, Z_Sto_q10, color="red", alpha=0.30, linewidth = 1.5, label=r"$Z_{stochastique}(t)$" if i == 0 else None, where ="post")
        
        atteint = Z_Sto_q10 >= Z_zoom_q10
        idx = np.argmax(atteint) if atteint.any() else len(Z_Sto_q10) - 1

        T_zoom_max = max(T_zoom_max, T_Sto_q10[idx])

        T_cut = T_Sto_q10[:idx + 1]
        ax2.step(T_cut, S_Sto_q10[:idx + 1] - S0_q10, color="blue", alpha=0.30, linewidth = 1.5, label=r"$S_{stochastique}(t)-S_0$" if i == 0 else None, where = "post")
        ax2.step(T_cut, R_Sto_q10[:idx + 1] - R0, color="green", alpha=0.30, linewidth = 1.5, label=r"$R_{stochastique}(t)-R_0$" if i == 0 else None, where = "post")
        ax2.step(T_cut, Z_Sto_q10[:idx + 1] - Z0_q10, color="red", alpha=0.30, linewidth = 1.5, label=r"$Z_{stochastique}(t)-Z_0$" if i == 0 else None, where = "post")

    T_Det_q10 = np.linspace(0, T_Sto_max, 500)
    Solve = odeint( modele_deterministe, [S0_q10, R0, Z0_q10], T_Det_q10, args=(kappa_q10, beta))

    S_Det_q10 = Solve[:, 0]
    R_Det_q10 = Solve[:, 1]
    Z_Det_q10 = Solve[:, 2]

    T_Det_zoom = np.linspace(0, T_zoom_max, 500)
    Solve_zoom = odeint(modele_deterministe, [S0_q10, R0, Z0_q10], T_Det_zoom, args=(kappa_q10, beta))
    
    ax1.plot(T_Det_q10, S_Det_q10, color="blue", linewidth=2, label=r"$S_{deterministe}(t)$")
    ax1.plot(T_Det_q10, R_Det_q10, color="green", linewidth=2, label=r"$R_{deterministe}(t)$")
    ax1.plot(T_Det_q10, Z_Det_q10, color="red", linewidth=2, label=r"$Z_{deterministe}(t)$")

    ax2.plot(T_Det_zoom, Solve_zoom[:, 0] - S0_q10, color="blue", linewidth=2, label=r"$S_{deterministe}(t)-S_0$")
    ax2.plot(T_Det_zoom, Solve_zoom[:, 1] - R0, color="green", linewidth=2, label=r"$R_{deterministe}(t)-R_0$")
    ax2.plot(T_Det_zoom, Solve_zoom[:, 2] - Z0_q10, color="red", linewidth=2, label=r"$Z_{deterministe}(t)-Z_0$")

    ax1.set_xlabel("Temps")
    ax1.set_ylabel("Population")
    ax1.legend()
    ax1.grid()

    ax2.set_xlabel("Temps")
    ax2.set_ylabel("Population")
    ax2.legend()
    ax2.grid()

    fig1.savefig(f"img_1D/question10_S0_{S0_q10}_Z0_{Z0_q10}.png")
    plt.close(fig1)
   
    fig2.savefig(f"img_1D/question10_Z_inf_{Z_zoom_q10}_S0_{S0_q10}_Z0_{Z0_q10}.png")
    plt.close(fig2)
    

# ----------------------------------------------------------------------------
# Question 11
# ----------------------------------------------------------------------------

Tmax_q11 = np.inf
beta_q11 = 1
kappa_q11 = 0.8
n_q11 = 1000
S0_q11 = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 999])
Z0_q11 = 1
R0_q11 = 0

def proba(n, S0, R0, Z0, N, beta, kappa, Tmax):
    nb_ext = 0
    for _ in range(n):
        T, S, R, Z = modele_stochastique(S0, R0, Z0, N, beta, kappa, Tmax)
        if Z[-1] == 0:
            nb_ext += 1
    return nb_ext / n


P_ext_Sto = np.zeros(len(S0_q11))
for i in range(len(S0_q11)):
    P_ext_Sto[i] = proba(n_q11, S0_q11[i], R0_q11, Z0_q11, S0_q11[i] + Z0_q11, beta_q11, kappa_q11, Tmax_q11)

plt.figure(figsize=(10, 6))

plt.errorbar(np.log2(S0_q11), P_ext_Sto, color="blue", linewidth=2, label=r"$P_{\mathrm{ext,exp}}$", yerr=np.sqrt(P_ext_Sto*(1-P_ext_Sto)/n_q11), elinewidth=0.8, capsize=2)
plt.axhline(kappa_q11/beta_q11, color ="red", linewidth=2, label=r"$P_{\mathrm{ext}}$")
plt.axhline(0.9 * kappa_q11/beta_q11, color="red", linestyle=":", label=r"$P_{\mathrm{ext}} \pm 10\,\%$")
plt.axhline(1.1 * kappa_q11/beta_q11, color="red", linestyle=":")
plt.xlabel(r"$\log_2(S_0)$")
plt.ylabel(r"$P_{\mathrm{ext}}$")
plt.legend()
plt.grid()
plt.savefig("img_1D/question11.png")
plt.close()

