#TDM Processus stoechastiques
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit

# ----------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------
beta = 1 # Le paramètre de morsure, qui donne le taux auquel un zombie mord un humain en cas de contact
kappa = 0.6 # le paramètre de destruction, le taux auquel un humain élimine un zombie

# Conditions initiales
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

plt.plot(T_Q2, S, label="S(t)")
plt.plot(T_Q2, R, label="R(t)")
plt.plot(T_Q2, Z, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question2.png")
plt.close()

# ----------------------------------------------------------------------------
# Question 4
# ----------------------------------------------------------------------------

chi = Z / S

def exponentielle(t, A, lamb):
    return A * np.exp(lamb * t)

# Interpolation
parametres, covariance = curve_fit(
    exponentielle,
    T_Q2,
    chi,
    p0=[chi[0], 0.1]
)

A, lamb = parametres

chi_interpole = exponentielle(T_Q2, A, lamb)

plt.plot(T_Q2, chi, label=rf"$\chi(t)$")
plt.plot(T_Q2, chi_interpole, "--", label=rf"$\chi_{{interpolé}}(t) = {A:.4f} \times e^{{{lamb:.4f}t}}$")
plt.xlabel("Temps")
plt.ylabel("Rapport Population")
plt.legend()
plt.grid()
plt.savefig("question4.png")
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

plt.plot(T_Q5, S_1_1, label="S(t)")
plt.plot(T_Q5, R_1_1, label="R(t)")
plt.plot(T_Q5, Z_1_1, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question5_kappa1,1.png")
plt.close()

T_Q5 = np.linspace(0, 1000, 100)
Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q5, args=(kappa_list[1], beta))
S_1_0 = Solve[:, 0]
R_1_0 = Solve[:, 1]
Z_1_0 = Solve[:, 2]

plt.plot(T_Q5, S_1_0, label="S(t)")
plt.plot(T_Q5, R_1_0, label="R(t)")
plt.plot(T_Q5, Z_1_0, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question5_kappa1.png")
plt.close()

T_Q5 = np.linspace(0, 100, 100)

Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Q5, args=(kappa_list[0], beta))
S_0_9 = Solve[:, 0]
R_0_9 = Solve[:, 1]
Z_0_9 = Solve[:, 2]

plt.plot(T_Q5, S_0_9, label="S(t)")
plt.plot(T_Q5, R_0_9, label="R(t)")
plt.plot(T_Q5, Z_0_9, label="Z(t)")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question5_kappa0,9.png")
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

kappa = 0.8
Tmax_q9 = 100


T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0, R0, Z0, N, beta, kappa, Tmax_q9)
T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0, R0, Z0], T_Det_q9, args=(kappa, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]

plt.plot(T_Sto_q9, S_Sto_q9, label=rf"$S_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, R_Sto_q9, label=rf"$R_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, Z_Sto_q9, label=rf"$Z_{{stoechastique}}(t)$")
plt.plot(T_Det_q9, S_Det_q9, label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question9_S0_990_Z0_10.png")
plt.close()


S0_q9 = 950
Z0_q9 = 50
T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0_q9, R0, Z0_q9, N, beta, kappa, Tmax_q9)
T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0_q9, R0, Z0_q9], T_Det_q9, args=(kappa, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]

plt.plot(T_Sto_q9, S_Sto_q9, label=rf"$S_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, R_Sto_q9, label=rf"$R_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, Z_Sto_q9, label=rf"$Z_{{stoechastique}}(t)$")
plt.plot(T_Det_q9, S_Det_q9, label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question9_S0_950_Z0_50.png")
plt.close()


S0_q9 = 900
Z0_q9 = 100
T_Sto_q9, S_Sto_q9, R_Sto_q9, Z_Sto_q9 = modele_stochastique(S0_q9, R0, Z0_q9, N, beta, kappa, Tmax_q9)
T_Det_q9 = np.linspace(0, T_Sto_q9[-1], 100)
Solve = odeint(modele_deterministe, [S0_q9, R0, Z0_q9], T_Det_q9, args=(kappa, beta))
S_Det_q9 = Solve[:, 0]
R_Det_q9 = Solve[:, 1]
Z_Det_q9 = Solve[:, 2]


plt.plot(T_Sto_q9, S_Sto_q9, label=rf"$S_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, R_Sto_q9, label=rf"$R_{{stoechastique}}(t)$")
plt.plot(T_Sto_q9, Z_Sto_q9, label=rf"$Z_{{stoechastique}}(t)$")
plt.plot(T_Det_q9, S_Det_q9, label=rf"$S_{{deterministe}}(t)$")
plt.plot(T_Det_q9, R_Det_q9, label=rf"$R_{{deterministe}}(t)$")
plt.plot(T_Det_q9, Z_Det_q9, label=rf"$Z_{{deterministe}}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig("question9_S0_900_Z0_100.png")
plt.close()


# ----------------------------------------------------------------------------
# Question 10
# ----------------------------------------------------------------------------

Tmax_q10 = 100
n = 1

Z0_liste_q10 = np.array([1, 10, 100])
S0_liste_q10 = N - Z0_liste_q10
Z_5_liste_q10 = np.array([5, 15, 105])

for j in range(len(Z0_liste_q10)):

    S0_q10 = S0_liste_q10[j]
    Z0_q10 = Z0_liste_q10[j]
    Z_5_q10 = Z_5_liste_q10[j]

    plt.figure(figsize=(10, 6))

    T_Sto_max = 0

    for i in range(n):

        T_Sto_q10, S_Sto_q10, R_Sto_q10, Z_Sto_q10 = modele_stochastique(S0_q10, R0, Z0_q10, N, beta, kappa, Tmax_q10)
        
        T_Sto_max = max(T_Sto_max, T_Sto_q10[-1])

        plt.plot(T_Sto_q10, S_Sto_q10, color="blue", alpha=0.25)
        plt.plot(T_Sto_q10, R_Sto_q10, color="green", alpha=0.25)
        plt.plot(T_Sto_q10, Z_Sto_q10, color="red", alpha=0.25)


    T_Det_q10 = np.linspace(0, T_Sto_max, 500)
    Solve = odeint( modele_deterministe, [S0_q10, R0, Z0_q10], T_Det_q10, args=(kappa, beta))

    S_Det_q10 = Solve[:, 0]
    R_Det_q10 = Solve[:, 1]
    Z_Det_q10 = Solve[:, 2]

    plt.plot(T_Det_q10, S_Det_q10, color="blue", linewidth=2, label=r"$S_{deterministe}(t)$")
    plt.plot(T_Det_q10, R_Det_q10, color="green", linewidth=2, label=r"$R_{deterministe}(t)$")
    plt.plot(T_Det_q10, Z_Det_q10, color="red", linewidth=2, label=r"$Z_{deterministe}(t)$")

    plt.xlabel("Temps")
    plt.ylabel("Population")
    plt.legend()
    plt.grid()

    plt.savefig(f"question10_S0_{S0_q10}_Z0_{Z0_q10}.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    
    T_5_max = 0
    T_Sto_max = 0

    for i in range(n):

        T_Sto_q10, S_Sto_q10, R_Sto_q10, Z_Sto_q10 = modele_stochastique(S0_q10, R0, Z0_q10, N, beta, kappa, Tmax_q10)
        
        i_5_q10 = len(Z_Sto_q10)
        for k in range(len(Z_Sto_q10)):
            if Z_Sto_q10[k] >= Z_5_q10:
                i_5_q10 = k
                break
        T_Sto_max = max(T_Sto_max, T_Sto_q10[-1])
        if (i_5_q10>0) :
            T_5_max = max(T_5_max, T_Sto_q10[i_5_q10-1])
        
        plt.plot(T_Sto_q10, S_Sto_q10-S0_q10,color="blue", linewidth=2, label=r"$S_{stochastique}(t)-S_0$")
        plt.plot(T_Sto_q10, R_Sto_q10-R0, color="green", linewidth=2, label=r"$R_{stochastique}(t)-R_0$")
        plt.plot(T_Sto_q10, Z_Sto_q10-Z0_q10, color="red", linewidth=2, label=r"$Z_{stochastique}(t)-Z_0$")
    
    plt.autoscale(axis="y")
    plt.xlim(0, T_5_max)
    plt.xlabel("Temps")
    plt.ylabel("Population")
    plt.legend()
    plt.grid()

    plt.savefig(f"question10_Z_inf_{Z_5_q10}_S0_{S0_q10}_Z0_{Z0_q10}.png")
    plt.close()

# ----------------------------------------------------------------------------
# Question 11
# ----------------------------------------------------------------------------

n_q11 = 1000

