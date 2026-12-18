#TDM Processus stoechastiques (part2)
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import seaborn as sns
from scipy.integrate import odeint
import os

os.makedirs("img_2D", exist_ok=True)


S, Z, R = 0, 1, 2

def voisins(i, j, n):
    for di, dj in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
        if 0 <= di < n and 0 <= dj < n:
            yield di, dj

def simulation(n, beta, kappa):
    matrice = np.full((n, n), S, dtype=np.int8)
    S_Z_link = []
    position = {}

    def add_link(link):
        position[link] = len(S_Z_link)
        S_Z_link.append(link)

    def pop_link(link):
        k = position.pop(link)
        dernier = S_Z_link.pop()
        if k < len(S_Z_link):
            S_Z_link[k] = dernier
            position[dernier] = k
    
    # initialisation
    t = 0.0
    nS, nZ, nR = n*n - 1, 1, 0
    epidemie = [(t, nS, nZ, nR)]
    centre = (n//2, n//2)
    matrice[centre] = Z
    for v in voisins(*centre, n):
        add_link((v, centre))

    # simulation
    while S_Z_link:
        u1 = random.random()
        lambda_h = (beta + kappa) * len(S_Z_link)
        t += -np.log(u1) / lambda_h
        s, z = S_Z_link[random.randrange(len(S_Z_link))]

        if random.random() < beta / (beta + kappa):
            matrice[s] = Z
            for v in voisins(*s, n):
                if matrice[v] == Z:
                    pop_link((s, v))
                elif matrice[v] == S:
                    add_link((v, s))
            nS -= 1
            nZ += 1
        else:
            matrice[z] = R
            for v in voisins(*z, n):
                if matrice[v] == S:
                    pop_link((v, z))
            nZ -= 1
            nR += 1

        epidemie.append((t, nS, nZ, nR))

    return matrice, epidemie


def modele_deterministe(y, t, beta, kappa, N):
    nS, nZ, nR = y
    dSdt = -beta * nS * nZ / N
    dZdt = (beta - kappa) * nS * nZ / N
    dRdt = kappa * nS * nZ / N
    return [dSdt, dZdt, dRdt]

# ----------------------------------------------------------------------------
# Question 12
# ----------------------------------------------------------------------------
beta_q12 = 1
n_list_q12 = [10, 100, 500]
kappa_list_q12 = [0.2, 0.4373, 0.8]

for n in n_list_q12:
    for kappa in kappa_list_q12:
        matrice, epidemie = simulation(n, beta_q12, kappa)
        couleurs = ["white", "red", "black"]
        noms = ["S", "Z", "R"]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(matrice, cmap=ListedColormap(couleurs), vmin=-0.5, vmax=2.5, origin="lower", interpolation="nearest")
        ax.set_xticks(np.arange(0, n, n//5))
        ax.set_yticks(np.arange(0, n, n//5))
    
        effectifs = np.bincount(matrice.ravel(), minlength=3)
        presents = [k for k in range(3) if effectifs[k] > 0]
        bornes = np.concatenate(([0], np.cumsum(effectifs[presents])))
        milieux = (bornes[:-1] + bornes[1:]) / 2
        cmap_barre = ListedColormap([couleurs[k] for k in presents])
        norm = BoundaryNorm(bornes, cmap_barre.N)
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_barre), ax=ax, spacing="proportional", ticks=milieux, shrink=0.8)
        cbar.ax.set_yticklabels([f"{noms[k]} : {effectifs[k]}" for k in presents])
        cbar.ax.minorticks_off()
    
        plt.tight_layout()
        plt.savefig(f"img_2D/question12_n_{n}_beta_{beta_q12}_kappa_{kappa}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

# ----------------------------------------------------------------------------
# Question 13
# ----------------------------------------------------------------------------
# si 1/2 humain touché
beta_q13 = 1
kappa_q13 = 0.2
n_maille_q13 = 100
nb_runs_q13 = 30

runs = []
nb_extinctions_q13 = 0 
for run_i in range(nb_runs_q13) :
    matrice, epidemie = simulation(n_maille_q13, beta_q13, kappa_q13)
    epidemie = np.array(epidemie)
    if epidemie[-1, 1] < n_maille_q13 * n_maille_q13 / 2:
        runs.append(epidemie)
    else :
        nb_extinctions_q13 += 1 
    

T_max_q13 = max(ep[-1, 0] for ep in runs)

T_Det_q13 = np.linspace(0, T_max_q13, 5000)
Solve = odeint(modele_deterministe, [n_maille_q13 * n_maille_q13 - 1, 1, 0], T_Det_q13, args=(beta_q13, kappa_q13, n_maille_q13 * n_maille_q13))
S_Det_q13 = Solve[:, 0]
Z_Det_q13 = Solve[:, 1]
R_Det_q13 = Solve[:, 2]

plt.figure(figsize=(10, 6))

for i, ep in enumerate(runs):
    plt.step(ep[:, 0], ep[:, 1], color="blue", alpha=0.30, linewidth=1.5, where="post", label=r"$S_{réseau}(t)$" if i == 0 else None)
    plt.step(ep[:, 0], ep[:, 2], color="red", alpha=0.30, linewidth=1.5, where="post", label=r"$Z_{réseau}(t)$" if i == 0 else None)

plt.plot(T_Det_q13, S_Det_q13, color="blue", linewidth=2, label=r"$S_{deterministe}(t)$")
plt.plot(T_Det_q13, Z_Det_q13, color="red", linewidth=2, label=r"$Z_{deterministe}(t)$")

plt.xlabel("Temps")
plt.ylabel("Population")
plt.legend()
plt.grid()
plt.savefig(f"img_2D/question13_n_maille_{n_maille_q13}_n_runs_{nb_runs_q13}_n_extinction_precoce_{nb_extinctions_q13}_beta_{beta_q13}_kappa_{kappa_q13}.png")
plt.close()

# ----------------------------------------------------------------------------
# Question 14
# ----------------------------------------------------------------------------

beta_q14 = 1
n_maille_q14 = 50
nb_runs_q14 = 1000000
kappa_list_q14 = [0.2, 0.4373, 0.8]
couleurs_q14 = ["blue", "red", "green"]

bornes_q14 = np.unique(np.logspace(0, np.log10(n_maille_q14**2 + 1), 30).astype(int))

plt.figure(figsize=(10, 6))

for kappa, couleur in zip(kappa_list_q14, couleurs_q14):
    tailles = []
    for i_runs in range(nb_runs_q14):
        matrice, epidemie = simulation(n_maille_q14, beta_q14, kappa)
        tailles.append(epidemie[-1][2])

    effectifs, _ = np.histogram(tailles, bins=bornes_q14)
    PDF = effectifs / (nb_runs_q14 * np.diff(bornes_q14))
    plt.loglog(bornes_q14[:-1][PDF > 0], PDF[PDF > 0], linewidth=2, color=couleur, label=rf"$\kappa/\beta = {kappa}$")

plt.xlabel("Nombre final de zombies")
plt.ylabel("Probabilité PDF")
plt.legend()
plt.grid()
plt.savefig(f"img_2D/question14_n_maille_{n_maille_q14}_n_runs_{nb_runs_q14}.png", dpi=300, bbox_inches="tight")
plt.close()