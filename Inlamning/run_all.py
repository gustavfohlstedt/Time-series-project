import numpy as np
from scipy import signal

# Del A: (1 + a1 z^-1)(1 - rho z^-1)(log y - mu) = (1 + c1 z^-1) e, skattad på 1988-01-01 – 1991-12-31
# rho är fast (vald i delA2 steg 9), a1 och c1 skattade med PEM
RHO = 0.999
MU = 2.905003039872617                          # medel av log-flödet 1988-1991
A_A = np.array([1.0, 0.8263426916093255])
C_A = np.array([1.0, 0.8828046660833397])
A_A_FULL = np.convolve(A_A, [1, -RHO])          # lägg tillbaka (1 - rho z^-1)


def k_step_G(C, A, k):
    """G i C = A F + z^-k G (samma som polydiv), utan de k inledande nollorna."""
    n = max(len(C), len(A))
    C = np.r_[C, np.zeros(n - len(C))]; A = np.r_[A, np.zeros(n - len(A))]
    _, G = signal.deconvolve(np.r_[C, np.zeros(k - 1)], A)
    return G[k:]


def solutionA(p):
    z = np.log(p['waterflow']) - MU
    G = k_step_G(C_A, A_A_FULL, p['k'])
    zhat = signal.lfilter(G, C_A, z)[-1] + MU    # prediktion av log y(t) gjord vid t-k
    return np.exp(zhat)

state = {'days': 0}  # variabler som sparas mellan dagar (anrop)

def solutionB(p):
    return [p['waterflow'][-1], p['temp'][-1], p['nbd'][-1]]
def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # bara dagar som är nya sedan förra anropet
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]
    state['days'] = len(p['waterflow'])
    return state['x']


if __name__ == '__main__':  # kör benchmarken lokalt: python run_all.py
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, '..', 'Inlamningsexempel_Python'))
    import tsa26_benchmark
    tsa26_benchmark.HERE = os.path.join(here, '..')  # projectData26.mat ligger i Projekt/
    tsa26_benchmark.run(os.path.abspath(__file__))
