def solutionA(p):
    return p['waterflow'][-1]


def solutionB(p):
    return [p['waterflow'][-1], p['temp'][-1], p['nbd'][-1]]


state = {'days': 0}  # variabler som sparas mellan dagar (anrop)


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
