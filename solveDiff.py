import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.integrate import odeint
from scipy.integrate import solve_ivp

def dvdt(t,v):
    return 3*v**2 - 5
v0 = 0

t = np.linspace(0,1,100)
solution = odeint(dvdt,y0 = v0,t = t, tfirst = True)

# for multiple dimensions use: solution = solve_ivp(dvdt, t_span=(0,max(t)), y0=[v0], t_eval=t) and to get a solution only, use solution.y

plt.plot(t,solution)
plt.ylabel('v(t)', fontsize = 22)
plt.xlabel('t', fontsize = 22)
plt.show()


solution = solve_ivp(dvdt, t_span=(0,max(x)), y0=[y0], t_eval=t)