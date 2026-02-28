import numpy as np
import time
import config.nd.config as cf
import matplotlib.pyplot as plt 
import orthogonal_polynomials.orthogonal_polynomials as op
import mv_tools.mv_tools as mvt
import eval_tools.eval_tools as et
import plot_tools.plot_tools as pt
import num_tools.num_tools as nt

plt.rcParams['text.usetex'] = True
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
plt.rc('font', size=14)

# Param path
path = "figures/results/"

nd = 2
if nd == 1:
    param_path = path + "param/nd1/"
    # System
    system = cf.config_sys(param_path + "system/nonlinear.yml")
    error_states = (0,)
    x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")
elif nd == 2:
    param_path = path + "param/nd2/"
    # System
    system = cf.config_sys(param_path + "system/nonlinear.yml")
    error_states = (0, 1)
    x_ranges = cf.config_xdata(param_path + "xdata/xdata_comp_time.yml")

gal = {}
gal["pol"] = True
gal["no_HIT"] = True
gal["HIT"] = True
gal["no_HIT_sp"] = False
gal["HIT_sp"] = False
vary_N_samples = True
vary_T_max = False

f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)


# Numerical simulation
time_down_sample = 200
t_stat_eval = 1

dt_default = 0.001
T_default = 20
N_samples_default = int(1e6)

if vary_N_samples or vary_T_max:
    # Compute default result
    initial_samples = cf.config_initial_samples(param_path + "time/initial_comp_time.yml", int(N_samples_default))
    start = time.process_time()
    t_vec = np.arange(0, T_default, dt_default)
    pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(initial_samples, f_coeff, G_coeff, t_vec,
                                        x_ranges, time_down_sample, marginal_states_vec, t_stat_eval)
    pdfs = [{"time_data": pdf_time_data, "stat_data": pdf_stat_data}]
    end = time.process_time()
    t_cpu_default = end - start
    err = et.compute_errors(pdfs[0]["stat_data"], exact_stat_data)
    ISE_default = nt.squared_num_integral(x_ranges, err[error_states])

    fig = plt.figure(figsize=(4, 4))
    if error_states == (0):
        ahtest = fig.add_subplot(1, 1, 1)
        ahtest.plot(x_ranges[0], err[error_states])
    elif error_states == (0, 1):
        ahtest = fig.add_subplot(1, 1, 1, projection="3d")
        x1_grid, x2_grid = np.meshgrid(x_ranges[0], x_ranges[1], indexing="ij") 
        ahtest.plot_surface(
                        x1_grid, x2_grid, err[error_states],
                        edgecolors="black", color="white", shade=False, linewidth=0.3)
# plt.show()

# Prepare plot
fig = plt.figure(figsize=(5, 3))
ah = fig.add_subplot(1, 1, 1)
ah.set_xlabel(r"$ISE$")
ah.set_ylabel(r"CPU time in s")

num_vec = 5

N_vec = np.linspace(12, 60, num_vec)
num_galerkin_trials = 5

for g, eval in gal.items():
    if eval:
        ISE_gal = []
        t_cpu_gal = []
        for N in N_vec:
            # Use only even orders
            N = int(N / 2) * 2
            if g == "pol":
                galerkin = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", marginal_states_vec, override={"N_vec": [N, N]})
            if g == "no_HIT":
                galerkin = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", marginal_states_vec, override={"N_vec": [N, N]})
            elif g == "HIT":
                galerkin = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", marginal_states_vec, override={"N_vec": [N, N]})
            elif g == "no_HIT_sp":
                galerkin = cf.config_galerkin(param_path + "galerkin/gaussian_w_sp.yml", marginal_states_vec, override={"N_vec": [N, N]})
            elif g == "HIT_sp":
                galerkin = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT_sp.yml", marginal_states_vec, override={"N_vec": [N, N]})
            start = time.process_time()
            for _ in np.arange(num_galerkin_trials):
                # H-matrix, cache
                galerkin[0].compute_H_matrix(f_coeff, B_coeff)
                galerkin[0].cache_eval(x_ranges)
                pdfs = et.stat_pdfs_data(x_ranges, [galerkin], f_coeff, B_coeff, exact_stat_data)    
            end = time.process_time()
            t_cpu_gal.append((end - start) / num_galerkin_trials)
            err = et.compute_errors(pdfs[0]["stat_data"], exact_stat_data)
            ISE_gal.append(nt.squared_num_integral(x_ranges, err[error_states]))
            out_attr = galerkin[1]
        ah.loglog(ISE_gal, t_cpu_gal, label=out_attr.name, color=out_attr.color, linestyle=out_attr.linestyle, marker=out_attr.marker)
        if g == "pol":
            ha = "right"
            va = "top"
        elif g == "HIT":
            ha = "right"
            va = "top"
        elif g == "no_HIT":
            ha = "left"
            va = "bottom"
        # ah.text(ISE_gal[0], t_cpu_gal[0], "$N1, N_2={:.0f}$".format(N_vec[0]), ha=ha, va=va)
        # ah.text(ISE_gal[-1], t_cpu_gal[-1], "$N1, N_2={:.0f}$".format(N_vec[-1]), ha=ha, va=va)

# vary number of MC samples
if vary_N_samples:
    dt = dt_default
    T = T_default
    min_N_samples = 1e2
    max_N_samples = N_samples_default
    N_samples_vec = 10**np.linspace(np.log10(min_N_samples), np.log10(max_N_samples), num_vec)

    ISE_N_samples = []
    t_cpu_N_samples = []
    t_vec = np.arange(0, T, dt)
    for N_samples in N_samples_vec[:-1]:
        initial_samples = cf.config_initial_samples(param_path + "time/initial.yml", int(N_samples))
        start = time.process_time()
        pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(initial_samples, f_coeff, G_coeff, t_vec,
                                                x_ranges, time_down_sample, marginal_states_vec, t_stat_eval)
        pdfs = [{"time_data": pdf_time_data, "stat_data": pdf_stat_data}]
        end = time.process_time()
        t_cpu_N_samples.append(end - start)
        err = et.compute_errors(pdfs[0]["stat_data"], exact_stat_data)
        ISE_N_samples.append(nt.squared_num_integral(x_ranges, err[error_states]))

    ISE_N_samples.append(ISE_default)
    t_cpu_N_samples.append(t_cpu_default)
    ah.loglog(ISE_N_samples, t_cpu_N_samples, label="MC", color=pt.color_MC, linestyle="-", marker="d")
    # ah.text(ISE_N_samples[0], t_cpu_N_samples[0], "$N_\\text{{MC}} = {:.0f}$".format(N_samples_vec[0]), ha="left", va="bottom")
    # ah.text(ISE_N_samples[-1], t_cpu_N_samples[-1], "$N_\\text{{MC}} = {:.0f}$".format(N_samples_vec[-1]), ha="left", va="bottom")

# vary T_max
if vary_T_max:
    dt = dt_default
    N_samples = N_samples_default
    min_T = 10
    max_T = T_default
    T_vec = 10**np.linspace(np.log10(min_T), np.log10(max_T), num_vec)

    ISE_T_max = []
    t_cpu_T_max = []
    max_pow = 4
    initial_samples = cf.config_initial_samples(param_path + "time/initial.yml", N_samples)
    for T in T_vec[:-1]:
        start = time.process_time()
        t_vec = np.arange(0, T, dt)
        pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(initial_samples, f_coeff, G_coeff, t_vec,
                                                                x_ranges, time_down_sample, marginal_states_vec, t_stat_eval)
        pdfs = [{"time_data": pdf_time_data, "stat_data": pdf_stat_data}]
        end = time.process_time()
        t_cpu_T_max.append(end - start)

        err = et.compute_errors(pdfs[0]["stat_data"], exact_stat_data)
        ISE_T_max.append(nt.squared_num_integral(x_ranges, err[error_states]))

    ISE_T_max.append(ISE_default)
    t_cpu_T_max.append(t_cpu_default)
    ah.loglog(ISE_T_max, t_cpu_T_max, label="vary $T$", color=[0, 0.3, 0], linestyle="-", marker=".")

ah.legend(fontsize="14")
# plt.show()
plt.savefig(path + "comp_time_2d.pdf", format="pdf", bbox_inches="tight", pad_inches=0)

