import numpy as np
import config.nd.config as cf
import matplotlib.pyplot as plt 
import orthogonal_polynomials.orthogonal_polynomials as op
import mv_tools.mv_tools as mvt
import eval_tools.eval_tools as et
import plot_tools.plot_tools as pt
import num_tools.num_tools as nt

plt.rcParams['text.usetex'] = True
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
plt.rc('font', size=18)

# Param path
path = "figures/results/"
param_path = path + "param/nd1/"

# 1D
# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Galerkin
gal_gaussian_weighted = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", marginal_states_vec)
gal_gaussian_pol = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", marginal_states_vec)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# H-matrix, cache
gal_gaussian_pol[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_pol[0].cache_eval(x_ranges)
gal_gaussian_weighted[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_weighted[0].cache_eval(x_ranges)

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

# Time/init config
t_vec, time_down_sample, t_stat_eval = cf.config_time(param_path + "time/time.yml")

# Galerkin time evolution
uv_pdfs_init = cf.config_initial_pdf(param_path + "time/initial.yml", x_ranges)
pdfs, t_vec_ds = et.time_pdfs_data(t_vec, time_down_sample, uv_pdfs_init, [gal_gaussian_pol, gal_gaussian_weighted])

# Numerical simulation
N_samples = cf.config_numsim(param_path + "numsim/numsim.yml")
initial_samples = cf.config_initial_samples(param_path + "time/initial.yml", N_samples)
pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(initial_samples, f_coeff, G_coeff, t_vec, x_ranges, time_down_sample, marginal_states_vec, t_stat_eval)

pdf = {
        "time_data": pdf_time_data,
        "stat_data": pdf_stat_data,
        "out_attr": cf.OutAttr("MC", color=pt.color_MC, linestyle="-", marker=None, zorder=0.5)
    }
pdfs.append(pdf)

t_eval = [0., 0.5, 1., 1.5, 2.]
x = x_ranges[0]

fig = plt.figure(figsize=(4, 3))
ah = fig.add_subplot(1, 1, 1, projection="3d", computed_zorder=False)
extra_artists = pt.plot_time_evol_1d(ah, x, pdfs, t_vec_ds, t_eval, 0, univar=True)
ah.set_zlim([0, 0.5])
# plt.tight_layout()
plt.savefig(path + "pdf_evol_1d.pdf", format="pdf", bbox_inches="tight", pad_inches=0, bbox_extra_artists=extra_artists)
