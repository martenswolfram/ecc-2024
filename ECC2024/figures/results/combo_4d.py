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
param_path = path + "param/nd4/"

# 1D
# System
system = cf.config_sys(param_path + "system/double_vanderpol.yml")
f_coeff, G_coeff, exact_type, _ = system
marginal_states_vec_1d = [(0,), (1,)]
marginal_states_vec_2d = [(0, 1), (0, 2), (1, 3)]
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Galerkin
gal_gaussian_w_HIT = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", marginal_states_vec_1d + marginal_states_vec_2d)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata_high_res.yml")

# H-matrix, cache
gal_gaussian_w_HIT[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_w_HIT[0].cache_eval(x_ranges)

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

# Time/init config
t_vec, time_down_sample, t_stat_eval = cf.config_time(param_path + "time/time.yml")

# Galerkin time evolution
uv_pdfs_init = cf.config_initial_pdf(param_path + "time/initial.yml", x_ranges)
time_pdfs, t_vec_ds = et.time_pdfs_data(t_vec, time_down_sample, uv_pdfs_init, [gal_gaussian_w_HIT])

# Stationary solution via Galerkin
pdfs_gal = et.stat_pdfs_data(x_ranges, [gal_gaussian_w_HIT], f_coeff, B_coeff, None)
pdf_gal = pdfs_gal[0]

# Numerical simulation
N_samples = cf.config_numsim(param_path + "numsim/numsim.yml")
initial_samples = cf.config_initial_samples(param_path + "time/initial.yml", N_samples)
pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(
    initial_samples, f_coeff, G_coeff, t_vec, x_ranges,
    time_down_sample, marginal_states_vec_1d + marginal_states_vec_2d, t_stat_eval)

pdf_num = {
        "time_data": pdf_time_data,
        "stat_data": pdf_stat_data,
        "out_attr": cf.OutAttr("MC", pt.color_MC, linestyle="-", marker=None, zorder=0.5)
    }
time_pdfs.append(pdf_num)

t_eval = [0, 3, 6, 9, 12]

fig = plt.figure(figsize=(8, 2.5))

extra_artists = []
for i, marginal_states in enumerate(marginal_states_vec_1d, 1):
    d = marginal_states[0]
    x = x_ranges[d]
    ah = fig.add_subplot(1, 2, i, projection="3d")
    extra_artists = extra_artists + pt.plot_time_evol_1d(ah, x, time_pdfs, t_vec_ds, t_eval, d)

plt.subplots_adjust(wspace=-0.25)

plt.savefig(path + "pdf_evol_4d.pdf", format="pdf", bbox_inches="tight", pad_inches=0, bbox_extra_artists=extra_artists)

# Plot 2D marginal stationary pdfs
extra_artists = []

num_rows = len(marginal_states_vec_2d)
fig = plt.figure(figsize=(7, 2.5 * num_rows))


for i, marg_states_2d in enumerate(marginal_states_vec_2d):
    x1_grid, x2_grid = np.meshgrid(x_ranges[marg_states_2d[0]], x_ranges[marg_states_2d[1]], indexing="ij")
    
    ah_pdf_gal = fig.add_subplot(num_rows, 2, i * 2 + 1, projection="3d")
    ah_pdf_gal.plot_surface(
        x1_grid, x2_grid, pdf_gal["stat_data"][marg_states_2d],
        edgecolors="black", color="white", shade=False, linewidth=0.3, label=pdf_gal["out_attr"].name)
    extra_artists = extra_artists + pt.arrange_3d_plot(
        ah_pdf_gal,
        "$x_{{" + str(marg_states_2d[0] + 1) + "}}$",
        "$x_{{" + str(marg_states_2d[1] + 1) + "}}$",
        "$p_\\text{stat}^\\text{{" + pdf_gal["out_attr"].name + "}}(x_{{" + str(marg_states_2d[0] + 1) + "}},x_{{" + str(marg_states_2d[1] + 1) + "}})$")

    ah_pdf_num = fig.add_subplot(num_rows, 2, i * 2 + 2, projection="3d")
    ah_pdf_num.plot_surface(
        x1_grid, x2_grid, pdf_num["stat_data"][marg_states_2d],
        edgecolors="black", color="white", shade=False, linewidth=0.3, label=pdf_num["out_attr"].name)
    extra_artists = extra_artists + pt.arrange_3d_plot(
        ah_pdf_num,
        "$x_{{" + str(marg_states_2d[0] + 1) + "}}$",
        "$x_{{" + str(marg_states_2d[1] + 1) + "}}$",
        "$p_\\text{stat}^\\text{{MC}}(x_{{" + str(marg_states_2d[0] + 1) + "}},x_{{" + str(marg_states_2d[1] + 1) + "}})$")

plt.subplots_adjust(wspace=-0.25, hspace=0.1)

plt.savefig(path + "pdf_4d.pdf", format="pdf", bbox_inches="tight", pad_inches=0., bbox_extra_artists=tuple(extra_artists))
