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
plt.rc('font', size=14)

# Param path
path = "figures/results/"
param_path = path + "param/nd2/"

# 1D
# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Galerkin
gal_gaussian_weighted = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", marginal_states_vec)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# H-matrix, cache
gal_gaussian_weighted[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_weighted[0].cache_eval(x_ranges)

# Time/init config
t_vec, time_down_sample, t_stat_eval = cf.config_time(param_path + "time/time.yml")

# Galerkin time evolution
uv_pdfs_init = cf.config_initial_pdf(param_path + "time/initial.yml", x_ranges)
pdfs, t_vec_ds = et.time_pdfs_data(t_vec, time_down_sample, uv_pdfs_init, [gal_gaussian_weighted])

# Numerical simulation
N_samples = cf.config_numsim(param_path + "numsim/numsim.yml")
initial_samples = cf.config_initial_samples(param_path + "time/initial.yml", N_samples)
pdf_time_data, pdf_stat_data, t_vec_ds = nt.num_simulate(initial_samples, f_coeff, G_coeff, t_vec, x_ranges, time_down_sample, marginal_states_vec, t_stat_eval)
pdf = {
        "time_data": pdf_time_data,
        "stat_data": pdf_stat_data,
        "out_attr": cf.OutAttr("MC", pt.color_MC, linestyle="-", marker=None, zorder=1)
    }
pdfs.append(pdf)

t_eval = [0, 1.5, 3]
x1_grid, x2_grid = np.meshgrid(x_ranges[0], x_ranges[1], indexing="ij") 
fig = plt.figure(figsize=(7, len(t_eval) * 2.5))
extra_artists = []
for it, t in enumerate(t_eval):
    ah_pdf = fig.add_subplot(len(t_eval), 2, 2 * it + 1, projection="3d")
    id = (np.abs(t_vec_ds - t)).argmin()
    ah_pdf.plot_surface(
                    x1_grid, x2_grid, pdfs[0]["time_data"][(0, 1)][:, :, id],
                    edgecolors="black", color="white", shade=False, linewidth=0.3)
    th = ah_pdf.set_title("$t={}$".format(t), x=0.2, y=0.7, fontsize=12)
    th.set_bbox(dict(facecolor='white', alpha=1))
    
    extra_artists = extra_artists + pt.arrange_3d_plot(
        ah_pdf,
        "$x_{{" + str(1) + "}}$",
        "$x_{{" + str(2) + "}}$",
        "$p_\\text{{stat}}^\\text{{" + pdfs[0]["out_attr"].name + "}}(x_{{" + str(1) + "}},x_{{" + str(2) + "}})$")
    
    ah_pdf = fig.add_subplot(len(t_eval), 2, 2 * it + 2, projection="3d")
    ah_pdf.plot_surface(
                    x1_grid, x2_grid, pdfs[1]["time_data"][(0, 1)][:, :, id],
                    edgecolors="black", color="white", shade=False, linewidth=0.3)
    th = ah_pdf.set_title("$t={}$".format(t), x=0.2, y=0.7, fontsize=12)
    th.set_bbox(dict(facecolor='white', alpha=1))
    extra_artists = extra_artists + pt.arrange_3d_plot(
        ah_pdf,
        "$x_{{" + str(1) + "}}$",
        "$x_{{" + str(2) + "}}$",
        "$p_\\text{{stat}}^\\text{{" + pdfs[1]["out_attr"].name + "}}(x_{{" + str(1) + "}},x_{{" + str(2) + "}})$")

plt.subplots_adjust(wspace=-0.2, hspace=0.02)

plt.savefig(path + "pdf_evol_2d.pdf", format="pdf", bbox_inches="tight", pad_inches=0., bbox_extra_artists=tuple(extra_artists))
