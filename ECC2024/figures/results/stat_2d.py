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

# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Galerkin
gal_gaussian_w_HIT = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", marginal_states_vec)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# H-matrix, cache
gal_gaussian_w_HIT[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_w_HIT[0].cache_eval(x_ranges)

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

pdfs = et.stat_pdfs_data(x_ranges, [gal_gaussian_w_HIT], f_coeff, B_coeff, exact_stat_data)
pdf = pdfs[0]

x1_grid, x2_grid = np.meshgrid(x_ranges[0], x_ranges[1], indexing="ij") 
fig = plt.figure(figsize=(2.5, 5))

ah_pdf = fig.add_subplot(2, 1, 1, projection="3d")
ah_pdf.plot_surface(
    x1_grid, x2_grid, pdf["stat_data"][(0, 1)],
    edgecolors="black", color="white", shade=False, linewidth=0.3, label=pdf["out_attr"].name)
extra_artists = pt.arrange_3d_plot(ah_pdf, "$x_1$", "$x_2$", r"$p^{\text{" + pdf["out_attr"].name + r"}}_\text{stat}(x_1, x_2)$")

ah_pdf = fig.add_subplot(2, 1, 2, projection="3d")
ah_pdf.plot_surface(
    x1_grid, x2_grid, exact_stat_data[(0, 1)],
    edgecolors="black", color="white", shade=False, linewidth=0.3, label="exact")
extra_artists = extra_artists + pt.arrange_3d_plot(ah_pdf, "$x_1$", "$x_2$", r"$p^\text{exact}_\text{stat}(x_1, x_2)$")

plt.subplots_adjust(wspace=0.3, hspace=-0.0)

plt.savefig(path + "pdf_2d.pdf", format="pdf", bbox_inches="tight", pad_inches=0, bbox_extra_artists=tuple(extra_artists))
