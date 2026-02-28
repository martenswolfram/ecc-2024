import config.nd.config as cf
import matplotlib.pyplot as plt 
import orthogonal_polynomials.orthogonal_polynomials as op
import mv_tools.mv_tools as mvt
import eval_tools.eval_tools as et
import plot_tools.plot_tools as pt
import num_tools.num_tools as nt

plt.rcParams['text.usetex'] = True
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
plt.rc('font', size=20)

# Param path
path = "figures/results/"
param_path = path + "param/nd1/"

# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Galerkin
gal_gaussian_w = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", marginal_states_vec)
gal_gaussian_p = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", marginal_states_vec)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# H-matrix, cache
gal_gaussian_p[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_p[0].cache_eval(x_ranges)
gal_gaussian_w[0].compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_w[0].cache_eval(x_ranges)

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

pdfs = et.stat_pdfs_data(x_ranges, [gal_gaussian_p, gal_gaussian_w], f_coeff, B_coeff, exact_stat_data)

fig = plt.figure(figsize=(5, 4.))
x = x_ranges[0]
ah_pdfs = fig.add_subplot(2, 1, 1)
ah_errors = fig.add_subplot(2, 1, 2, sharex=ah_pdfs)

ah_pdfs.set_ylabel("$p_\\text{stat}(x)$")
ah_pdfs.set_xlim([-5, 5])
plt.setp(ah_pdfs.get_xticklabels(), visible=False)

ah_pdfs.plot(x, exact_stat_data[(0,)],
    color=pt.color_exact,
    label="$p_\\text{{stat}}^\\text{{exact}}(x)$",
    zorder=1,
    linestyle="-")
ah_errors.plot([], [],
    color=pt.color_exact,
    label="$p_\\text{{stat}}^\\text{{exact}}(x)$",
    zorder=1,
    linestyle="-")

ah_pdfs.plot(x, pdfs[0]["p0_data"][(0,)], color="gray", linestyle="dashdot", label="$p_0(x)$")
ah_errors.plot([], [], color="gray", linestyle="dashdot", label="$p_0(x)$")

for pdf in pdfs:
    ah_pdfs.plot(x, pdf["stat_data"][(0,)],
        label=pdf["out_attr"].name,
        zorder=2,
        color=pdf["out_attr"].color,
        linestyle=pdf["out_attr"].linestyle)
    

ah_errors.set_xlabel("$x$")
ah_errors.set_ylabel("$err(x)$")
for pdf in pdfs:
    ah_errors.plot(x, pdf["error"][(0,)], color=pdf["out_attr"].color,
                    label=pdf["out_attr"].name, linestyle=pdf["out_attr"].linestyle)

ah_errors.legend(loc=(0.7, 0.65), fontsize="16")    
plt.subplots_adjust(hspace=0.1)

# plt.tight_layout()
plt.savefig(path + "pdf_and_error_N20.pdf", format="pdf", bbox_inches="tight", pad_inches=0)
