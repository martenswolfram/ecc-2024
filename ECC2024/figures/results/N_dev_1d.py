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

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

fig = plt.figure(figsize=(5, 4))
x = x_ranges[0]
ah_pdfs = fig.add_subplot(2, 1, 1)
ah_pdfs.set_ylabel("$p_\\text{stat}(x)$")
ah_pdfs.set_xlim([-4, 4])
plt.setp(ah_pdfs.get_xticklabels(), visible=False)

N_vec = [10, 20, 30]
for N in N_vec:
    print("|||||||||||||||||||||||||||||||||||||||||||||||")
    print("Expansion order N = {}.".format(N))
    # Galerkin
    gal_gaussian_p = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", marginal_states_vec, override={"N_vec": [N]})

    # H-matrix, cache
    gal_gaussian_p[0].compute_H_matrix(f_coeff, B_coeff)
    gal_gaussian_p[0].cache_eval(x_ranges)

    pdfs = et.stat_pdfs_data(x_ranges, [gal_gaussian_p], f_coeff, B_coeff, exact_stat_data)
    pdf = pdfs[0]

    ah_pdfs.plot(x, pdf["stat_data"][(0,)],
        label="N={}".format(N),
        zorder=2,
        color=pdf["out_attr"].color,
        linestyle=pdf["out_attr"].linestyle)
    
ah_pdfs.legend(loc=(0.01, 0.3), fontsize="14")
plt.tight_layout()
plt.savefig(path + "N_dev_1d.pdf", format="pdf", bbox_inches="tight", pad_inches=0)
