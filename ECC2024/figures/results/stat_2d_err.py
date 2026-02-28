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
param_path = path + "param/nd2/"

# 1D
# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

# Evaluation
x_ranges = cf.config_xdata(param_path + "xdata/xdata.yml")

# Exact stationary solution
exact_stat_data = et.exact_stationary(x_ranges, f_coeff, B_coeff, exact_type)

# Error for different N
err_sqrd_int = {}
N_vec = range(20, 80, 12)
for N in N_vec:
    print("|||||||||||||||||||||||||||||||||||||||||||||||")
    print("Expansion order N = {}.".format(N))
    # Galerkin
    gal_gaussian_p = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", marginal_states_vec, override={"N_vec": [N, N]})
    gal_gaussian_w = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", marginal_states_vec, override={"N_vec": [N, N]})
    gal_gaussian_w_HIT = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", marginal_states_vec, override={"N_vec": [N, N]})
    
    # H-matrix, cache
    gal_gaussian_p[0].compute_H_matrix(f_coeff, B_coeff)
    gal_gaussian_p[0].cache_eval(x_ranges)
    
    gal_gaussian_w[0].compute_H_matrix(f_coeff, B_coeff)
    gal_gaussian_w[0].cache_eval(x_ranges)
    
    gal_gaussian_w_HIT[0].compute_H_matrix(f_coeff, B_coeff)
    gal_gaussian_w_HIT[0].cache_eval(x_ranges)

    pdfs = et.stat_pdfs_data(x_ranges, [gal_gaussian_p, gal_gaussian_w, gal_gaussian_w_HIT], f_coeff, B_coeff, exact_stat_data)
    for pdf in pdfs:
        e_sqrd_int = nt.squared_num_integral(x_ranges, pdf["error"][(0, 1)])
        err_sqrd_int[pdf["out_attr"].name] = err_sqrd_int.get(pdf["out_attr"].name, []) + [e_sqrd_int]

fig = plt.figure(figsize=(2.5, 4))
ah = fig.add_subplot(1, 1, 1)
ah.set_xlabel("$N_1, N_2$")
ah.set_ylabel(r"$ISE$", rotation=90)

for (name, err), pdf in zip(err_sqrd_int.items(), pdfs):
    
    if name == "g-p":
        ah.semilogy(N_vec, err, label="$\\text{{" + name + "}}$", color=pdf["out_attr"].color, linestyle=pdf["out_attr"].linestyle, marker=pdf["out_attr"].marker)
    else:
        ah.semilogy(N_vec, err, label="$\\text{{" + name + "}}$", color=pdf["out_attr"].color, linestyle=pdf["out_attr"].linestyle, marker=pdf["out_attr"].marker)

# ah.set_ylim([10e-9, 10e2])
ah.legend(fontsize="14")
# plt.tight_layout()
plt.savefig(path + "error_sqrd_2d.pdf", format="pdf", bbox_inches="tight", pad_inches=0)
