import config.nd.config as cf
import matplotlib.pyplot as plt 
import orthogonal_polynomials.orthogonal_polynomials as op
import mv_tools.mv_tools as mvt

plt.rcParams['text.usetex'] = True
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
plt.rc('font', size=20)

# Param path
path = "figures/sparsity/"

# 1D
# Galerkin
param_path = path + "param/nd1/"
gal_gaussian_p_1d: op.MultiOrthPols
gal_gaussian_w_1d: op.MultiOrthPols
gal_gaussian_p_1d, _ = cf.config_galerkin(param_path + "galerkin/gaussian_p.yml", [])
gal_gaussian_w_1d, _ = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", [])

# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, marginal_states_vec = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

gal_gaussian_p_1d.compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_w_1d.compute_H_matrix(f_coeff, B_coeff)

# Plot M_3pols
f = plt.figure(figsize=(7.5, 2.5))
ah = f.add_subplot(1, 3, 1)
ah.spy(gal_gaussian_p_1d.uvpb_list[0].M[0, :-2, :])
ah.set_title(r"$\boldsymbol{M}_0$", y=-0.3)
ah = f.add_subplot(1, 3, 2)
ah.spy(gal_gaussian_p_1d.uvpb_list[0].M[1, :-2, :])
ah.set_title(r"$\boldsymbol{M}_1$", y=-0.3)
ah = f.add_subplot(1, 3, 3)
ah.spy(gal_gaussian_p_1d.uvpb_list[0].M[2, :-2, :])
ah.set_title(r"$\boldsymbol{M}_2$", y=-0.3)
plt.tight_layout(pad=0.3)
plt.savefig(path + "M_3pols.pdf", format="pdf", bbox_inches="tight")


# Plot Ed-matrix and H-Matrix uniform
f = plt.figure(figsize=(7.5, 2.5))
ah = f.add_subplot(1, 3, 1)
ah.spy(gal_gaussian_p_1d.uvpb_list[0].Ed[:-1, :-2])
ah.set_title(r"$\boldsymbol{E}'$", y=-0.3)
ah = f.add_subplot(1, 3, 2)
ah.spy(gal_gaussian_p_1d.uvpb_list[0].Ed[:-1, :-2] @ gal_gaussian_p_1d.uvpb_list[0].Ed[:-1, :-2])
ah.set_title(r"$\boldsymbol{E}''$", y=-0.3)
ah = f.add_subplot(1, 3, 3)
ah.spy(gal_gaussian_p_1d.H.toarray())
ah.set_title(r"$\boldsymbol{H}$", y=-0.3)
plt.tight_layout(pad=0.3)
plt.savefig(path + "Ed_and_H_gaussian_p.pdf", format="pdf", bbox_inches="tight")

# Plot Ed-matrix and H-Matrix gaussian
f = plt.figure(figsize=(7.5, 2.5))
ah = f.add_subplot(1, 3, 1)
ah.spy(gal_gaussian_w_1d.uvpb_list[0].Ed[:-1, :-1])
ah.set_title(r"$\boldsymbol{E}'$", y=-0.3)
ah = f.add_subplot(1, 3, 2)
ah.spy(gal_gaussian_w_1d.uvpb_list[0].Ed[:-1, :-1] @ gal_gaussian_w_1d.uvpb_list[0].Ed)
ah.set_title(r"$\boldsymbol{E}''$", y=-0.3)
ah = f.add_subplot(1, 3, 3)
ah.spy(gal_gaussian_w_1d.H.toarray())
ah.set_title(r"$\boldsymbol{H}$", y=-0.3)
plt.tight_layout(pad=0.3)
plt.savefig(path + "Ed_and_H_gaussian_w.pdf", format="pdf", bbox_inches="tight")

# 2D
param_path = path + "param/nd2/"
# Galerkin
gal_gaussian_w_2d: op.MultiOrthPols
gal_gaussian_w_2d_HIT: op.MultiOrthPols
gal_gaussian_w_2d, _ = cf.config_galerkin(param_path + "galerkin/gaussian_w.yml", [])
gal_gaussian_w_2d_HIT, _ = cf.config_galerkin(param_path + "galerkin/gaussian_w_HIT.yml", [])

# System
system = cf.config_sys(param_path + "system/nonlinear.yml")
f_coeff, G_coeff, exact_type, _ = system
B_coeff = mvt.G_coeff_to_B_coeff(G_coeff)

gal_gaussian_w_2d.compute_H_matrix(f_coeff, B_coeff)
gal_gaussian_w_2d_HIT.compute_H_matrix(f_coeff, B_coeff)

# Plot H-Matrix full and truncated
f, (ah1, ah2) = plt.subplots(1, 2, figsize=(5, 2.5))
# f = plt.figure(figsize=(8, 4))
ah1.spy(gal_gaussian_w_2d.H.toarray())
ah1.set_title(r"$\boldsymbol{H}$", y=-0.3)
ah1.xaxis.set_ticks(range(0, 90, 20))
ah1.yaxis.set_ticks(range(0, 90, 20))
ah2.spy(gal_gaussian_w_2d_HIT.H.toarray())
ah2.set_title(r"$\boldsymbol{H}_\text{HIT}$", y=-0.3)
ah2.xaxis.set_ticks(range(0, 40, 10))
ah2.yaxis.set_ticks(range(0, 40, 10))
plt.tight_layout(pad=0.3)
plt.savefig(path + "H_2d_full_and_trunc.pdf", format="pdf", bbox_inches="tight", pad_inches=0)
