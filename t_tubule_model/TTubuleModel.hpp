#ifndef HF_POM_TTUBULE_MODEL_HPP
#define HF_POM_TTUBULE_MODEL_HPP

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace hf_pom {
namespace ttubule {

/**
 * Spatial representation of membrane access at each calcium release unit (CRU).
 *
 * A value of 1 in `tubulated` indicates that the CRU retains membrane access
 * through either the surface membrane or the transverse-tubule network. A value
 * of 0 indicates an internally detubulated CRU. The associated LCC number and
 * local NCX scale are set to zero at detubulated CRUs.
 *
 * The six XI arrays are retained because they are consumed by the spatial cell
 * model. In the active implementation used in this study, detubulation does not
 * alter these diffusion-scaling values.
 */
struct Configuration {
  std::vector<unsigned char> tubulated;
  std::vector<int> n_lcc;
  std::vector<float> v_naca;
  std::vector<float> xi_l;
  std::vector<float> xi_r;
  std::vector<float> xi_u;
  std::vector<float> xi_d;
  std::vector<float> xi_i;
  std::vector<float> xi_o;
  std::size_t n_removed;

  Configuration(
      std::size_t n_cru,
      float diffusion_scale,
      int default_lcc_count,
      float default_ncx_scale)
      : tubulated(n_cru, 1),
        n_lcc(n_cru, default_lcc_count),
        v_naca(n_cru, default_ncx_scale),
        xi_l(n_cru, diffusion_scale),
        xi_r(n_cru, diffusion_scale),
        xi_u(n_cru, diffusion_scale),
        xi_d(n_cru, diffusion_scale),
        xi_i(n_cru, diffusion_scale),
        xi_o(n_cru, diffusion_scale),
        n_removed(0) {}
};

inline std::size_t linear_index(
    unsigned int i,
    unsigned int j,
    unsigned int k,
    unsigned int nx,
    unsigned int ny) {
  return static_cast<std::size_t>(i) +
         static_cast<std::size_t>(nx) * j +
         static_cast<std::size_t>(nx) * ny * k;
}

inline bool is_surface_cru(
    unsigned int i,
    unsigned int j,
    unsigned int k,
    unsigned int nx,
    unsigned int ny,
    unsigned int nz) {
  return i == 0 || i == nx - 1 ||
         j == 0 || j == ny - 1 ||
         k == 0 || k == nz - 1;
}

/** Return a uniform variate using the C-library RNG used by the original code. */
inline float legacy_uniform_01() {
  return static_cast<float>(std::rand()) /
         static_cast<float>(RAND_MAX);
}

/**
 * Generate the transverse-tubule configuration used by the HF-PoM simulations.
 *
 * Surface CRUs always retain membrane access. Each internal CRU is independently
 * detubulated when a uniform random draw is smaller than `removal_probability`.
 * A random draw is made for every CRU, including surface CRUs, to preserve the
 * random-number sequence of the original implementation.
 *
 * This function intentionally does not seed the RNG. Call `std::srand(seed)`
 * before invoking it when an explicit seed is required.
 */
inline Configuration generate_configuration(
    unsigned int nx,
    unsigned int ny,
    unsigned int nz,
    float diffusion_scale,
    int default_lcc_count,
    float default_ncx_scale,
    float removal_probability) {
  if (nx == 0 || ny == 0 || nz == 0) {
    throw std::invalid_argument("CRU-grid dimensions must be positive.");
  }
  if (default_lcc_count < 0) {
    throw std::invalid_argument("The default LCC count must be non-negative.");
  }
  if (removal_probability < 0.0f || removal_probability > 1.0f) {
    throw std::invalid_argument(
        "The T-tubule removal probability must be between 0 and 1.");
  }

  const std::size_t n_cru =
      static_cast<std::size_t>(nx) * ny * nz;
  Configuration config(
      n_cru,
      diffusion_scale,
      default_lcc_count,
      default_ncx_scale);

  for (unsigned int k = 0; k < nz; ++k) {
    for (unsigned int j = 0; j < ny; ++j) {
      for (unsigned int i = 0; i < nx; ++i) {
        const std::size_t idx = linear_index(i, j, k, nx, ny);
        const float random_draw = legacy_uniform_01();

        if (!is_surface_cru(i, j, k, nx, ny, nz) &&
            random_draw < removal_probability) {
          config.tubulated[idx] = 0;
          config.n_lcc[idx] = 0;
          config.v_naca[idx] = 0.0f;
          ++config.n_removed;
        }
      }
    }
  }

  return config;
}

}  // namespace ttubule
}  // namespace hf_pom

#endif  // HF_POM_TTUBULE_MODEL_HPP
