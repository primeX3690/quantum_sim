# Vendored Eigen 3.4.0 (headers only)

Eigen is a C++ template library for linear algebra (https://eigen.tuxfamily.org), licensed under the
Mozilla Public License 2.0 (MPL-2.0). Only the `Eigen/` header tree is vendored here (unmodified) so the C++ core
builds offline and in CI (cibuildwheel) without installing system packages. The headers are compiled INTO
the extension module; nothing from Eigen is needed at run time.

Use a different copy with `EIGEN_INCLUDE=/path/containing/Eigen python build_cpp.py`.
