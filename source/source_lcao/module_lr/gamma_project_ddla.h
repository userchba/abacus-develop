#ifndef ABACUS_LR_GAMMA_PROJECT_DDLA_H
#define ABACUS_LR_GAMMA_PROJECT_DDLA_H
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace LR
{
namespace GammaProjection
{
// Each rank handles its own rectangle. Do not create a global process grid
// here, as ranks with empty rectangles do not enter the local projection.
class LocalHandle
{
  public:
    LocalHandle() = default;
    LocalHandle(const LocalHandle&) = delete;
    LocalHandle& operator=(const LocalHandle&) = delete;
    ~LocalHandle()
    {
        ddla::ddlaDestroy(value);
    }
    ddla::DdlaHandle_t value = nullptr;
};

inline void project_ddla(const std::vector<double>& h, const std::vector<double>& left,
                         const std::vector<double>& right, int m, int n, int nleft,
                         int nright, double scale, double* result)
{
    LocalHandle handle;
    ddla::DDLA_CHECK(ddla::ddlaInit(handle.value, ddla::DdlaBackend::GPU));
    int devices = 0;
    ddla::DDLA_CHECK(ddla::ddlaGetDeviceCount(handle.value, &devices));
    if (devices != 1)
    {
        throw std::runtime_error("Local LR DDLA projection requires exactly one visible GPU per MPI rank");
    }
    ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle.value, ddla::DdlaCommunication::MPI));
    ddla::DDLA_CHECK(ddla::ddlaSet(handle.value, MPI_COMM_SELF));
    const std::size_t count = static_cast<std::size_t>(nleft) * nright;
    const std::size_t scratch = static_cast<std::size_t>(m) * nleft;
    ddla::vector<double> memory(handle.value, h.size() + left.size() + right.size() + scratch + count);
    double* dh = memory.data();
    double* dl = dh + h.size();
    double* dr = dl + left.size();
    double* tmp = dr + right.size();
    double* out = tmp + scratch;
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle.value, dh, h.data(), sizeof(double) * h.size()));
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle.value, dl, left.data(), sizeof(double) * left.size()));
    ddla::gemm(handle.value, 'N', 'N', m, nleft, n, 1.0, dh, m, dl, n, 0.0, tmp, m);
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle.value, dr, right.data(), sizeof(double) * right.size()));
    ddla::gemm(handle.value, 'T', 'N', nright, nleft, m, scale, dr, m, tmp, m, 0.0, out, nright);
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle.value, result, out, sizeof(double) * count));
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle.value));
}
} // namespace GammaProjection
} // namespace LR
#endif
