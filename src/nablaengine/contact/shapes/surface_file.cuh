// @section declare
// the tables of the smooth surfaces on a device, read from the file next to this library (below); real, link: sizeof(float) and
// sizeof(SurfLink) of the unit
extern "C" {
int dk_surf_tables(int dev, const char* name, int real, int link, const void** q);
}
// @section upload
  {
    const void* q[4];
    const int rc = dk_surf_tables(dev, SURF_FILE, (int)sizeof(float), (int)sizeof(SurfLink), q);
    if (rc) return rc;
    e = cudaMemcpyToSymbol(g_surf, q, sizeof(q));
    if (e != cudaSuccess) return (int)e;
  }
// @section reader

#include <dlfcn.h>
#include <cstdio>
// surface.py's _file: eight 64-bit words (the bytes of the grids, the seeds, the reach and the rows; the sizes of a real number and of
// a row; 0, 0), then the four tables. One copy per device for all units; called under ensure_ready's lock
extern "C" int dk_surf_tables(int dev, const char* name, int real, int link, const void** q) {
  static const char* at[MAX_DEVICES][4];
  if (!at[dev][0]) {
    Dl_info lib;
    if (!dladdr((void*)&dk_surf_tables, &lib) || !lib.dli_fname) return (int)cudaErrorFileNotFound;
    std::string path(lib.dli_fname);
    const size_t cut = path.rfind('/');
    path = (cut == std::string::npos ? std::string() : path.substr(0, cut + 1)) + name;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return (int)cudaErrorFileNotFound;
    long long n[8] = {0}, size = 0, o[4];
    bool ok = fread(n, 8, 8, f) == 8 && n[4] == real && n[5] == link;
    for (int k = 0; k < 4; k++) {
      o[k] = size;
      size += (n[k] + 255) / 256 * 256;
    }
    std::vector<char> h(ok ? (size_t)size : 0);
    for (int k = 0; ok && k < 4; k++) ok = fread(h.data() + o[k], 1, (size_t)n[k], f) == (size_t)n[k];
    fclose(f);
    if (!ok) return (int)cudaErrorInvalidValue;
    char* d = nullptr;
    cudaError_t e = cudaMalloc((void**)&d, (size_t)size);
    if (e == cudaSuccess) e = cudaMemcpy(d, h.data(), (size_t)size, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    for (int k = 0; k < 4; k++) at[dev][k] = d + o[k];
  }
  for (int k = 0; k < 4; k++) q[k] = at[dev][k];
  return 0;
}
